"""The optional HTTP server: the sizes of the policy itself, the requests it accepts, and what it keeps in memory."""

from __future__ import annotations

import json
import random
import re
import signal
import subprocess
import sys
import threading
import urllib.error
import urllib.request
from collections.abc import Iterator
from dataclasses import replace
from typing import Any

import pytest
from admission_fakes import _FairestClient
from alpha_fakes import _AlphaClient

from admission_policies import JainFairThrResize
from admission_policies import server as server_module
from admission_policies.policies.alpha_fair.thr_resize import RECENT_SUBMITS
from admission_policies.recommender import RecommendationClient
from admission_policies.server import (
    NEED_RECOMMENDER,
    POLICIES,
    AdmissionServer,
    AdmissionService,
    InvalidRequest,
    _request_summary,
    make_handler,
    service_from_args,
)

LOG_LINE = re.compile(r"\d\d:\d\d:\d\d (\[[A-Z]+\]) +(.*)")  # local time, kind, text
TRAINING = {"model_name": "m", "method": "full", "tokens_per_sample": 2048, "batch_size": 8}


class _AnyPolicyClient(_AlphaClient):
    """Serves the alpha-fair policy like ``_AlphaClient`` and the jain-fair ones like ``_FairestClient``."""

    def __init__(self) -> None:
        super().__init__(lambda r: 2)
        self.fairest = _FairestClient(minimum=None)

    def recommend_jain_fair(self, request: Any) -> Any:
        return self.fairest.recommend_jain_fair(replace(request, selection_rule="fairest"))


def _service(policy: str | None = "jain-fair-oom-resize", client: Any = None, **options: Any) -> AdmissionService:
    if client is None:
        client = _AlphaClient(lambda r: 2) if policy == "alpha-fair-thr-resize" else _FairestClient(minimum=None)
    return AdmissionService(policy, [8] * 8, client, **{"continuous": True, **options})


def _body(job_id: str = "j", gpus: int = 4, now_s: float = 100.0, **extra: Any) -> dict[str, Any]:
    job = {"job_id": job_id, "gpus": gpus, "training": TRAINING, **extra.pop("job", {})}
    return {"now_s": now_s, "job": job, "pending": [], "running": [], **extra}


class _Http:
    def __init__(self, port: int) -> None:
        self.url = f"http://127.0.0.1:{port}"

    def request(self, path: str, body: Any = None, content_type: str = "application/json") -> tuple[int, Any]:
        data = body if isinstance(body, bytes) or body is None else json.dumps(body).encode()
        request = urllib.request.Request(self.url + path, data=data, headers={"Content-Type": content_type})
        try:
            with urllib.request.urlopen(request, timeout=10) as response:
                return response.status, json.loads(response.read())
        except urllib.error.HTTPError as error:
            return error.code, json.loads(error.read())


@pytest.fixture
def serve() -> Iterator[Any]:
    servers = []

    def start(service: AdmissionService, verbose: bool = False) -> _Http:
        server = AdmissionServer(("127.0.0.1", 0), make_handler(service, verbose))
        threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
        servers.append(server)
        return _Http(server.server_address[1])

    yield start
    for server in servers:
        server.shutdown()
        server.server_close()


# ---------------------------------------------------------------- the sizes


@pytest.mark.parametrize("is_backfill", [True, False])
@pytest.mark.parametrize("name", POLICIES)
def test_server_gives_the_sizes_of_the_policy(serve: Any, name: str, is_backfill: bool) -> None:
    def client() -> Any:
        if name == "alpha-fair-thr-resize":
            return _AlphaClient(lambda r: max(1, r.free_gpus // 2) if r.free_gpus else r.orig_gpus)
        return _FairestClient(minimum=2) if name in NEED_RECOMMENDER else None

    options: dict[str, Any] = {"base_threshold_s": 1.0, "dominant_share": 0.3}
    http = serve(AdmissionService(name, [8] * 8, client(), is_backfill=is_backfill, **options))
    specs: dict[int, dict[str, Any]] = {}
    direct_client = client()
    policy = POLICIES[name](
        cluster_capacity_gpus=64, node_capacities=[8] * 8, job_specs=specs, simulation=False,
        recommend=direct_client.predict_duration if direct_client else None, **options,
    )
    rng, jobs, resized = random.Random(3), [], 0  # jobs: (idx, gpus now, submit time) of those not finished
    for idx in range(60):
        now, gpus = 10.0 * idx, rng.choice([1, 2, 4, 6, 8, 16, 32])
        if len(jobs) > 12:
            ended = jobs.pop(0)[0]
            policy.job_finished(50.0 + ended)
            assert http.request("/jobs/finished", {"job_id": f"j{ended}", "duration_s": 50.0 + ended})[1]["known"]
        running, pending = jobs[:3], jobs[3:]
        specs[idx] = {
            "job_id": f"j{idx}", "gpus": gpus, "nodes": 1, "vc": "",
            "metadata": {f"metadata.{field}": value for field, value in TRAINING.items()},
        }
        extra = {"running_idx": [i for i, _, _ in running]} if name == "alpha-fair-thr-resize" else {}
        expected, _ = policy.admit(
            now, idx, gpus, None, [(g, t, i % 3, i) for i, g, t in pending], [g for _, g, _ in running],
            lambda size: size <= 48, is_backfill=is_backfill, **extra,
        )
        status, answer = http.request("/jobs/admit", {
            "now_s": now, "job": {"job_id": f"j{idx}", "gpus": gpus, "training": TRAINING}, "max_gpus": 48,
            "pending": [{"job_id": f"j{i}", "gpus": g, "submit_s": t, "overtaken": i % 3} for i, g, t in pending],
            "running": [{"job_id": f"j{i}", "gpus": g} for i, g, _ in running],
        })
        assert (status, answer["gpus"], answer["resized"]) == (200, expected, expected != gpus)
        resized += answer["resized"]
        jobs.append((idx, expected, now))
    assert resized >= 5


def test_answer_gives_the_nodes_and_the_reason() -> None:
    service = _service(client=_FairestClient(minimum=16))
    # With an empty queue all sizes are equally fair, so the closest one to the request wins
    big = {"job_id": "big", "gpus": 32, "nodes": 4, "resized": False, "reason": "kept"}
    assert service.admit(_body("big", 32, job={"nodes": 4})) == big
    small = {"job_id": "small", "gpus": 16, "nodes": 2, "resized": True, "reason": "resized"}
    assert service.admit(_body("small", 4)) == small
    unchanged = {"job_id": "x", "gpus": 4, "nodes": 1, "resized": False}
    no_training = _body("x", 4, job={"training": None})
    assert service.admit(no_training) == {**unchanged, "reason": "not-resizable"}
    assert _service(continuous=False).admit(_body("x", 4)) == {**unchanged, "reason": "no-contention"}
    for client, reason in ((_FairestClient(None, fails=True), "unavailable"), (_FairestClient(64), "no-valid-size")):
        assert _service(client=client).admit(_body("x", 4)) == {**unchanged, "reason": reason}


def test_max_gpus_limits_the_sizes_and_can_change() -> None:
    client = _AlphaClient(lambda r: 1)
    service = _service("alpha-fair-thr-resize", client)
    for idx, limit in enumerate((None, 8, 16)):
        service.admit(_body(f"j{idx}", 32, now_s=float(idx), max_gpus=limit))
    assert [max(r.candidate_gpus) for r in client.requests] == [32, 32, 32]  # its own size always stays
    assert [sorted(r.candidate_gpus)[-2] for r in client.requests] == [16, 8, 16]
    assert [r.free_gpus for r in client.requests] == [64, 8, 16]


def test_each_vc_has_its_own_queue() -> None:
    options = {"continuous": False, "base_threshold_s": 1.0, "dominant_share": 0.5}
    waiting = [{"job_id": "old", "gpus": 2, "submit_s": 0.0, "vc": "a"}]

    def reason(vc_queues: bool, vc: str) -> str:
        service = _service(vc_queues=vc_queues, **options)
        return service.admit(_body("j", 4, now_s=1000.0, job={"vc": vc}, pending=waiting))["reason"]

    assert reason(True, "a") != "no-contention"  # a job of its VC waits
    assert reason(True, "b") == "no-contention"
    assert reason(False, "b") != "no-contention"  # one queue for all VCs


# ---------------------------------------------------------------- the nodes of a resized job


@pytest.mark.parametrize(("gpus", "nodes", "new_gpus", "kept", "fewest"), [
    (16, 2, 4, 2, 1),  # shrinks
    (32, 4, 2, 2, 1),  # never more nodes than GPUs
    (8, 4, 16, 4, 2),  # grows
    (8, 1, 32, 4, 4),  # more nodes than it asked for, because the GPUs do not fit
    (16, 4, 16, 4, 4),  # not resized
])
def test_resize_nodes_gives_the_fewest_nodes(gpus: int, nodes: int, new_gpus: int, kept: int, fewest: int) -> None:
    for option, expected in ((None, kept), (False, kept), (True, fewest)):
        service = _service("alpha-fair-thr-resize", _AlphaClient(lambda r: new_gpus))
        service.admit(_body("largest", 32))
        answer = service.admit(_body("j", gpus, job={"nodes": nodes}, resize_nodes=option))
        assert (answer["gpus"], answer["nodes"]) == (new_gpus, expected), option


def test_resize_nodes_allows_the_sizes_that_only_fit_on_fewer_nodes() -> None:
    for option, sizes in ((False, {1, 2, 3, 4}), (True, {1, 2, 3, 4, 8})):
        client = _AlphaClient(lambda r: max(r.candidate_gpus))
        service = AdmissionService("alpha-fair-thr-resize", [8, 1, 1], client, continuous=True)
        service.admit(_body("largest", 8))
        answer = service.admit(_body("j", 3, job={"nodes": 3}, resize_nodes=option))
        assert set(client.requests[-1].candidate_gpus) == sizes  # 8 GPUs over 3 nodes do not fit
        assert (answer["gpus"], answer["nodes"]) == ((8, 1) if option else (4, 3))


# ---------------------------------------------------------------- the policy of each request


@pytest.mark.parametrize("default", [None, "jain-fair-oom-resize"])
def test_the_request_can_name_the_policy(serve: Any, default: str | None) -> None:
    client = _AnyPolicyClient()
    http = serve(_service(default, client))
    assert http.request("/jobs/admit", _body("a", policy="alpha-fair-thr-resize"))[1]["gpus"] == 2
    assert (len(client.requests), len(client.fairest.requests)) == (1, 0)
    for policy in (None, "jain-fair-oom-resize"):  # null is the same as no policy
        status, answer = http.request("/jobs/admit", _body(f"b-{policy}", policy=policy))
        if policy is None and default is None:
            assert status == 400 and "'policy' is required" in answer["error"]
        else:
            assert status == 200
    assert (len(client.requests), len(client.fairest.requests)) == (1, 1 if default is None else 2)


def test_every_policy_learns_from_the_jobs_of_the_others() -> None:
    client = _AnyPolicyClient()
    service = _service("jain-fair-oom-resize", client)
    service.admit(_body("a", 32, now_s=10.0))
    service.finish({"job_id": "a", "duration_s": 40.0})
    service.admit(_body("b", 4, now_s=20.0, policy="alpha-fair-thr-resize"))
    seen = client.requests[-1]
    assert (seen.recent_submits_s, seen.mean_duration_s, max(seen.candidate_gpus)) == ((10.0,), 40.0, 32)
    service.admit(_body("c", 64, now_s=30.0, policy="alpha-fair-thr-resize"))
    service.admit(_body("d", 4, now_s=40.0))
    assert max(gpus for gpus, _ in client.fairest.requests[-1].candidates) == 64


def test_a_job_is_sized_once_even_with_another_policy() -> None:
    client = _AnyPolicyClient()
    service = _service("jain-fair-oom-resize", client)
    first = service.admit(_body("a"))
    assert service.admit(_body("a", policy="alpha-fair-thr-resize")) == first and not client.requests
    service.finish({"job_id": "a", "duration_s": None})
    service.admit(_body("a", policy="alpha-fair-thr-resize"))
    assert len(client.requests) == 1


def test_policies_that_need_the_recommendation_service_are_rejected_without_it() -> None:
    service = AdmissionService("jain-fair-thr-resize", [8] * 8)
    for name in POLICIES:
        if name in NEED_RECOMMENDER:
            with pytest.raises(InvalidRequest, match="--recommender-url"):
                service.admit(_body(name, policy=name))
            with pytest.raises(ValueError, match="recommendation client"):
                AdmissionService(name, [8] * 8)
        else:
            assert service.admit(_body(name, policy=name))["job_id"] == name


# ---------------------------------------------------------------- the state


def test_repeated_requests_change_nothing() -> None:
    client = _AlphaClient(lambda r: 2)
    service = _service("alpha-fair-thr-resize", client)
    first = service.admit(_body("a"))
    assert service.admit(_body("a", gpus=16, now_s=200.0)) == first and len(client.requests) == 1
    assert service.finish({"job_id": "a", "duration_s": 40.0}) == {"job_id": "a", "known": True}
    assert service.finish({"job_id": "a", "duration_s": 40.0}) == {"job_id": "a", "known": False}
    assert service.finish({"job_id": "never-seen", "duration_s": 9.0})["known"] is False
    service.admit(_body("cancelled", now_s=300.0))
    service.finish({"job_id": "cancelled", "duration_s": None})  # it never ran, so it is not in the mean
    service.admit(_body("b", now_s=400.0))
    assert client.requests[-1].mean_duration_s == 40.0


@pytest.mark.parametrize("vc_queues", [False, True])
@pytest.mark.parametrize("name", POLICIES)
def test_nothing_is_kept_about_finished_jobs(name: str, vc_queues: bool) -> None:
    sizes = random.Random(5)
    client = _AlphaClient(lambda r: sizes.choice([None, 1, 4])) if name == "alpha-fair-thr-resize" else None
    if name in NEED_RECOMMENDER and client is None:
        client = _FairestClient(minimum=8)
    service = _service(name, client, vc_queues=vc_queues)
    if client is None:
        service._policies[name].service_recommend_fn = None
    n = 5 * RECENT_SUBMITS
    for idx in range(n):
        waiting = [{"job_id": f"j{idx - 1}", "gpus": 2, "submit_s": 0.0, "vc": "a"}] if idx else []
        service.admit(_body(f"j{idx}", [1, 4, 16][idx % 3], now_s=float(idx), job={"vc": "a"}, pending=waiting))
        if idx:
            service.finish({"job_id": f"j{idx - 1}", "duration_s": 5.0})
    service.finish({"job_id": f"j{n - 1}", "duration_s": 5.0})
    assert len(service._policy_of_vc) == vc_queues
    _assert_nothing_is_kept(service)


def _assert_nothing_is_kept(service: AdmissionService) -> None:
    """Nothing that grows with the jobs is left in any policy."""
    policies = [*service._policies.values(), *service._policy_of_vc.values()]
    assert not service._jobs and not service._job_specs
    grown = {
        attribute: len(value) for policy in policies for attribute, value in vars(policy).items()
        if isinstance(value, (dict, set, list)) and len(value) > 10
    }
    assert set(grown) <= {"_submits"} and grown.get("_submits", 0) <= 4 * RECENT_SUBMITS


@pytest.mark.parametrize("vc_queues", [False, True])
def test_nothing_is_kept_when_the_policies_are_mixed(vc_queues: bool) -> None:
    service = _service(None, _AnyPolicyClient(), vc_queues=vc_queues)
    names = list(POLICIES)
    for idx in range(300):
        waiting = [{"job_id": f"j{idx - 1}", "gpus": 2, "submit_s": 0.0, "vc": "a"}] if idx else []
        service.admit(_body(f"j{idx}", [1, 4, 16][idx % 3], now_s=float(idx), job={"vc": "a"}, pending=waiting,
                            policy=names[idx % len(names)]))
        if idx:
            service.finish({"job_id": f"j{idx - 1}", "duration_s": 5.0})
    service.finish({"job_id": "j299", "duration_s": 5.0})
    _assert_nothing_is_kept(service)


def test_recent_submits_stay_complete_when_the_old_ones_are_dropped() -> None:
    client = _AlphaClient(lambda r: 2)
    service = _service("alpha-fair-thr-resize", client)
    for idx in range(5 * RECENT_SUBMITS):
        service.admit(_body(f"j{idx}", now_s=float(idx)))
        assert client.requests[-1].recent_submits_s == tuple(map(float, range(max(0, idx - RECENT_SUBMITS), idx)))
        assert client.requests[-1].trace_start_s == 0.0


def test_jobs_from_before_a_restart_still_count_in_the_queue() -> None:
    service = _service(continuous=False, base_threshold_s=1.0, dominant_share=0.5)
    waiting = [{"job_id": "before-restart", "gpus": 2, "submit_s": 0.0}]
    answer = service.admit(_body("j", 4, now_s=1000.0, pending=waiting, running=[{"job_id": "also-before", "gpus": 8}]))
    assert answer["reason"] != "no-contention"


@pytest.mark.parametrize("vc_queues", [False, True])
def test_jobs_from_before_a_restart_count_in_the_quota_of_their_vc(vc_queues: bool) -> None:
    service = _service("alpha-fair-thr-resize", vc_queues=vc_queues)
    waiting = [{"job_id": "p", "gpus": 4, "submit_s": 0.0, "vc": "a"}]
    running = [{"job_id": "r", "gpus": 8, "vc": "a"}, {"job_id": "other-vc", "gpus": 32, "vc": "b"}]
    service.admit(_body("j", 2, job={"vc": "a"}, pending=waiting, running=running, max_gpus=16))
    client: Any = service._policy_for("alpha-fair-thr-resize", "a")._client
    assert client.requests[-1].free_gpus == 16 - 8 - 4
    assert len(service._job_specs) == 1  # only "j" is stored


# ---------------------------------------------------------------- HTTP


@pytest.mark.parametrize("change", [
    {"now_s": None}, {"now_s": float("nan")}, {"now_s": -1}, {"now_s": True}, {"job": []}, {"pending": None},
    {"pending": [3]}, {"pending": [{"job_id": "p", "gpus": 1}]},
    {"pending": [{"job_id": "p", "gpus": 1, "submit_s": 101}]},  # after now_s
    {"running": [{"job_id": "r", "gpus": 1.5}]}, {"running": [{"gpus": 1}]}, {"max_gpus": "8"},
    {"job": {"job_id": "", "gpus": 1}}, {"job": {"job_id": "j", "gpus": -1}}, {"job": {"job_id": "j", "gpus": 65}},
    {"job": {"job_id": "j", "gpus": 1, "nodes": 0}}, {"job": {"job_id": "j", "gpus": 1, "vc": 3}},
    {"job": {"job_id": "j", "gpus": 1, "training": {"model_name": "m"}}},
    {"policy": "jain-fair-hold"}, {"policy": ""}, {"policy": ["jain-fair-oom-resize"]},
    {"resize_nodes": 1}, {"resize_nodes": "true"},
])
def test_invalid_admit_requests_are_rejected_and_store_nothing(serve: Any, change: dict[str, Any]) -> None:
    service = _service()
    status, answer = serve(service).request("/jobs/admit", {**_body(), **change})
    assert status == 400 and answer["error"].startswith("invalid request: ")
    assert not service._jobs and not service._job_specs


def test_other_invalid_requests(serve: Any) -> None:
    http = serve(_service())
    assert http.request("/health") == (200, {"status": "ok"})
    assert http.request("/other")[0] == http.request("/other", {})[0] == 404
    assert http.request("/jobs/admit", _body(), content_type="text/plain")[0] == 415
    for body in (b"{", b"\xff", b"[" * 100_000, b""):
        assert http.request("/jobs/admit", body)[0] == 400
    for finished in ({}, {"job_id": "j"}, {"job_id": "j", "duration_s": -1}, {"job_id": "j", "duration_s": "5"}, []):
        assert http.request("/jobs/finished", finished)[0] == 400
    with pytest.raises(InvalidRequest, match="'vc'"):
        _service(vc_queues=True).admit(_body())  # required with one queue per VC


def test_a_failure_is_reported_and_the_job_can_be_sent_again(serve: Any, capsys: pytest.CaptureFixture[str]) -> None:
    client = _FairestClient(minimum=8)
    service = _service(client=client)
    http = serve(service)
    ask, client.recommend_jain_fair = client.recommend_jain_fair, None  # type: ignore[method-assign]
    assert http.request("/jobs/admit", _body()) == (500, {"error": "the admission policy failed"})
    assert "Traceback" in capsys.readouterr().err
    assert not service._jobs and not service._job_specs
    client.recommend_jain_fair = ask  # type: ignore[method-assign]
    assert http.request("/jobs/admit", _body())[0] == 200


def test_health_answers_while_a_job_waits_for_the_recommendation_service(serve: Any) -> None:
    client, asked, release = _FairestClient(minimum=None), threading.Event(), threading.Event()
    ask = client.recommend_jain_fair

    def slow(request: Any) -> Any:
        asked.set()
        assert release.wait(10)
        return ask(request)

    client.recommend_jain_fair = slow  # type: ignore[method-assign]
    http, answers = serve(_service(client=client)), []
    # The second request is a repeat of the first one, sent before the first one has its answer
    threads = [threading.Thread(target=lambda: answers.append(http.request("/jobs/admit", _body()))) for _ in range(2)]
    for thread in threads:
        thread.start()
    assert asked.wait(10)
    assert http.request("/health") == (200, {"status": "ok"})
    release.set()
    for thread in threads:
        thread.join(10)
    assert len(answers) == 2 and answers[0] == answers[1] and len(client.requests) == 1


@pytest.mark.parametrize("verbose", [False, True])
def test_each_answer_is_logged_and_each_request_with_verbose(
    serve: Any, capsys: pytest.CaptureFixture[str], verbose: bool
) -> None:
    http = serve(_service(), verbose)
    body = _body()
    status, answer = http.request("/jobs/admit", json.dumps(body, indent=2).encode())
    assert status == 200
    assert http.request("/jobs/admit", b"not\njson")[0] == 400
    finished = {"job_id": "j", "duration_s": 5}
    assert http.request("/jobs/finished", finished)[0] == 200
    lines = [LOG_LINE.fullmatch(line) for line in capsys.readouterr().err.splitlines()]
    assert all(lines)  # each line has the time
    logged = [(line[1], line[2]) for line in lines if line]
    expected = [
        ("[REQUEST]", "/jobs/admit job_id=j gpus=4 pending=0 running=0"),
        ("[RESPONSE]", f"/jobs/admit 200 job_id=j gpus={answer['gpus']} nodes={answer['nodes']}"),
        ("[REQUEST]", r"/jobs/admit not a JSON object: b'not\njson'"),
        ("[RESPONSE]", "/jobs/admit 400 the body is not valid JSON"),
        ("[REQUEST]", "/jobs/finished job_id=j duration_s=5"),
        ("[RESPONSE]", "/jobs/finished 200 job_id=j"),
    ]
    assert logged == [line for line in expected if verbose or line[0] == "[RESPONSE]"]


@pytest.mark.parametrize(("body", "text"), [
    (_body("j", 16, job={"nodes": 2}, policy="alpha-fair-thr-resize", pending=[{}, {}], running=[{}]),
     "job_id=j gpus=16 nodes=2 policy=alpha-fair-thr-resize pending=2 running=1"),
    ({"job_id": "j", "duration_s": None}, "job_id=j duration_s=null"),
    ({"job": {"job_id": "two\nlines"}, "pending": 3}, r'job_id="two\nlines" pending=3'),
    ([1], "not a JSON object: b'[1]'"),
])
def test_the_summary_of_a_request_is_one_line(body: Any, text: str) -> None:
    assert _request_summary(json.dumps(body).encode()) == text


# ---------------------------------------------------------------- command line


@pytest.mark.parametrize(("args", "message"), [
    (["--policy", "jain-fair-hold", "--num-nodes", "2", "--node-gpus", "8"], "invalid choice"),
    (["--policy", "jain-fair-thr-resize"], "--num-nodes"),
    (["--policy", "jain-fair-thr-resize", "--num-nodes", "2", "--node-capacities", "8x2"], "replaces"),
    (["--policy", "jain-fair-thr-resize", "--node-capacities", "8x"], "<gpus>x<count>"),
    (["--policy", "jain-fair-oom-resize", "--node-capacities", "8x2"], "needs --recommender-url"),
    (["--policy", "jain-fair-thr-resize", "--node-capacities", "8x2", "--selection-rule", "x"], "--recommender-url"),
    (["--policy", "jain-fair-thr-resize", "--node-capacities", "8x2", "--categories", "[1]"], "JSON object"),
    (["--policy", "jain-fair-thr-resize", "--node-capacities", "8x2", "--percentile", "0"], "percentile"),
    (["--node-capacities", "8x2", "--alpha-ceiling-set-by", "pending_jobs_all"], "need --recommender-url"),
    (["--policy", "jain-fair-oom-resize", "--node-capacities", "8x2", "--recommender-url", "http://127.0.0.1:1",
      "--recommender-wait-s", "0"], "not reachable"),
])
def test_invalid_command_lines(capsys: pytest.CaptureFixture[str], args: list[str], message: str) -> None:
    with pytest.raises(SystemExit) as error:
        service_from_args(args)
    assert error.value.code == 2 and message in capsys.readouterr().err


def test_command_line_options_reach_the_policy() -> None:
    service, args = service_from_args([
        "--policy", "jain-fair-thr-resize", "--node-capacities", "2x3,8x2", "--scheduling-policy", "fcfs",
        "--vc-queues", "--categories", '{"S": 1, "L": 9}', "--no-allow-shrink", "--max-growth-factor", "4",
        "--base-threshold-s", "7", "--policy-action-on", "continuous",
    ])
    policy = service._policies["jain-fair-thr-resize"]
    assert service._default_policy == "jain-fair-thr-resize" and type(policy) is JainFairThrResize
    assert (args.host, args.port) == ("127.0.0.1", 8766)
    assert (policy.node_capacities, policy.cluster_capacity_gpus) == ((2, 2, 2, 8, 8), 22)
    assert (list(policy.categories.names), policy.allow_shrink, policy.max_growth_factor) == (["S", "L"], False, 4)
    assert (policy.base_threshold_s, policy.continuous, policy.simulation) == (7.0, True, False)
    assert (service._vc_queues, service._is_backfill) == (True, False)


@pytest.mark.parametrize("failures", [0, 2])
def test_startup_waits_for_the_recommendation_service(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], failures: int
) -> None:
    checks = []

    def check_service(_client: RecommendationClient) -> None:
        checks.append(1)
        if len(checks) <= failures:
            raise RuntimeError("not reachable")

    monkeypatch.setattr(RecommendationClient, "check_service", check_service)
    monkeypatch.setattr(server_module, "RECOMMENDER_RETRY_S", 0.01)
    service_from_args(["--node-capacities", "8x2", "--recommender-url", "http://127.0.0.1:1"])
    assert len(checks) == failures + 1
    assert capsys.readouterr().err.count("Retrying") == (failures > 0)  # one line, not one per check


def test_startup_stops_waiting_at_the_limit(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(server_module, "RECOMMENDER_RETRY_S", 0.01)
    with pytest.raises(SystemExit):
        service_from_args(["--node-capacities", "8x2", "--recommender-url", "http://127.0.0.1:1",
                           "--recommender-wait-s", "0.1"])
    assert "error: recommendation service at http://127.0.0.1:1 is not reachable" in capsys.readouterr().err


def test_the_policy_option_is_optional() -> None:
    service, _ = service_from_args(["--node-capacities", "8x2"])
    assert service._default_policy is None
    assert service.admit(_body(policy="jain-fair-thr-resize"))["job_id"] == "j"


def test_the_alpha_ceiling_only_reaches_the_alpha_policy() -> None:
    service = _service(None, alpha_ceiling_set_by="pending_jobs_resized")
    policy: Any = service._policies["alpha-fair-thr-resize"]
    assert policy.ceiling_set_by == "pending_jobs_resized"


def test_the_module_runs_as_a_server_and_stops_on_sigterm() -> None:
    command = [sys.executable, "-m", "admission_policies.server", "--policy", "jain-fair-thr-resize", "--port", "0",
               "--num-nodes", "2", "--node-gpus", "8"]
    process = subprocess.Popen(command, stderr=subprocess.PIPE, text=True)
    try:
        assert process.stderr is not None
        line = process.stderr.readline()
        assert "listening on http://127.0.0.1:" in line, line
        http = _Http(int(line.split("http://127.0.0.1:")[1].split()[0]))
        assert http.request("/health") == (200, {"status": "ok"})
        assert http.request("/jobs/admit", _body())[1]["reason"] == "no-contention"
        process.send_signal(signal.SIGTERM)
        assert process.wait(10) == 0
    finally:
        process.kill()
        process.communicate()


def test_the_package_does_not_load_the_server() -> None:
    code = "import sys, admission_policies; print('http.server' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True).stdout == "False\n"
