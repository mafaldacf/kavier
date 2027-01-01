"""min-gpus and prefer-8-gpus in the simulator: ``schedule()`` and the CLI. The other tests are in
internal/admission/tests of the parent repository."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import pytest
from admission_fakes import _FairestClient, _valid_job_spec

from kavier.sdk.cluster import schedule

POLICIES = ["distributed-fcfs", "distributed-backfill", "consolidated-fcfs", "consolidated-backfill"]
MINIMUM = 2  # fewest GPUs of every job in these tests


def _jobs() -> list[dict[str, Any]]:
    """A small job, one larger than a node, and one without training metadata. All arrive at an empty queue."""
    small, large = _valid_job_spec("small", orig_gpus=4), _valid_job_spec("large", orig_gpus=16, orig_nodes=2)
    plain = {"job_id": "plain", "gpus": 1, "nodes": 1, "duration_s": 50.0}
    return [{**job, "submit_s": 1000.0 * i} for i, job in enumerate((small, large, plain))]


def _sizes(admission: str, **options: Any) -> dict[str, tuple[int, float]]:
    """The GPUs and the run time of each job on 2 nodes of 8 GPUs."""
    result = schedule(
        _jobs(),
        num_nodes=2,
        node_gpus=8,
        admission=admission,
        admission_recommender_client=_FairestClient(MINIMUM),
        **options,
    )
    assert {r.job_id: r.min_gpus for r in result.jobs} == {"small": MINIMUM, "large": MINIMUM, "plain": None}
    return {r.job_id: (r.gpus, r.runtime_s) for r in result.jobs}


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("action_on", ["trigger", "continuous"])
def test_schedule_sizes_every_trained_job_without_contention(policy: str, action_on: str) -> None:
    options = {"policy": policy, "admission_policy_action_on": action_on}
    plain = (1, 50.0)
    assert _sizes("min-gpus", **options) == {"small": (2, 200.0), "large": (2, 800.0), "plain": plain}
    assert _sizes("prefer-8-gpus", **options) == {"small": (8, 50.0), "large": (8, 200.0), "plain": plain}


@pytest.mark.parametrize("policy", POLICIES)
def test_shrink_option_of_prefer_8_gpus_changes_no_other_policy(policy: str) -> None:
    def large(admission: str, **options: bool) -> int:
        return _sizes(admission, policy=policy, **options)["large"][0]

    assert large("prefer-8-gpus", admission_prefer_8_gpus_allow_shrink=False) == 16
    assert large("prefer-8-gpus", admission_allow_shrink=False) == 8  # that one is for the jain-fair policies
    assert large("min-gpus", admission_prefer_8_gpus_allow_shrink=False) == MINIMUM


@pytest.mark.parametrize("policy", ["consolidated-fcfs", "consolidated-backfill"])
def test_sizes_stay_within_the_quota_of_the_vc(policy: str) -> None:
    jobs = [{**_valid_job_spec(vc, orig_gpus=2), "submit_s": 0.0, "vc": vc} for vc in ("a", "b")]
    result = schedule(
        jobs,
        policy=policy,
        num_nodes=2,
        node_gpus=8,
        vc_quotas={"a": 4, "b": 12},
        vc_queues=True,
        admission="prefer-8-gpus",
        admission_recommender_client=_FairestClient(MINIMUM),
    )
    assert {r.job_id: r.gpus for r in result.jobs} == {"a": 4, "b": 8}


def test_job_waits_for_8_gpus_when_fewer_are_free() -> None:
    plain = {"job_id": "running", "gpus": 12, "nodes": 2, "duration_s": 500.0, "submit_s": 0.0}
    result = schedule(
        [plain, {**_valid_job_spec("new", orig_gpus=2), "submit_s": 10.0}],
        policy="consolidated-fcfs",
        num_nodes=2,
        node_gpus=8,
        admission="prefer-8-gpus",
        admission_recommender_client=_FairestClient(MINIMUM),
    )
    (new,) = [r for r in result.jobs if r.job_id == "new"]
    assert (new.gpus, new.start_s) == (8, 500.0)


# ---------------------------------------------------------------- the CLI


class _Service(BaseHTTPRequestHandler):
    """A recommender with the same minimum GPUs for every job, and no estimate of the duration."""

    def log_message(self, *args: object) -> None:
        pass

    def _answer(self, body: dict[str, Any]) -> None:
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps(body).encode("utf-8"))

    def do_GET(self) -> None:  # noqa: N802
        self._answer({"status": "ok"})

    def do_POST(self) -> None:  # noqa: N802
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        answer = {"job_id": request["job_id"], "recommended": True}
        if self.path == "/predictions/min-gpus":
            self._answer({**answer, "min_gpus": MINIMUM})
            return
        assert self.path == "/predictions/duration"  # no policy endpoint is used
        new = request["admission_policy"]
        self._answer({**answer, "gpus": new["new_gpus"], "nodes": new["new_nodes"], "est_duration_s": None})


@pytest.fixture
def service_url() -> Iterator[str]:
    server = HTTPServer(("127.0.0.1", 0), _Service)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()


@pytest.mark.parametrize(
    ("admission", "options", "new_gpus"),
    [
        ("min-gpus", [], {"small": 2, "large": 2}),
        ("prefer-8-gpus", [], {"small": 8, "large": 8}),
        ("prefer-8-gpus", ["--no-admission-prefer-8-gpus-allow-shrink"], {"small": 8}),
    ],
)
def test_cli_writes_the_new_size_and_the_minimum_of_each_resized_job(
    tmp_path: Path, service_url: str, admission: str, options: list[str], new_gpus: dict[str, int]
) -> None:
    jobs = tmp_path / "jobs.csv"
    jobs.write_text(
        "job_id,submit_s,gpus,duration_s,nodes,metadata.model_name,metadata.method,metadata.tokens_per_sample,metadata.batch_size\n"
        "small,0,4,100,1,m,f,100,64\n"
        "large,1000,16,100,2,m,f,100,64\n"
    )
    args = ["--jobs", str(jobs), "--num-nodes", "2", "--node-gpus", "8", "--out", str(tmp_path / "out.csv")]
    args += ["--admission-policy", admission, "--admission-recommender-url", service_url, *options]
    proc = subprocess.run([sys.executable, "-m", "kavier.cli", "cluster", *args], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    summary = json.loads(proc.stdout)
    assert summary["recommender_asked_jobs"] == 2 and summary["recommender_unknown_min_gpus_jobs"] == 0
    details = json.loads((tmp_path / f"out-summary-{admission}-details.json").read_text())
    resized = {job["job_id"]: job["admission_policy"] for job in details}
    assert {job_id: policy["resources"]["new_gpus"] for job_id, policy in resized.items()} == new_gpus
    assert {policy["min_gpus"] for policy in resized.values()} == {MINIMUM}
