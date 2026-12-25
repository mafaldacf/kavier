"""Tests for the alpha-fair-thr-resize admission policies (the size comes from the service's
``POST /policies/alpha-fair``)."""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from kavier.sdk.cluster import schedule
from kavier.sdk.cluster.core.admission import AlphaFairThrResize
from kavier.sdk.cluster.core.admission.recommender import AlphaSize, AlphaSizeRequest, Recommendation

POLICIES = ["distributed-fcfs", "distributed-backfill", "consolidated-fcfs", "consolidated-backfill"]
METADATA = {
    "metadata.model_name": "granite-3.1-8b-instruct",
    "metadata.method": "full",
    "metadata.tokens_per_sample": "20000",
    "metadata.batch_size": "8",
}


class _AlphaClient:
    """A recommendation client without HTTP.

    /policies/alpha-fair gives ``size(request)`` GPUs (None: no throughput for the job), with gain ``gpus / 10``. It
    fails when ``fails`` is set. /predictions/duration answers ``300 / gpus`` seconds, so the test tells it apart from a
    linear rescale.
    """

    def __init__(self, size: Callable[[AlphaSizeRequest], int | None], fails: bool = False) -> None:
        self.size, self.fails = size, fails
        self.requests: list[AlphaSizeRequest] = []
        self.duration_requests: list[Any] = []
        self.last_fallback_reason: str | None = None

    def recommend_alpha_fair(self, request: AlphaSizeRequest) -> AlphaSize | None:
        self.requests.append(request)
        if self.fails:  # what the client does after an error with on_error="fallback"
            self.last_fallback_reason = "unavailable"
            return None
        gpus = self.size(request)
        if gpus is None:
            return AlphaSize(None, None, None, None, {"recommended": False})
        return AlphaSize(gpus, gpus / 10, 5.0 * gpus, 20.0, {"gpus": gpus, "reason": "more-expected"})

    def recommend_jain_fair(self, request: object) -> None:
        raise AssertionError("alpha-fair-thr-resize must never call /policies/jain-fair")

    def predict_duration(self, request: Any) -> Recommendation:
        self.duration_requests.append(request)
        return Recommendation(gpus=request.target_gpus, nodes=1, duration_s=300.0 / request.target_gpus)


def _spec(submit_s: float, vc: str = "", metadata: dict[str, str] | None = None) -> dict[str, Any]:
    return {
        "job_id": f"j{submit_s:g}",
        "submit_s": submit_s,
        "gpus": 4,
        "nodes": 1,
        "duration_s": 100.0,
        "vc": vc,
        "metadata": dict(METADATA if metadata is None else metadata),
    }


def _policy(
    client: _AlphaClient | None,
    specs: dict[int, dict[str, Any]] | None = None,
    continuous: bool = True,
    ceiling_set_by: str = "pending_jobs_all",
) -> AlphaFairThrResize:
    """The policy under test. ``continuous`` by default, so a test needs no queue contention to get a size."""
    return AlphaFairThrResize(
        cluster_capacity_gpus=16,
        node_capacities=[8, 8],
        recommend=getattr(client, "predict_duration", None),
        job_specs=specs or {0: _spec(0.0), 1: _spec(10.0), 2: _spec(20.0)},
        continuous=continuous,
        ceiling_set_by=ceiling_set_by,
    )


def _anything(_g: int) -> bool:
    return True


def _free(request: AlphaSizeRequest) -> int:
    return max(1, request.free_gpus)


# ---------------------------------------------------------------- the request


def test_acts_on_every_job_when_continuous() -> None:
    policy = _policy(_AlphaClient(_free))
    assert policy.admit(0.0, 0, 4, 100.0, [], [], _anything) == (16, 300.0 / 16)
    assert policy.for_queue("a").continuous  # each VC queue's copy also skips the trigger


def test_sizes_jobs_only_while_the_queue_contention_trigger_is_on() -> None:
    client = _AlphaClient(lambda r: 2)
    policy = _policy(client, continuous=False)
    # Nothing waits: the trigger is off, so the job keeps its size and the service is not asked
    assert policy.admit(0.0, 0, 4, 100.0, [], [], _anything) == (4, 100.0)
    assert client.requests == [] and policy.gains == {}
    # A 4-GPU job has waited 1000 s, far above its threshold: the trigger is on
    assert policy.admit(1000.0, 1, 4, 100.0, [(4, 0.0, 0, 7)], [12], _anything, running_idx=[8]) == (2, 150.0)
    assert len(client.requests) == 1 and policy.gains == {1: 0.2}
    # The mean duration counts every admitted job, sized or not
    policy.admit(1000.0, 2, 4, 100.0, [(4, 0.0, 0, 7)], [12], _anything, running_idx=[8])
    assert client.requests[-1].mean_duration_s == pytest.approx((100.0 + 150.0) / 2)


def test_request_carries_the_free_gpus_the_bar_the_past_submits_and_the_mean_duration() -> None:
    client = _AlphaClient(lambda r: 8 if r.bar is None else 2)
    policy = _policy(client)
    assert policy.admit(0.0, 0, 4, 100.0, [], [], _anything) == (8, 37.5)
    first = client.requests[0]
    assert (first.free_gpus, first.bar, first.recent_submits_s) == (16, None, ())
    assert first.mean_duration_s == 100.0  # nothing admitted yet: the job's own duration
    assert (first.orig_gpus, first.max_nodes, first.trace_start_s, first.now_s) == (4, 2, 0.0, 0.0)
    assert first.candidate_gpus == (1, 2, 4)  # powers of two up to the largest request (4)
    assert first.training == {
        "model_name": "granite-3.1-8b-instruct",
        "method": "full",
        "tokens_per_sample": 20000,
        "batch_size": 8,
    }
    assert policy.gains == {0: 0.8}

    # job 0 waits for its 8 GPUs and a 3-GPU job runs: 16 - 3 - 8 = 5 GPUs are free
    assert policy.admit(10.0, 1, 4, 100.0, [(8, 0.0, 0, 0)], [3], _anything, running_idx=[7]) == (2, 150.0)
    second = client.requests[1]
    assert (second.free_gpus, second.bar, second.recent_submits_s) == (5, 0.8, (0.0,))
    assert second.mean_duration_s == 37.5  # job 0's duration after the resize
    assert policy.admit(20.0, 2, 4, 100.0, [(8, 0.0, 0, 0), (2, 10.0, 0, 1)], [], _anything) == (2, 150.0)
    third = client.requests[2]
    assert (third.free_gpus, third.bar, third.recent_submits_s) == (6, 0.8, (0.0, 10.0))
    assert third.mean_duration_s == pytest.approx((37.5 + 150.0) / 2)


def test_bar_uses_only_the_queued_jobs_with_a_known_gain() -> None:
    client = _AlphaClient(lambda r: 2)
    policy = _policy(client)
    policy.gains = {0: 0.9, 1: 0.3}
    # job 0 runs, so its larger gain does not count. A pending entry without an index and job 5 have no gain.
    policy.admit(30.0, 2, 4, 100.0, [(1, 10.0, 0, 1), (1, 11.0, 0), (1, 12.0, 0, 5)], [2], _anything, running_idx=[0])
    assert client.requests[-1].bar == 0.3
    # Jobs 0 and 1 both run: they have gains but set no bar
    policy.admit(30.0, 2, 4, 100.0, [(1, 12.0, 0, 5)], [2, 1], _anything, running_idx=[0, 1])
    assert client.requests[-1].bar is None


def _own_size(request: AlphaSizeRequest) -> int:
    """Answers 2 GPUs, or the job's own size when it is a gain lookup (no free GPUs)."""
    return request.orig_gpus if request.free_gpus == 0 else 2


def test_ceiling_set_by_pending_jobs_asks_once_for_the_gain_of_a_job_the_policy_did_not_size() -> None:
    client = _AlphaClient(_own_size)
    specs = {0: _spec(0.0), 1: _spec(10.0), 7: _spec(5.0)}
    queued = [(3, 5.0, 0, 7)]  # job 7 was never sized, so it has no gain of its own
    # Resized jobs only: job 7 sets no bar and the service is not asked about it
    _policy(client, specs, ceiling_set_by="pending_jobs_resized").admit(10.0, 0, 4, 100.0, queued, [], _anything)
    assert len(client.requests) == 1 and client.requests[0].bar is None

    # Every pending job by default
    client = _AlphaClient(_own_size)
    default = AlphaFairThrResize(cluster_capacity_gpus=16, node_capacities=[8, 8], job_specs=specs)
    assert default.ceiling_set_by == "pending_jobs_all"
    policy = _policy(client, specs)
    policy.admit(10.0, 0, 4, 100.0, queued, [], _anything)
    lookup, own = client.requests
    assert (lookup.job_id, lookup.orig_gpus, lookup.free_gpus, lookup.bar) == ("j5", 3, 0, None)
    assert own.job_id == "j0" and own.bar == pytest.approx(0.3)  # the gain of job 7 at its 3 GPUs
    # The gain is kept, so the next arrival does not ask again
    policy.admit(10.0, 1, 4, 100.0, queued, [], _anything)
    assert len(client.requests) == 3 and client.requests[-1].bar == pytest.approx(0.3)


def test_ceiling_set_by_pending_jobs_skips_jobs_whose_own_size_has_no_known_gain() -> None:
    # A lookup answers at least 4 GPUs, as for a job whose minimum is 4
    client = _AlphaClient(lambda r: max(4, r.orig_gpus) if r.free_gpus == 0 else 2)
    specs = {0: _spec(0.0), 7: _spec(5.0), 8: _spec(6.0, metadata={})}
    policy = _policy(client, specs)
    # Job 7 waits with 2 GPUs, below its minimum. Job 8 has no training fields, so the service is not asked.
    policy.admit(10.0, 0, 4, 100.0, [(2, 5.0, 0, 7), (4, 6.0, 0, 8)], [], _anything)
    assert [r.job_id for r in client.requests] == ["j5", "j0"]
    assert client.requests[-1].bar is None and policy.unsized_gains == {(7, 2): None, (8, 4): None}


@pytest.mark.parametrize(
    ("ceiling_set_by", "bar"),
    [
        ("pending_jobs_resized", 0.3),
        ("pending_jobs_all", 0.4),
        ("pending_and_running_jobs_all", 0.9),
        ("pending_and_running_jobs_resized", 0.9),
    ],
)
def test_ceiling_set_by_picks_the_jobs_that_set_the_bar(ceiling_set_by: str, bar: float) -> None:
    client = _AlphaClient(_own_size)
    specs = {i: _spec(float(i)) for i in (0, 1, 2, 7, 8)}
    policy = _policy(client, specs, ceiling_set_by=ceiling_set_by)
    policy.gains = {0: 0.9, 1: 0.3}  # job 0 runs and job 1 waits, both sized
    # Job 7 waits and job 8 runs, both never sized. The gain of job 7 at its 4 GPUs is 0.4.
    queued = [(1, 1.0, 0, 1), (4, 7.0, 0, 7)]
    policy.admit(10.0, 2, 4, 100.0, queued, [2, 5], _anything, running_idx=[0, 8])
    assert client.requests[-1].bar == pytest.approx(bar)
    # Only pending_and_running_jobs_all asks for the gain of a running job that was never sized
    assert ("j8" in [r.job_id for r in client.requests]) == (ceiling_set_by == "pending_and_running_jobs_all")


def test_ceiling_set_by_pending_and_running_jobs_counts_running_jobs_the_policy_did_not_size() -> None:
    client = _AlphaClient(_own_size)
    specs = {i: _spec(float(i)) for i in (0, 1, 7, 8)}
    policy = _policy(client, specs, ceiling_set_by="pending_and_running_jobs_all")
    # Job 7 waits with 4 GPUs (gain 0.4) and job 8 runs with 5 (gain 0.5). The running job -1 is unknown.
    queued = [(4, 7.0, 0, 7)]
    policy.admit(10.0, 0, 4, 100.0, queued, [5, 1], _anything, running_idx=[8, -1])
    assert [r.job_id for r in client.requests] == ["j7", "j8", "j0"]
    assert client.requests[-1].bar == pytest.approx(0.5)
    # Both gains are kept, so the next arrival does not ask again
    policy.admit(10.0, 1, 4, 100.0, queued, [5, 1], _anything, running_idx=[8, -1])
    assert len(client.requests) == 4


def test_ceiling_set_by_rejects_other_values() -> None:
    with pytest.raises(ValueError, match="ceiling_set_by"):
        _policy(None, ceiling_set_by="running_jobs")
    with pytest.raises(ValueError, match="admission_alpha_ceiling_set_by"):
        schedule(_jobs(), num_nodes=2, node_gpus=8, admission_alpha_ceiling_set_by="running_jobs")


def test_candidates_stop_at_the_largest_request_of_the_vc_and_skip_sizes_that_never_start() -> None:
    client = _AlphaClient(lambda r: 2)
    specs = {0: {**_spec(0.0, vc="a"), "gpus": 3}, 1: {**_spec(10.0, vc="b"), "gpus": 16}, 2: _spec(20.0, vc="a")}
    policy = _policy(client, specs)
    policy.admit(0.0, 0, 3, 100.0, [], [], _anything)
    assert client.requests[-1].candidate_gpus == (1, 2, 3, 4)  # VC a asks for at most 4 GPUs, plus the own 3
    policy.admit(10.0, 1, 16, 100.0, [], [], lambda g: g <= 8)  # 16 GPUs never fit VC b's quota
    assert client.requests[-1].candidate_gpus == (1, 2, 4, 8, 16)  # the own size stays, as in jain-fair-thr-resize


def test_free_gpus_stay_within_the_vc_quota() -> None:
    specs = {0: _spec(0.0, "a"), 1: _spec(1.0, "a"), 2: _spec(2.0, "b"), 3: _spec(3.0, "a"), 4: _spec(4.0, "a")}
    client = _AlphaClient(lambda r: 1)
    policy = _policy(client, specs)

    def within_quota_of_6(g: int) -> bool:
        return g <= 6

    # VC "a" runs 2 GPUs (job 0) and holds 1 for a pending job (3). VC "b" runs 4 GPUs (job 2).
    # The cluster has 16 - 6 - 1 = 9 free, but VC "a" has only 6 - 2 - 1 = 3 left.
    policy.admit(5.0, 4, 4, 100.0, [(1, 3.0, 0, 3)], [2, 4], within_quota_of_6, running_idx=[0, 2])
    assert client.requests[-1].free_gpus == 3
    # Never below 0, even when the VC is over its quota (its jobs started before the policy shrank them)
    policy.admit(5.0, 4, 4, 100.0, [], [6, 4], within_quota_of_6, running_idx=[0, 1])
    assert client.requests[-1].free_gpus == 0


def test_free_gpus_without_a_quota_count_every_running_and_pending_job() -> None:
    client = _AlphaClient(lambda r: 1)
    policy = _policy(client)
    policy.admit(5.0, 1, 4, 100.0, [(4, 1.0, 0), (2, 2.0, 0)], [8, 4], _anything, running_idx=[7, 8])
    assert client.requests[-1].free_gpus == 0  # 16 - 12 - 6, floored at 0


# ---------------------------------------------------------------- the answer


def test_duration_request_gets_the_throughputs_of_the_answer() -> None:
    client = _AlphaClient(lambda r: 2)
    policy = _policy(client)
    assert policy.admit(0.0, 0, 4, 100.0, [], [], _anything) == (2, 150.0)
    (request,) = client.duration_requests
    assert (request.orig_gpus, request.target_gpus) == (4, 2)
    assert (request.new_throughput, request.orig_throughput) == (10.0, 20.0)
    assert policy.alpha_details[0] == {"gpus": 2, "reason": "more-expected"}
    assert policy.resizes[0].new_gpus == 2 and policy.recommendation_source[0] == "service"


def test_answer_of_the_requested_size_keeps_the_job_and_its_gain() -> None:
    client = _AlphaClient(lambda r: 4)
    policy = _policy(client)
    assert policy.admit(0.0, 0, 4, 100.0, [], [], _anything) == (4, 100.0)
    assert client.duration_requests == [] and policy.resizes == {}
    assert policy.gains == {0: 0.4}  # it runs on 4 GPUs, so its gain at 4 GPUs sets later bars


def test_infeasible_answer_keeps_the_job_and_stores_no_gain() -> None:
    client = _AlphaClient(lambda r: 12)
    policy = _policy(client)
    assert policy.admit(0.0, 0, 4, 100.0, [], [], lambda g: g <= 8) == (4, 100.0)
    assert policy.resize_skipped == {0} and policy.recommendation_fallback_reason[0] == "infeasible-size"
    assert policy.gains == {}  # the gain was for 12 GPUs, not the 4 the job runs on


@pytest.mark.parametrize(
    ("client", "reason"),
    [
        (_AlphaClient(_free, fails=True), "unavailable"),  # the request failed
        (_AlphaClient(lambda r: None), "no-valid-size"),  # the service has no throughput for the job
    ],
)
def test_no_size_keeps_the_job_and_records_the_skip(client: _AlphaClient, reason: str) -> None:
    policy = _policy(client)
    assert policy.admit(0.0, 0, 4, 100.0, [], [], _anything) == (4, 100.0)
    assert policy.resizes == {} and policy.resize_skipped == {0} and policy.gains == {}
    assert (policy.recommendation_source[0], policy.recommendation_fallback_reason[0]) == ("fallback", reason)
    assert client.duration_requests == []
    # The next sizing starts clean: with an answer the job is resized as usual
    client.fails, client.size = False, lambda r: 2
    assert policy.admit(0.0, 0, 4, 100.0, [], [], _anything) == (2, 150.0)
    assert 0 not in policy.recommendation_fallback_reason


def test_jobs_without_all_the_training_fields_or_a_service_keep_their_size() -> None:
    incomplete = {k: v for k, v in METADATA.items() if k != "metadata.batch_size"}
    client = _AlphaClient(_free)
    policy = _policy(client, {0: _spec(0.0, metadata=incomplete), 1: _spec(1.0)})
    assert policy.admit(0.0, 0, 4, 100.0, [], [], _anything) == (4, 100.0)
    assert client.requests == [] and policy.resize_skipped == set()
    assert _policy(None).admit(0.0, 0, 4, 100.0, [], [], _anything) == (4, 100.0)


def test_mean_duration_ignores_jobs_that_take_no_time() -> None:
    client = _AlphaClient(lambda r: 4)
    policy = _policy(client)
    policy.admit(0.0, 0, 4, 0.0, [], [], _anything)  # e.g. failed at start
    policy.admit(5.0, 1, 4, 60.0, [], [], _anything)
    policy.admit(10.0, 2, 4, 100.0, [], [], _anything)
    assert client.requests[-1].mean_duration_s == 60.0


def test_queue_copies_share_the_gains_details_durations_and_submits() -> None:
    policy = _policy(_AlphaClient(_free))
    copy = policy.for_queue("a")
    for name in ("gains", "unsized_gains", "alpha_details", "_durations", "_submits"):
        assert getattr(copy, name) is getattr(policy, name)
    assert copy._quotas is not policy._quotas


# ---------------------------------------------------------------- schedule()


def _jobs() -> list[dict[str, Any]]:
    """16 GPUs. Three trained jobs arrive at t=0, 10 and 20, then one without training metadata."""
    jobs = [
        {"submit_s": float(t), "gpus": 4, "duration_s": 100.0, "nodes": 1, "job_id": name, "metadata": METADATA}
        for t, name in ((0, "a"), (10, "b"), (20, "c"))
    ]
    return [*jobs, {"submit_s": 30.0, "gpus": 2, "duration_s": 50.0, "nodes": 1, "job_id": "d"}]


@pytest.mark.parametrize("policy", POLICIES)
def test_schedule_resizes_every_trained_job_and_drops_none(policy: str) -> None:
    # a gets 12 GPUs (gain 1.2) and runs until t=25. b gets 10 (gain 1.0) and waits for a. c gets 2.
    client = _AlphaClient(lambda r: {0.0: 12, 10.0: 10}.get(r.now_s, 2))
    result = schedule(
        _jobs(),
        policy=policy,
        num_nodes=2,
        node_gpus=8,
        admission="alpha-fair-thr-resize",
        admission_recommend=client.predict_duration,
        admission_policy_action_on="continuous",
    )
    rec = {r.job_id: r for r in result.jobs}
    assert sorted(rec) == ["a", "b", "c", "d"] and result.admission == "alpha-fair-thr-resize"
    assert [(rec[j].gpus, rec[j].runtime_s) for j in "abc"] == [(12, 25.0), (10, 30.0), (2, 150.0)]
    assert all(rec[j].resized and rec[j].alpha["reason"] == "more-expected" for j in "abc")
    assert not rec["d"].resized and rec["d"].alpha == {} and (rec["d"].gpus, rec["d"].runtime_s) == (2, 50.0)
    # c sees the gain of the queued job b as the bar, not the larger gain of the running job a
    assert [r.bar for r in client.requests] == [None, None, 1.0]
    assert [r.free_gpus for r in client.requests] == [16, 4, 0]
    assert [r.recent_submits_s for r in client.requests] == [(), (0.0,), (0.0, 10.0)]
    assert [r.new_throughput for r in client.duration_requests] == [60.0, 50.0, 10.0]


@pytest.mark.parametrize("policy", POLICIES)
def test_schedule_bar_counts_a_queued_job_the_policy_did_not_size_by_default(policy: str) -> None:
    # a gets 13 GPUs and runs until t=23. The service has no size for b, so b keeps 4 GPUs and waits for a.
    def size(r: AlphaSizeRequest) -> int | None:
        if r.free_gpus == 0:  # the gain lookup of b
            return r.orig_gpus
        return {0.0: 13, 10.0: None}.get(r.now_s, 2)

    client = _AlphaClient(size)
    schedule(
        _jobs(),
        policy=policy,
        num_nodes=2,
        node_gpus=8,
        admission="alpha-fair-thr-resize",
        admission_recommend=client.predict_duration,
        admission_policy_action_on="continuous",
    )
    # c arrives at t=20: the service is asked for the gain of the queued b at its 4 GPUs, which sets c's bar
    assert [(r.job_id, r.free_gpus) for r in client.requests] == [("a", 16), ("b", 3), ("b", 0), ("c", 0)]
    assert client.requests[-1].bar == pytest.approx(0.4)


@pytest.mark.parametrize("policy", POLICIES)
def test_schedule_without_queue_contention_keeps_every_job(policy: str) -> None:
    client = _AlphaClient(lambda r: 2)
    result = schedule(
        _jobs(),
        policy=policy,
        num_nodes=2,
        node_gpus=8,
        admission="alpha-fair-thr-resize",
        admission_recommend=client.predict_duration,
    )
    # Three 4-GPU jobs fit in 16 GPUs, so no job waits and the trigger never turns on
    assert all(not r.resized and r.gpus == (2 if r.job_id == "d" else 4) for r in result.jobs)
    assert client.requests == []


@pytest.mark.parametrize("policy", POLICIES)
def test_schedule_with_continuous_resizes_every_trained_job_without_queue_contention(policy: str) -> None:
    client = _AlphaClient(lambda r: 2)
    result = schedule(
        _jobs(),
        policy=policy,
        num_nodes=2,
        node_gpus=8,
        admission="alpha-fair-thr-resize",
        admission_recommend=client.predict_duration,
        admission_policy_action_on="continuous",
    )
    # The same jobs as above, but no trigger is needed: every trained job gets 2 GPUs
    rec = {r.job_id: r for r in result.jobs}
    assert [(rec[j].gpus, rec[j].runtime_s, rec[j].resized) for j in "abc"] == [(2, 150.0, True)] * 3
    assert not rec["d"].resized and len(client.requests) == 3


@pytest.mark.parametrize("admission", ["alpha-fair-thr-resize"])
def test_schedule_needs_the_service(admission: str) -> None:
    with pytest.raises(ValueError, match=f"{admission}.*admission_recommend"):
        schedule(_jobs(), num_nodes=2, node_gpus=8, admission=admission)


@pytest.mark.parametrize("admission", ["alpha-fair-thr-resize"])
def test_cli_requires_the_recommender_url(tmp_path: Path, admission: str) -> None:
    jobs = tmp_path / "jobs.csv"
    jobs.write_text("job_id,submit_s,gpus,duration_s,nodes\nj1,0,4,100,1\n")
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "kavier.cli",
            "cluster",
            "--jobs",
            str(jobs),
            "--policy",
            "consolidated-backfill",
            "--num-nodes",
            "2",
            "--node-gpus",
            "8",
            "--admission-policy",
            admission,
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 2 and f"{admission} needs --admission-recommender-url" in proc.stderr
