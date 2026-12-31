"""alpha-fair-thr-resize in the simulator: ``schedule()`` and the CLI. The other tests are in
internal/admission/tests of the parent repository."""

from __future__ import annotations

import random
from typing import Any

import pytest
from alpha_fakes import METADATA, _AlphaClient, _policy

from admission_policies.recommender import AlphaSizeRequest
from kavier.sdk.cluster import schedule

POLICIES = ["distributed-fcfs", "distributed-backfill", "consolidated-fcfs", "consolidated-backfill"]


# ---------------------------------------------------------------- the request


def test_ceiling_set_by_rejects_other_values() -> None:
    with pytest.raises(ValueError, match="ceiling_set_by"):
        _policy(None, ceiling_set_by="running_jobs")
    with pytest.raises(ValueError, match="admission_alpha_ceiling_set_by"):
        schedule(_jobs(), num_nodes=2, node_gpus=8, admission_alpha_ceiling_set_by="running_jobs")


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
        admission_recommender_client=client,
        admission_policy_action_on="continuous",
    )
    rec = {r.job_id: r for r in result.jobs}
    assert sorted(rec) == ["a", "b", "c", "d"] and result.admission == "alpha-fair-thr-resize"
    assert [(rec[j].gpus, rec[j].runtime_s) for j in "abc"] == [(12, 25.0), (10, 30.0), (2, 150.0)]
    assert all(rec[j].resized and rec[j].alpha["reason"] == "more-expected" for j in "abc")
    assert not rec["d"].resized and rec["d"].alpha == {} and (rec["d"].gpus, rec["d"].runtime_s) == (2, 50.0)
    # By default, running jobs count too. Job a runs when b and c arrive, and has the largest gain.
    assert [r.largest_gain for r in client.requests] == [None, 1.2, 1.2]
    assert [r.free_gpus for r in client.requests] == [16, 4, 0]
    assert [r.recent_submits_s for r in client.requests] == [(), (0.0,), (0.0, 10.0)]
    assert [r.new_throughput for r in client.duration_requests] == [60.0, 50.0, 10.0]


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize(("default", "expected"), [(None, "NVIDIA-H100-PCIe"), ("L40S", "L40S")])
def test_the_service_sizes_every_job_for_the_default_or_the_gpu_model_in_the_trace(
    default: str | None, expected: str, policy: str
) -> None:
    metadata = {**METADATA, "resources.gpu_model": "NVIDIA-H100-PCIe"}
    client = _AlphaClient(lambda r: 2)
    schedule(
        [{**job, "metadata": metadata} for job in _jobs()],
        policy=policy,
        num_nodes=2,
        node_gpus=8,
        admission="alpha-fair-thr-resize",
        admission_recommender_client=client,
        admission_policy_action_on="continuous",
        admission_default_gpu_model=default,
    )
    assert client.requests and client.duration_requests
    assert {r.gpu_model for r in [*client.requests, *client.duration_requests]} == {expected}


@pytest.mark.parametrize(("quotas", "free"), [(None, [72, 68, 64]), ({"a": 60}, [60, 56, 52])])
@pytest.mark.parametrize("policy", ["consolidated-fcfs", "consolidated-backfill"])
def test_free_gpus_follow_the_vc_quota_with_nodes_of_different_sizes(
    policy: str, quotas: dict[str, int] | None, free: list[int]
) -> None:
    # 72 GPUs, but the largest job that can be split evenly over the nodes has 54
    client = _AlphaClient(lambda r: r.orig_gpus)
    schedule(
        [{**job, "vc": "a"} for job in _jobs()],
        policy=policy,
        node_capacities=[8] * 6 + [4] * 6,
        vc_quotas=quotas,
        admission="alpha-fair-thr-resize",
        admission_recommender_client=client,
        admission_policy_action_on="continuous",
    )
    assert [r.free_gpus for r in client.requests] == free


class _SharedClient(_AlphaClient):
    """Shared by the per-VC copies of the policy, as the HTTP client is, so one list has the requests of all VCs."""

    def __deepcopy__(self, memo: dict[int, Any]) -> _SharedClient:
        return self


@pytest.mark.parametrize("vc_queues", [False, True])
@pytest.mark.parametrize("policy", POLICIES)
def test_average_duration_counts_only_the_jobs_finished_at_each_arrival(policy: str, vc_queues: bool) -> None:
    rng = random.Random(7)
    jobs = [
        {
            "submit_s": 20.0 * i,
            "gpus": rng.choice([1, 2, 4, 8]),
            "duration_s": float(rng.choice([0, 30, 200, 900])),
            "nodes": 1,
            "job_id": f"j{i}",
            "metadata": METADATA,
            "vc": rng.choice("ab"),
        }
        for i in range(60)
    ]
    client = _SharedClient(lambda r: 4)
    result = schedule(
        jobs,
        policy=policy,
        num_nodes=2,
        node_gpus=8,
        vc_queues=vc_queues,
        vc_quotas={"a": 8, "b": 16} if vc_queues else None,
        admission="alpha-fair-thr-resize",
        admission_recommender_client=client,
        admission_policy_action_on="continuous",
    )
    seen: list[float | None] = []
    for request in client.requests:
        finished = [r.runtime_s for r in result.jobs if r.end_s <= request.now_s and r.runtime_s > 0]
        expected = sum(finished) / len(finished) if finished else None
        assert request.avg_duration_s == (None if expected is None else pytest.approx(expected))
        seen.append(expected)
    assert seen[0] is None and seen[-1] is not None and len(set(seen)) > 5  # the average moves during the run


@pytest.mark.parametrize("policy", POLICIES)
def test_schedule_largest_gain_counts_a_queued_job_the_policy_did_not_size(policy: str) -> None:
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
        admission_recommender_client=client,
        admission_policy_action_on="continuous",
        admission_alpha_ceiling_set_by="pending_jobs_all",
    )
    # c arrives at t=20: the service is asked for the gain of the queued b at its 4 GPUs, the largest one for c
    assert [(r.job_id, r.free_gpus) for r in client.requests] == [("a", 16), ("b", 3), ("b", 0), ("c", 0)]
    assert client.requests[-1].largest_gain == pytest.approx(0.4)


@pytest.mark.parametrize("vc_queues", [False, True])
@pytest.mark.parametrize("policy", POLICIES)
def test_schedule_counts_the_jobs_with_unknown_minimum_gpus(policy: str, vc_queues: bool) -> None:
    client = _SharedClient(lambda r: 2)
    client.unknown_min_gpus = {"a", "c"}
    result = schedule(
        [{**job, "vc": vc} for job, vc in zip(_jobs(), "xyyx", strict=True)],
        policy=policy,
        num_nodes=2,
        node_gpus=8,
        vc_queues=vc_queues,
        vc_quotas={"x": 8, "y": 8} if vc_queues else None,
        admission="alpha-fair-thr-resize",
        admission_recommender_client=client,
        admission_policy_action_on="continuous",
    )
    assert {r.job_id for r in result.jobs if r.min_gpus_unknown} == {"a", "c"}
    assert result.cluster.n_unknown_min_gpus == 2
    assert {r.job_id for r in result.jobs if r.recommender_asked} == {r.job_id for r in client.requests if r.free_gpus}
    assert result.cluster.n_recommender_asked == 3


@pytest.mark.parametrize("policy", POLICIES)
def test_schedule_counts_a_job_without_a_size_once(policy: str) -> None:
    # a gets 13 GPUs and b waits for it without a size, so the service is asked about b again when c arrives
    client = _AlphaClient(lambda r: {"a": 13, "b": None}.get(r.job_id, 2))
    result = schedule(
        _jobs(),
        policy=policy,
        num_nodes=2,
        node_gpus=8,
        admission="alpha-fair-thr-resize",
        admission_recommender_client=client,
        admission_policy_action_on="continuous",
    )
    assert [r.job_id for r in client.requests] == ["a", "b", "b", "c"]
    assert [r.job_id for r in result.jobs if r.resize_skipped] == ["b"]
    assert result.cluster.n_resize_skipped == 1
    assert result.cluster.n_recommender_asked == 3


@pytest.mark.parametrize("policy", POLICIES)
def test_schedule_without_queue_contention_keeps_every_job(policy: str) -> None:
    client = _AlphaClient(lambda r: 2)
    result = schedule(
        _jobs(),
        policy=policy,
        num_nodes=2,
        node_gpus=8,
        admission="alpha-fair-thr-resize",
        admission_recommender_client=client,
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
        admission_recommender_client=client,
        admission_policy_action_on="continuous",
    )
    # The same jobs as above, but no trigger is needed: every trained job gets 2 GPUs
    rec = {r.job_id: r for r in result.jobs}
    assert [(rec[j].gpus, rec[j].runtime_s, rec[j].resized) for j in "abc"] == [(2, 150.0, True)] * 3
    assert not rec["d"].resized and len(client.requests) == 3


@pytest.mark.parametrize("admission", ["alpha-fair-thr-resize"])
def test_schedule_needs_the_service(admission: str) -> None:
    with pytest.raises(ValueError, match=f"{admission}.*admission_recommender_client"):
        schedule(_jobs(), num_nodes=2, node_gpus=8, admission=admission)
