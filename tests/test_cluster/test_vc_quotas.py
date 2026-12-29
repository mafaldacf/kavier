"""Tests for VC quota enforcement across all four scheduling policies."""

from __future__ import annotations

import warnings

import pytest

from kavier.sdk.cluster import schedule
from kavier.sdk.cluster.core import engine


@pytest.fixture
def strict_fairshare(monkeypatch):
    """Switch fair-share delay to the strict definition (quota must be the SOLE blocker)."""
    monkeypatch.setattr(engine, "FAIRSHARE_SOLE_BLOCKER_ONLY", True)


def _jobs(submit_gpus_dur_vc: list[tuple[float, int, float, str]]) -> list[dict]:
    return [
        {"submit_s": s, "gpus": g, "duration_s": d, "nodes": 1, "job_id": str(i), "vc": vc}
        for i, (s, g, d, vc) in enumerate(submit_gpus_dur_vc)
    ]


POLICIES = [
    "distributed-fcfs",
    "distributed-backfill",
    "consolidated-fcfs",
    "consolidated-backfill",
]


@pytest.mark.parametrize("policy", POLICIES)
def test_quota_delays_second_job_in_same_vc(policy):
    """Two jobs in the same VC, quota = 4 GPUs. Second must wait for first to finish."""
    # cluster: 1 node x 8 GPUs; quota for vc_a = 4
    # job0: submit=0, gpus=4, dur=10  -> starts at 0, ends at 10
    # job1: submit=0, gpus=4, dur=10  -> would start at 0 but quota blocks it until job0 ends
    jobs = _jobs([(0.0, 4, 10.0, "vc_a"), (0.0, 4, 10.0, "vc_a")])
    result = schedule(
        jobs,
        policy=policy,
        num_nodes=1,
        node_gpus=8,
        vc_quotas={"vc_a": 4},
    )
    starts = {r.job_id: r.start_s for r in result.jobs}
    assert starts["0"] == pytest.approx(0.0)
    assert starts["1"] == pytest.approx(10.0), (
        f"policy={policy}: job1 should start after job0 ends due to quota, got {starts['1']}"
    )


@pytest.mark.parametrize("policy", POLICIES)
def test_quota_does_not_affect_different_vcs(policy):
    """Two jobs in different VCs can run concurrently even with tight per-VC quotas."""
    # cluster: 1 node x 8 GPUs; quota vc_a=4, vc_b=4
    # both jobs should start at 0 since they belong to different VCs
    jobs = _jobs([(0.0, 4, 10.0, "vc_a"), (0.0, 4, 10.0, "vc_b")])
    result = schedule(
        jobs,
        policy=policy,
        num_nodes=1,
        node_gpus=8,
        vc_quotas={"vc_a": 4, "vc_b": 4},
    )
    starts = {r.job_id: r.start_s for r in result.jobs}
    assert starts["0"] == pytest.approx(0.0)
    assert starts["1"] == pytest.approx(0.0), (
        f"policy={policy}: jobs in different VCs should not block each other, got {starts}"
    )


@pytest.mark.parametrize("policy", POLICIES)
def test_no_quota_arg_is_unchanged(policy):
    """Without vc_quotas, behaviour is identical to the no-quota baseline."""
    jobs = _jobs([(0.0, 4, 10.0, "vc_a"), (0.0, 4, 10.0, "vc_a")])
    result_no_quota = schedule(jobs, policy=policy, num_nodes=1, node_gpus=8)
    result_with_none = schedule(jobs, policy=policy, num_nodes=1, node_gpus=8, vc_quotas=None)
    starts_no = {r.job_id: r.start_s for r in result_no_quota.jobs}
    starts_none = {r.job_id: r.start_s for r in result_with_none.jobs}
    assert starts_no == starts_none


@pytest.mark.parametrize("policy", POLICIES)
def test_unknown_vc_in_quota_dict_is_uncapped(policy):
    """A job whose VC is not in vc_quotas is uncapped (treated as unlimited)."""
    # cluster: 1 node x 8 GPUs; only vc_a has a quota
    # vc_b has no entry -> should start immediately even when vc_a is full
    jobs = _jobs(
        [
            (0.0, 4, 10.0, "vc_a"),  # fills vc_a quota
            (0.0, 4, 10.0, "vc_b"),  # vc_b is uncapped
        ]
    )
    result = schedule(
        jobs,
        policy=policy,
        num_nodes=1,
        node_gpus=8,
        vc_quotas={"vc_a": 4},
    )
    starts = {r.job_id: r.start_s for r in result.jobs}
    assert starts["1"] == pytest.approx(0.0), (
        f"policy={policy}: vc_b has no quota entry, should not be delayed, got {starts['1']}"
    )


def test_warns_for_vc_with_gpu_jobs_but_no_quota():
    """A VC with GPU jobs and no quota entry is uncapped, so the facade warns about it."""
    jobs = _jobs([(0.0, 4, 10.0, "vc_a"), (0.0, 0, 10.0, "vc_b"), (0.0, 2, 10.0, "vc_b")])
    with pytest.warns(UserWarning, match=r"\['vc_b'\] have no row in the VC quotas"):
        schedule(jobs, policy="distributed-fcfs", num_nodes=1, node_gpus=8, vc_quotas={"vc_a": 4})


def test_no_warning_for_vc_with_only_cpu_jobs():
    """A VC whose jobs all ask for 0 GPUs needs no quota (a quota caps GPUs), so there is no warning.

    Regression: the Helios Venus VC vcaC7 has only CPU jobs and no GPU data, so it has no quota row.
    """
    jobs = _jobs([(0.0, 4, 10.0, "vc_a"), (0.0, 0, 10.0, "vc_cpu"), (5.0, 0, 10.0, "vc_cpu")])
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*no row in the VC quotas.*")
        result = schedule(jobs, policy="distributed-fcfs", num_nodes=1, node_gpus=8, vc_quotas={"vc_a": 4})
    assert result.dropped == []


@pytest.mark.parametrize("policy", POLICIES)
def test_quota_larger_than_request_does_not_block(policy):
    """A quota larger than the job's request never blocks the job."""
    jobs = _jobs([(0.0, 2, 5.0, "vc_a"), (0.0, 2, 5.0, "vc_a")])
    result = schedule(
        jobs,
        policy=policy,
        num_nodes=1,
        node_gpus=8,
        vc_quotas={"vc_a": 8},  # quota much larger than either request
    )
    # both should be able to run concurrently
    starts = {r.job_id: r.start_s for r in result.jobs}
    assert starts["0"] == pytest.approx(0.0)
    assert starts["1"] == pytest.approx(0.0), (
        f"policy={policy}: quota larger than request should not delay, got {starts}"
    )


@pytest.mark.parametrize("policy", POLICIES)
def test_quota_releases_after_job_finishes(policy):
    """Three consecutive jobs in the same VC with quota=4: each must wait for the prior one."""
    jobs = _jobs(
        [
            (0.0, 4, 10.0, "vc_a"),
            (0.0, 4, 10.0, "vc_a"),
            (0.0, 4, 10.0, "vc_a"),
        ]
    )
    result = schedule(
        jobs,
        policy=policy,
        num_nodes=1,
        node_gpus=8,
        vc_quotas={"vc_a": 4},
    )
    starts = sorted(r.start_s for r in result.jobs)
    assert starts[0] == pytest.approx(0.0)
    assert starts[1] == pytest.approx(10.0), f"policy={policy}: {starts}"
    assert starts[2] == pytest.approx(20.0), f"policy={policy}: {starts}"


@pytest.mark.parametrize("policy", POLICIES)
def test_all_jobs_still_complete(policy):
    """All jobs complete regardless of quota-induced delays."""
    jobs = _jobs(
        [
            (0.0, 4, 5.0, "vc_a"),
            (0.0, 4, 5.0, "vc_a"),
            (0.0, 4, 5.0, "vc_b"),
            (0.0, 4, 5.0, "vc_b"),
        ]
    )
    result = schedule(
        jobs,
        policy=policy,
        num_nodes=1,
        node_gpus=8,
        vc_quotas={"vc_a": 4, "vc_b": 4},
    )
    assert len(result.jobs) == 4, f"policy={policy}: expected 4 completed jobs, got {len(result.jobs)}"
    assert result.dropped == [], f"policy={policy}: no jobs should be dropped"


def _by_id(result):
    return {r.job_id: r for r in result.jobs}


@pytest.mark.parametrize("policy", POLICIES)
def test_fairshare_delay_when_quota_is_sole_blocker(policy):
    """Job1 fits the free GPUs but its VC quota is full until job0 ends: the whole wait is fair-share delay.

    It is NOT carved out of the wait buckets: wait_gpus_s still holds the whole wait (head -> start).
    """
    jobs = _jobs([(0.0, 4, 10.0, "vc_a"), (0.0, 4, 5.0, "vc_a")])
    res = _by_id(schedule(jobs, policy=policy, num_nodes=1, node_gpus=8, vc_quotas={"vc_a": 4}))
    assert res["1"].wait_s == pytest.approx(10.0)
    assert res["1"].wait_gpus_s == pytest.approx(10.0)
    assert res["1"].wait_behind_jobs_s == pytest.approx(0.0)
    assert res["1"].fairshare_delay_s == pytest.approx(10.0)
    assert res["1"].fairshare_head_s == pytest.approx(10.0)  # it was at the head the whole time
    assert res["1"].fairshare_behind_s == pytest.approx(0.0)


@pytest.mark.parametrize("policy", POLICIES)
def test_no_fairshare_delay_when_waiting_only_for_gpus(policy):
    """Job1's VC has no quota entry, so waiting for GPUs must not be charged as fair-share delay."""
    jobs = _jobs([(0.0, 8, 10.0, "vc_a"), (0.0, 4, 5.0, "vc_b")])
    res = _by_id(schedule(jobs, policy=policy, num_nodes=1, node_gpus=8, vc_quotas={"vc_a": 8}))
    assert res["1"].wait_gpus_s == pytest.approx(10.0)
    assert res["1"].fairshare_delay_s == pytest.approx(0.0)


@pytest.mark.parametrize("policy", POLICIES)
def test_no_fairshare_delay_when_gpus_are_also_full(policy, strict_fairshare):
    """Strict mode: quota would block job2 until t=10, but the GPUs stay full until t=30: no delay."""
    jobs = _jobs([(0.0, 3, 10.0, "vc_a"), (0.0, 5, 30.0, "vc_b"), (0.0, 4, 5.0, "vc_a")])
    res = _by_id(schedule(jobs, policy=policy, num_nodes=1, node_gpus=8, vc_quotas={"vc_a": 5}))
    assert res["2"].start_s == pytest.approx(30.0)
    assert res["2"].fairshare_delay_s == pytest.approx(0.0)


@pytest.mark.parametrize("policy", POLICIES)
def test_fairshare_delay_counts_only_the_quota_only_part_of_a_mixed_wait(policy, strict_fairshare):
    """Strict mode, job2 waits 10s: [0,5] the GPUs are full (not fair-share), [5,10] GPUs free but vc_a at quota."""
    jobs = _jobs(
        [
            (0.0, 4, 10.0, "vc_a"),  # holds vc_a's whole quota until t=10
            (0.0, 4, 5.0, "vc_b"),  # fills the other 4 GPUs until t=5
            (0.0, 4, 5.0, "vc_a"),  # blocked by GPUs on [0,5], by quota alone on [5,10]
        ]
    )
    res = _by_id(schedule(jobs, policy=policy, num_nodes=1, node_gpus=8, vc_quotas={"vc_a": 4}))
    assert res["2"].start_s == pytest.approx(10.0)
    assert res["2"].wait_gpus_s == pytest.approx(10.0)  # the whole 10s wait; 5s of it is fair-share delay
    assert res["2"].fairshare_delay_s == pytest.approx(5.0)


@pytest.mark.parametrize("policy", POLICIES)
def test_fairshare_delay_is_zero_without_quotas(policy):
    """No vc_quotas -> every job reports zero fair-share delay, even with heavy GPU contention."""
    jobs = _jobs([(0.0, 8, 10.0, "vc_a"), (0.0, 8, 10.0, "vc_a"), (0.0, 8, 10.0, "vc_b")])
    result = schedule(jobs, policy=policy, num_nodes=1, node_gpus=8)
    assert all(r.fairshare_delay_s == pytest.approx(0.0) for r in result.jobs)


@pytest.mark.parametrize("policy", POLICIES)
def test_wait_buckets_plus_fairshare_add_up_to_queue_time(policy):
    """wait_behind_jobs_s + wait_gpus_s == queue_time_s, fair-share is a subset of its bucket, no part is negative."""
    jobs = _jobs(
        [
            (0.0, 4, 10.0, "vc_a"),
            (0.0, 4, 5.0, "vc_b"),
            (0.0, 4, 5.0, "vc_a"),
            (1.0, 2, 7.0, "vc_a"),
            (2.0, 6, 3.0, "vc_b"),
        ]
    )
    result = schedule(jobs, policy=policy, num_nodes=1, node_gpus=8, vc_quotas={"vc_a": 4, "vc_b": 6})
    for r in result.jobs:
        parts = (r.wait_behind_jobs_s, r.wait_gpus_s, r.fairshare_behind_s, r.fairshare_head_s)
        assert all(p >= -1e-9 for p in parts), (r.job_id, parts)
        assert r.fairshare_delay_s == pytest.approx(r.fairshare_behind_s + r.fairshare_head_s)
        assert r.wait_behind_jobs_s + r.wait_gpus_s == pytest.approx(r.queue_time_s), r.job_id
        assert r.fairshare_behind_s <= r.wait_behind_jobs_s + 1e-9, r.job_id
        assert r.fairshare_head_s <= r.wait_gpus_s + 1e-9, r.job_id
        if policy.endswith("fcfs"):  # FCFS counts only at the head
            assert r.fairshare_behind_s == pytest.approx(0.0), r.job_id


@pytest.mark.parametrize("policy", POLICIES)
def test_fairshare_delay_zero_when_quota_never_binds(policy):
    """A quota that is never reached leaves fair-share delay at zero even though the job waits for GPUs."""
    jobs = _jobs([(0.0, 8, 10.0, "vc_b"), (0.0, 4, 5.0, "vc_a")])
    res = _by_id(schedule(jobs, policy=policy, num_nodes=1, node_gpus=8, vc_quotas={"vc_a": 8}))
    assert res["1"].wait_gpus_s == pytest.approx(10.0)
    assert res["1"].fairshare_delay_s == pytest.approx(0.0)


@pytest.mark.parametrize("policy", ["consolidated-fcfs", "consolidated-backfill"])
def test_quota_with_heterogeneous_cluster(policy):
    """Quotas also apply on a heterogeneous cluster (nodes of 2 and 8 GPUs, total capacity 10)."""
    jobs = _jobs([(0.0, 4, 10.0, "vc_a"), (0.0, 4, 5.0, "vc_a")])
    res = _by_id(schedule(jobs, policy=policy, node_capacities=[2, 8], vc_quotas={"vc_a": 4}))
    assert res["0"].start_s == pytest.approx(0.0)
    assert res["1"].start_s == pytest.approx(10.0)
    assert res["1"].fairshare_delay_s == pytest.approx(10.0)  # GPUs were free; only the quota held it back


def test_backfill_job_that_skips_past_quota_blocked_head_has_no_fairshare_delay(strict_fairshare):
    """Strict mode: vc_b's small job backfills past the quota-blocked head (vc_a) and starts at once: no delay.

    The head (job1, 4 GPUs) is GPU-blocked on [0,5] (only 2 GPUs free while job2 runs) and held back by
    vc_a's quota alone on [5,10], so only 5s of its 10s wait is fair-share delay.
    """
    jobs = _jobs(
        [
            (0.0, 4, 10.0, "vc_a"),
            (0.0, 4, 5.0, "vc_a"),  # head after job0; blocked by vc_a's quota
            (0.0, 2, 5.0, "vc_b"),  # backfills at t=0
        ]
    )
    res = _by_id(schedule(jobs, policy="distributed-backfill", num_nodes=1, node_gpus=8, vc_quotas={"vc_a": 4}))
    assert res["2"].start_s == pytest.approx(0.0)
    assert res["2"].fairshare_delay_s == pytest.approx(0.0)
    assert res["1"].start_s == pytest.approx(10.0)
    assert res["1"].fairshare_delay_s == pytest.approx(5.0)


@pytest.mark.parametrize("policy", POLICIES)
def test_drop_reason_for_job_larger_than_its_vc_quota(policy):
    """oversized='drop': a job asking for more GPUs than its VC quota can never run, so it is dropped
    and the reason names the quota."""
    jobs = _jobs([(0.0, 2, 10.0, "vc_a"), (0.0, 6, 5.0, "vc_a"), (0.0, 2, 5.0, "vc_b")])
    result = schedule(jobs, policy=policy, num_nodes=1, node_gpus=8, oversized="drop", vc_quotas={"vc_a": 4})
    assert result.dropped == ["1"]
    reason = result.drop_reasons["1"]
    assert reason.startswith("vc quota")
    assert "6 GPUs" in reason and "vc_a" in reason and "4" in reason


@pytest.mark.parametrize("policy", POLICIES)
def test_cap_clamps_job_larger_than_its_vc_quota(policy):
    """oversized='cap' (default): a job above its VC quota runs with its GPUs clamped to the quota."""
    jobs = _jobs([(0.0, 6, 5.0, "vc_a")])
    result = schedule(jobs, policy=policy, num_nodes=1, node_gpus=8, vc_quotas={"vc_a": 4})
    assert result.dropped == []
    assert result.jobs[0].gpus == 4


@pytest.mark.parametrize("policy", POLICIES)
def test_strict_raises_for_job_larger_than_its_vc_quota(policy):
    """oversized='strict': a job above its VC quota is rejected up front."""
    jobs = _jobs([(0.0, 6, 5.0, "vc_a")])
    with pytest.raises(ValueError, match="quota"):
        schedule(jobs, policy=policy, num_nodes=1, node_gpus=8, oversized="strict", vc_quotas={"vc_a": 4})


@pytest.mark.parametrize("policy", ["distributed-backfill", "consolidated-backfill"])
def test_backfill_drop_reason_for_oversized_job(policy):
    """An oversized drop (no quota involved) is reported as oversized, not as a quota problem."""
    jobs = _jobs([(0.0, 64, 5.0, "vc_a"), (0.0, 2, 5.0, "vc_a")])
    result = schedule(jobs, policy=policy, num_nodes=1, node_gpus=8, oversized="drop", vc_quotas={"vc_a": 4})
    assert result.dropped == ["0"]
    assert result.drop_reasons["0"].startswith("oversized")


@pytest.mark.parametrize("policy", POLICIES)
def test_no_drop_reasons_when_nothing_is_dropped(policy):
    jobs = _jobs([(0.0, 4, 10.0, "vc_a"), (0.0, 4, 5.0, "vc_a")])
    result = schedule(jobs, policy=policy, num_nodes=1, node_gpus=8, vc_quotas={"vc_a": 4})
    assert result.dropped == []
    assert result.drop_reasons == {}


@pytest.mark.parametrize("policy", ["distributed-backfill", "consolidated-backfill"])
def test_backfill_fairshare_delay_counts_even_when_job_is_not_at_the_head(policy):
    """Job1 is the head (and quota-blocked) on [0,5]; then a higher-priority job2 takes the head.

    Backfill counts fair-share delay at any time, so job1's whole quota wait [0,20] counts, including the
    stretch after job2 became the head.
    """

    def row(i, s, g, d, vc, prio):
        return {"submit_s": s, "gpus": g, "duration_s": d, "nodes": 1, "job_id": str(i), "vc": vc, "priority": prio}

    jobs = [
        row(0, 0.0, 4, 20.0, "vc_a", 0),  # holds vc_a's whole quota until t=20
        row(1, 0.0, 4, 5.0, "vc_a", 0),  # head on [0,5]: GPUs free but quota full
        row(2, 5.0, 8, 5.0, "vc_b", 9),  # arrives at t=5 with higher priority: becomes the head, GPU-blocked
    ]
    res = _by_id(schedule(jobs, policy=policy, num_nodes=1, node_gpus=8, vc_quotas={"vc_a": 4}, enable_priorities=True))
    assert res["1"].fairshare_delay_s == pytest.approx(20.0)  # quota full on [0,20], head or not


@pytest.mark.parametrize("policy", ["distributed-backfill", "consolidated-backfill"])
def test_backfill_fairshare_delay_for_job_that_is_behind_in_its_own_vc_queue(policy):
    """Each VC has its own queue: job2 is behind job1 only if they share a VC.

    job0 (vc_a, 4 GPUs) and job3 (vc_b, 4 GPUs) fill the cluster. job1 (vc_b, 8 GPUs) heads vc_b's queue
    and needs everything. job2 (vc_a, 4 GPUs) heads vc_a's queue (job0 already started), so it is at the
    head of ITS queue and quota-blocked on [0,10]: that wait is fairshare_head_s, not fairshare_behind_s.
    """

    def row(i, s, g, d, vc, prio):
        return {"submit_s": s, "gpus": g, "duration_s": d, "nodes": 1, "job_id": str(i), "vc": vc, "priority": prio}

    jobs = [
        row(0, 0.0, 4, 10.0, "vc_a", 0),
        row(1, 0.0, 8, 5.0, "vc_b", 0),
        row(2, 0.0, 4, 5.0, "vc_a", 0),
        row(3, 0.0, 4, 30.0, "vc_b", 0),
    ]
    res = _by_id(schedule(jobs, policy=policy, num_nodes=1, node_gpus=8, vc_quotas={"vc_a": 4}, vc_queues=True))
    assert res["2"].wait_behind_jobs_s == pytest.approx(0.0)  # head of vc_a's queue from the start
    assert res["2"].fairshare_delay_s == pytest.approx(10.0)  # quota full on [0,10]
    assert res["2"].fairshare_behind_s == pytest.approx(0.0)
    assert res["2"].fairshare_head_s == pytest.approx(10.0)
    assert res["2"].wait_gpus_s >= res["2"].fairshare_head_s  # part of wait_gpus_s


@pytest.mark.parametrize("policy", ["distributed-backfill", "consolidated-backfill"])
def test_backfill_fairshare_delay_for_job_that_never_reaches_the_head_with_a_global_queue(policy):
    """Default (vc_queues=False), one global queue: job2 (vc_a) is quota-blocked behind head job1 (vc_b,
    GPU-blocked); it never reaches the head yet still counts.

    job0 (vc_a, 4 GPUs) and job3 (vc_b, 4 GPUs) fill the cluster. job1 (vc_b, 8 GPUs) is the head and needs
    everything. job2 (vc_a, 4 GPUs) is quota-blocked on [0,10]; once job0 ends vc_a has room, but job1 stays
    the head so job2 only backfills later.
    """

    def row(i, s, g, d, vc, prio):
        return {"submit_s": s, "gpus": g, "duration_s": d, "nodes": 1, "job_id": str(i), "vc": vc, "priority": prio}

    jobs = [
        row(0, 0.0, 4, 10.0, "vc_a", 0),
        row(1, 0.0, 8, 5.0, "vc_b", 0),
        row(2, 0.0, 4, 5.0, "vc_a", 0),
        row(3, 0.0, 4, 30.0, "vc_b", 0),
    ]
    res = _by_id(schedule(jobs, policy=policy, num_nodes=1, node_gpus=8, vc_quotas={"vc_a": 4}))
    assert res["2"].wait_gpus_s == pytest.approx(0.0)  # never at the head
    assert res["2"].fairshare_delay_s == pytest.approx(10.0)  # quota full on [0,10]
    assert res["2"].fairshare_behind_s == pytest.approx(10.0)  # all of it before the head ...
    assert res["2"].fairshare_head_s == pytest.approx(0.0)
    assert res["2"].wait_behind_jobs_s >= res["2"].fairshare_behind_s  # ... and it is part of wait_behind_jobs_s


@pytest.mark.parametrize("policy", ["distributed-backfill", "consolidated-backfill"])
def test_backfill_fairshare_delay_for_job_behind_another_job_of_its_vc(policy):
    """job2 (vc_a, 2 GPUs) sits behind job1 (vc_a, 4 GPUs, quota-blocked head) yet backfills past it."""
    jobs = _jobs([(0.0, 4, 10.0, "vc_a"), (0.0, 4, 5.0, "vc_a"), (0.0, 2, 5.0, "vc_a")])
    res = _by_id(schedule(jobs, policy=policy, num_nodes=1, node_gpus=8, vc_quotas={"vc_a": 6}, vc_queues=True))
    assert res["2"].start_s == pytest.approx(0.0)  # backfilled inside the VC queue
    assert res["1"].start_s == pytest.approx(10.0)


@pytest.mark.parametrize("policy", ["distributed-fcfs", "consolidated-fcfs"])
def test_fcfs_vcs_have_independent_queues(policy):
    """FCFS with quotas: a blocked head in one VC does not block another VC's queue (no global order)."""
    jobs = _jobs([(0.0, 8, 10.0, "vc_a"), (1.0, 8, 5.0, "vc_a"), (2.0, 2, 5.0, "vc_b")])
    quotas = {"vc_a": 8, "vc_b": 8}
    res = _by_id(schedule(jobs, policy=policy, num_nodes=2, node_gpus=8, vc_quotas=quotas, vc_queues=True))
    assert res["1"].start_s == pytest.approx(10.0)  # strict order inside vc_a
    assert res["2"].start_s == pytest.approx(2.0)  # vc_b is not held behind vc_a's blocked head


@pytest.mark.parametrize("policy", ["distributed-fcfs", "consolidated-fcfs"])
def test_fcfs_with_quotas_but_without_vc_queues_keeps_one_global_queue(policy):
    """Default (vc_queues=False): quotas only cap each VC, FCFS stays one global queue."""
    jobs = _jobs([(0.0, 8, 10.0, "vc_a"), (1.0, 8, 5.0, "vc_a"), (2.0, 2, 5.0, "vc_b")])
    quotas = {"vc_a": 8, "vc_b": 8}
    res = _by_id(schedule(jobs, policy=policy, num_nodes=2, node_gpus=8, vc_quotas=quotas))
    assert res["2"].start_s >= res["1"].start_s - 1e-9  # vc_b waits behind vc_a's job1 (head-of-line)
    explicit = _by_id(schedule(jobs, policy=policy, num_nodes=2, node_gpus=8, vc_quotas=quotas, vc_queues=False))
    assert {k: v.start_s for k, v in res.items()} == {k: v.start_s for k, v in explicit.items()}


def test_vc_queues_requires_vc_quotas():
    jobs = _jobs([(0.0, 4, 10.0, "vc_a")])
    with pytest.raises(ValueError, match="vc_queues=True requires vc_quotas"):
        schedule(jobs, num_nodes=1, node_gpus=8, vc_queues=True)


# ---------------------------------------------------------------------------------------------
# Simple (default) definition: fair-share delay = time AT THE HEAD while the job's VC has no quota
# left, whether or not the cluster is also out of GPUs. The strict variant is covered above.
# ---------------------------------------------------------------------------------------------


def test_fairshare_switch_defaults_to_simple_definition():
    assert engine.FAIRSHARE_SOLE_BLOCKER_ONLY is False


@pytest.mark.parametrize("policy", POLICIES)
def test_simple_fairshare_counts_quota_wait_even_when_gpus_are_also_full(policy):
    """job2 (vc_a, 4 GPUs, quota 5) is at the head from t=0; vc_a has no room until job0 ends at t=10.

    The cluster is full until t=30, but the simple definition counts the head's quota wait [0,10]; after
    t=10 the quota is fine and only the GPUs hold it, so those 20s are not fair-share delay.
    """
    jobs = _jobs([(0.0, 3, 10.0, "vc_a"), (0.0, 5, 30.0, "vc_b"), (0.0, 4, 5.0, "vc_a")])
    res = _by_id(schedule(jobs, policy=policy, num_nodes=1, node_gpus=8, vc_quotas={"vc_a": 5}))
    assert res["2"].start_s == pytest.approx(30.0)
    assert res["2"].wait_gpus_s == pytest.approx(30.0)  # the whole 30s wait; 10s of it is fair-share delay
    assert res["2"].fairshare_delay_s == pytest.approx(10.0)


@pytest.mark.parametrize("policy", POLICIES)
def test_simple_fairshare_counts_the_whole_quota_wait_of_a_mixed_wait(policy):
    """job2 waits [0,10] with vc_a at quota; the simple definition counts all of it (GPUs were full on [0,5])."""
    jobs = _jobs([(0.0, 4, 10.0, "vc_a"), (0.0, 4, 5.0, "vc_b"), (0.0, 4, 5.0, "vc_a")])
    res = _by_id(schedule(jobs, policy=policy, num_nodes=1, node_gpus=8, vc_quotas={"vc_a": 4}))
    assert res["2"].start_s == pytest.approx(10.0)
    assert res["2"].fairshare_delay_s == pytest.approx(10.0)


@pytest.mark.parametrize("policy", ["distributed-backfill", "consolidated-backfill"])
def test_simple_fairshare_backfill_head_blocked_by_quota(policy):
    """job1 is the head after job0 and vc_a is at quota on [0,10]; job2 (vc_b) backfills at t=0."""
    jobs = _jobs([(0.0, 4, 10.0, "vc_a"), (0.0, 4, 5.0, "vc_a"), (0.0, 2, 5.0, "vc_b")])
    res = _by_id(schedule(jobs, policy=policy, num_nodes=1, node_gpus=8, vc_quotas={"vc_a": 4}))
    assert res["2"].start_s == pytest.approx(0.0)
    assert res["2"].fairshare_delay_s == pytest.approx(0.0)  # never at the head
    assert res["1"].start_s == pytest.approx(10.0)
    assert res["1"].fairshare_delay_s == pytest.approx(10.0)


def test_queue_metrics_only_count_the_jobs_own_vc():
    """contention_metrics(vcs=...): each VC has its own queue, so queue_* only see the job's own VC."""
    from kavier.sdk.cluster.core.metrics import contention_metrics

    # (submit, start, end, gpus, head, nodes, req_nodes)
    jobs = [
        (0.0, 10.0, 20.0, 4, 0.0, ((0, 4),), 1),  # vc_a: pending on [0, 10]
        (1.0, 1.0, 11.0, 2, 1.0, ((0, 2),), 1),  # vc_b: starts at once
    ]
    shared = contention_metrics(jobs, 8, 60.0, 8)
    per_vc = contention_metrics(jobs, 8, 60.0, 8, vcs=["vc_a", "vc_b"])
    # queue_len, queue_gpus, queue_gputime are fields 0, 1, 6
    assert (shared[1][0], shared[1][1], shared[1][6]) == (1, 4, 40.0)  # sees vc_a's pending job
    assert (per_vc[1][0], per_vc[1][1], per_vc[1][6]) == (0, 0, 0.0)  # its own queue is empty
    assert per_vc[0][0] == 1  # vc_a's job is still pending in its own queue
    # growth rates (fields 2, 7, 8): vc_b's window only holds its own submission and start
    assert per_vc[1][8] == pytest.approx(0.0)
    assert shared[1][8] > 0.0
    # resource-contention metrics (fields 3, 4, 5) still look at the shared cluster
    assert per_vc[1][3:6] == shared[1][3:6]


def test_facade_queue_len_is_per_vc_with_vc_queues():
    """End to end: with vc_queues, a job in another VC's queue is not counted in queue_len."""
    jobs = _jobs(
        [
            (0.0, 4, 10.0, "vc_a"),
            (1.0, 4, 10.0, "vc_a"),  # pending [1, 10]: quota full
            (2.0, 4, 10.0, "vc_b"),  # starts at once; vc_a's pending job1 is not in its queue
        ]
    )
    quotas = {"vc_a": 4, "vc_b": 4}
    res = _by_id(schedule(jobs, policy="distributed-fcfs", num_nodes=2, node_gpus=8, vc_quotas=quotas, vc_queues=True))
    assert res["1"].queue_len == 1  # itself
    assert res["2"].queue_len == 0
    # default: one global queue, so job2 is stuck behind vc_a's pending job1 and counts it as well
    shared = _by_id(schedule(jobs, policy="distributed-fcfs", num_nodes=2, node_gpus=8, vc_quotas=quotas))
    assert shared["2"].queue_len == 2
