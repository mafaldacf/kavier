"""Admission policies: categories, p90 weights, the re-sizing rule (job-resize),
the halting rule (job-halt), kernel integration across the four scheduling policies, and the CLI / YAML config.

Oracles are hand-derived (see each test), not copied from a run.
"""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest

from kavier.sdk.cluster import schedule
from kavier.sdk.cluster.core.admission import (
    DEFAULT_CATEGORIES,
    AdmissionPolicyJobHalt,
    AdmissionPolicyJobResize,
    Categories,
    HaltAdmission,
    JainFairnessAdmission,
    JobResizeAdmission,
    Resize,
    p90,
    weighted_jain,
)

POLICIES = ["distributed-fcfs", "distributed-backfill", "consolidated-fcfs", "consolidated-backfill"]
SML = Categories.from_mapping({"S": 8, "M": 16, "L": None})  # 3 categories keep the hand maths short


def _anything(_g: int) -> bool:
    return True


# ---------------------------------------------------------------- categories


@pytest.mark.parametrize(
    ("gpus", "expected"),
    [
        (1, "XS"),
        (2, "XS"),
        (3, "S"),
        (8, "S"),
        (9, "M"),
        (16, "M"),
        (17, "L"),
        (32, "L"),
        (33, "XL"),
        (1000, "XL"),
    ],
)
def test_default_category_boundaries(gpus: int, expected: str) -> None:
    assert Categories.from_mapping(DEFAULT_CATEGORIES).name(gpus) == expected


def test_custom_categories_and_index() -> None:
    cats = Categories.from_mapping({"S": 8, "M": 16, "L": None})
    assert len(cats) == 3
    assert [cats.index(g) for g in (1, 8, 9, 16, 17, 99)] == [0, 0, 1, 1, 2, 2]


@pytest.mark.parametrize(
    ("spec", "message"),
    [
        ({}, "non-empty mapping"),
        ({"S": 8, "L": 16}, "no upper bound"),  # last must be unbounded
        ({"S": 8, "M": 8, "L": None}, "greater than the previous"),  # not strictly ascending
        ({"S": 8, "M": 4, "L": None}, "greater than the previous"),
        ({"S": 0, "L": None}, "greater than the previous"),
        ({"S": 2.5, "L": None}, "greater than the previous"),
    ],
)
def test_invalid_categories_rejected(spec: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        Categories.from_mapping(spec)


# ---------------------------------------------------------------- maths


def test_p90_nearest_rank() -> None:
    assert p90([]) == 0.0
    assert p90([5.0]) == 5.0
    assert p90([float(i) for i in range(1, 11)]) == 9.0  # ceil(0.9 * 10) = 9th value
    assert p90([30.0, 10.0, 20.0]) == 30.0  # ceil(0.9 * 3) = 3rd value


def test_weighted_jain() -> None:
    assert weighted_jain([4, 4, 4], [1, 1, 1]) == pytest.approx(1.0)
    assert weighted_jain([1, 2, 8], [1, 2, 8]) == pytest.approx(1.0)  # proportional to the weights
    assert weighted_jain([4, 0, 0], [1, 1, 1]) == pytest.approx(1 / 3)  # one category hogs everything
    assert weighted_jain([0, 0, 0], [1, 1, 1]) == 1.0


def test_weighted_jain_ignores_zero_weight_categories() -> None:
    # The 100-GPU category has weight 0, so it must not enter the formula (no division by zero, no effect).
    assert weighted_jain([4, 100], [1, 0]) == pytest.approx(1.0)
    # [x] = [3/0.5, 1/0.5] = [6, 2] -> (8^2)/(2*40) = 0.8 whatever the weight-0 category holds
    assert weighted_jain([3, 1, 999], [0.5, 0.5, 0.0]) == pytest.approx(0.8)


# ---------------------------------------------------------------- weights


def test_dormant_until_threshold_crossed() -> None:
    policy = AdmissionPolicyJobResize(threshold_s=100.0, categories=SML)
    pending = [(16, 0.0)]  # one M job submitted at t=0
    assert policy.admit(100.0, 0, 2, 50.0, pending, [], _anything) == (2, 50.0)  # p90 100 is not > 100
    assert not policy.policy_action_enabled
    policy.admit(106.0, 1, 2, 50.0, pending, [], _anything)  # next refresh (period 5 s): 106 > 100
    assert policy.policy_action_enabled
    assert policy.dominant_category == "M"


def test_weights_are_share_of_p90_queue_time() -> None:
    policy = AdmissionPolicyJobResize(threshold_s=10.0, period_s=1.0, categories=SML)
    # S job waited 100 s, M job 300 s, L job 600 s -> shares 0.1 / 0.3 / 0.6
    policy.refresh(1000.0, [(4, 900.0), (12, 700.0), (24, 400.0)])
    assert policy.policy_action_enabled
    assert policy.dominant_category == "L"
    assert policy.weights == pytest.approx([0.1, 0.3, 0.6])


def test_category_without_waiting_jobs_gets_weight_zero() -> None:
    policy = AdmissionPolicyJobResize(threshold_s=10.0)  # default 5 categories: XS, S, M, L, XL
    policy.refresh(100.0, [(4, 0.0)])  # only an S job waits
    assert policy.weights == pytest.approx([0, 1, 0, 0, 0])


def test_weights_refresh_only_every_period() -> None:
    policy = AdmissionPolicyJobResize(threshold_s=10.0, period_s=5.0, categories=SML)
    policy.refresh(100.0, [(4, 0.0)])
    assert policy.weights == pytest.approx([1.0, 0.0, 0.0])
    policy.refresh(103.0, [(24, 0.0)])  # < 5 s since the last refresh -> ignored
    assert policy.weights == pytest.approx([1.0, 0.0, 0.0])
    policy.refresh(105.0, [(24, 0.0)])
    assert policy.weights == pytest.approx([0.0, 0.0, 1.0])


# ---------------------------------------------------------------- re-sizing


def _on(
    weights: list[float], categories: Categories = SML, min_gpus: dict[int, int] | None = None
) -> AdmissionPolicyJobResize:
    policy = AdmissionPolicyJobResize(categories=categories, min_gpus=min_gpus)
    policy.policy_action_enabled = True
    policy.weights = weights
    policy._last_refresh_s = 0.0  # keep the hand-set weights through admit()'s refresh
    return policy


def test_grows_job_toward_the_starved_category_but_at_most_double() -> None:
    # Weights [.1,.1,.8]; the cluster holds 8 S-GPUs (pending) and 9 M-GPUs (running) -> x = alloc/weight
    # = [80, 90, 0]. A 12-GPU job may become 1..24. Hand-computed Jain: L at 24 -> x=[80,90,30],
    # 200^2/(3*15400) = 0.866; L at 17 -> 0.815; any M size (9..16) pushes M to x>=180 (<= 0.67);
    # S sizes 1..8 give at most 0.667 (g=1). The best is L at the doubling cap, 24.
    policy = _on([0.1, 0.1, 0.8])
    assert policy.admit(1.0, 7, 12, 100.0, pending=[(8, 0.0)], running=[9], feasible=_anything) == (24, 50.0)
    assert policy.resizes[7] == Resize(12, 100.0, 24, 50.0)  # +100% GPUs -> -50% duration


def test_target_gpu_and_capped_reason() -> None:
    # Same cluster as test_never_more_than_double...: weights [.01,.01,.98], running 8 S + 9 M GPUs, a 10-GPU
    # job. The best L size keeps rising, so the unlimited target sits far above the 2x limit (20).
    policy = _on([0.01, 0.01, 0.98])
    assert policy.admit(1.0, 0, 10, 100.0, [], [8, 9], _anything)[0] == 20
    assert policy.target_gpus[0] > 20 and policy.capped_reasons[0] == "growth_limit"
    # A job whose best count lies under its min_gpus floor is held back by the floor.
    shrink = _on([1 / 3, 1 / 3, 1 / 3], min_gpus={0: 10})
    shrink.admit(1.0, 0, 20, 100.0, [], [12, 20], _anything)
    assert shrink.target_gpus[0] == 8 and shrink.capped_reasons[0] == "min_gpus"
    # Nothing limits a job that reaches its target.
    free = _on([1 / 3, 1 / 3, 1 / 3])
    assert free.admit(1.0, 0, 20, 100.0, [], [12, 20], _anything)[0] == 8
    assert (free.target_gpus[0], free.capped_reasons[0]) == (8, "none")
    # The unlimited target stops at the cluster capacity (here 100 GPUs), not at the 4x growth limit.
    cluster = _on([0.01, 0.01, 0.98])
    cluster.cluster_capacity_gpus = 100
    cluster.admit(1.0, 0, 10, 100.0, [], [8, 9], _anything)
    assert cluster.target_gpus[0] == 100 and cluster.capped_reasons[0] == "growth_limit"
    # Only categories with weight > 0 are recorded.
    assert set(free.jain_weights[0]) == {"S", "M", "L"}
    zero = _on([0.5, 0.5, 0.0])
    zero.admit(1.0, 0, 4, 10.0, [], [10], _anything)
    assert set(zero.jain_weights[0]) == {"S", "M"}


def test_never_grows_beyond_the_cluster_capacity() -> None:
    # Weights [.01,.01,.98]; running 8 S + 9 M GPUs -> x=[800, 900, 0]. For a 10-GPU job a larger L size always
    # gives a higher x3, so the best is the largest allowed count: capped by the cluster capacity (18 GPUs).
    policy = _on([0.01, 0.01, 0.98])
    policy.cluster_capacity_gpus = 18
    assert policy.admit(1.0, 0, 10, 100.0, [], [8, 9], _anything)[0] == 18
    # A job already above the capacity is never grown (nor shrunk by the cap).
    assert policy.admit(1.0, 1, 30, 100.0, [], [8, 9], _anything)[0] <= 30


def test_shrinks_job_and_stretches_duration() -> None:
    # Equal weights; running 12 M + 20 L GPUs -> x=[0, 36, 60]: S is the missing category. A 20-GPU job
    # shrunk to 8 GPUs -> x=[24,36,60], 120^2/(3*5472) = 0.877, better than 7 GPUs (0.855) and than any M/L
    # size (<= 0.67). Duration scales inversely: 100 s * 20/8 = 250 s.
    policy = _on([1 / 3, 1 / 3, 1 / 3])
    assert policy.admit(1.0, 0, 20, 100.0, [], [12, 20], _anything) == (8, 250.0)
    assert policy.resizes[0] == Resize(20, 100.0, 8, 250.0)


def test_zero_weight_category_is_ignored_when_choosing() -> None:
    # Weights [.5,.5,0]; running 10 M GPUs -> x=[0,20] (L ignored). A 4-GPU job (candidates 1..8, all S/M):
    # 8 GPUs -> x=[16,20], 36^2/(2*656) = 0.988; 7 GPUs -> 0.970. So 8.
    policy = _on([0.5, 0.5, 0.0])
    assert policy.admit(1.0, 0, 4, 10.0, [], [10], _anything)[0] == 8


def test_min_gpus_is_a_floor_for_that_job_only() -> None:
    # Same cluster as the shrink test (equal weights, running 12 M + 20 L GPUs); job 0 is a 20-GPU job.
    # Without a min_gpus it shrinks to 8 (0.877). With min_gpus=10 the S sizes are out of reach: the best
    # of 10..40 is 10 GPUs -> alloc [0,22,20], 42^2/(3*884) = 0.665 (any other size is lower, e.g. 11 ->
    # 0.664, 16 -> 0.649, 17 -> 0.529, 20 itself -> 0.517). Duration: 100 s * 20/10 = 200 s.
    policy = _on([1 / 3, 1 / 3, 1 / 3], min_gpus={0: 10})
    assert policy.admit(1.0, 0, 20, 100.0, [], [12, 20], _anything) == (10, 200.0)
    # Job 1 has no min_gpus entry -> no OOM check -> it may still shrink to 8.
    assert policy.admit(1.0, 1, 20, 100.0, [], [12, 20], _anything) == (8, 250.0)


def test_min_gpus_above_the_requested_gpus_never_forces_growth() -> None:
    # A min_gpus above the request (30 > 20) cannot shrink the job; the floor is capped at the request, so
    # candidates are 20..40, all worse than staying at 20 (alloc [0,12,40] vs [0,12,20+g] with g > 20).
    policy = _on([1 / 3, 1 / 3, 1 / 3], min_gpus={0: 30})
    assert policy.admit(1.0, 0, 20, 100.0, [], [12, 20], _anything) == (20, 100.0)
    assert policy.resizes == {}


def test_unchanged_job_is_not_recorded() -> None:
    policy = _on([1.0, 0.0, 0.0])  # a single weighted category: every candidate scores 1.0 -> tie -> keep
    assert policy.admit(1.0, 0, 4, 10.0, [], [], _anything) == (4, 10.0)
    assert policy.resizes == {}


def test_invalid_parameters() -> None:
    with pytest.raises(ValueError, match="threshold_s"):
        AdmissionPolicyJobResize(threshold_s=0)
    with pytest.raises(ValueError, match="period_s"):
        AdmissionPolicyJobResize(period_s=0)
    with pytest.raises(ValueError, match="threshold_s"):
        AdmissionPolicyJobHalt(threshold_s=0)
    with pytest.raises(ValueError, match="period_s"):
        AdmissionPolicyJobHalt(period_s=0)


# ---------------------------------------------------------------- job-halt unit tests


def test_halt_admission_dormant_and_tracking() -> None:
    policy = AdmissionPolicyJobHalt(threshold_s=10.0, period_s=1.0, categories=SML)
    # S job waited 100 s, M job 300 s, L job 600 s -> L is dominant starved (share 0.6 >= 0.5)
    policy.refresh(1000.0, [(4, 900.0), (12, 700.0), (24, 400.0)])
    assert policy.policy_action_enabled
    assert policy.dominant_category == "L"
    # Job from L (dominant starved category) is NOT halted
    assert not policy.should_halt(1, 24)
    # Job from S (different category) IS halted
    assert policy.should_halt(2, 4)
    # Job from M (different category) IS halted
    assert policy.should_halt(3, 12)

    # Halt and release buffer
    policy.halt((2, 1000.0, 4, 50.0), 1000.0)
    assert 2 in policy.halted_indices
    assert policy.halted_at_s[2] == 1000.0
    assert policy.halted_by[2] == "L"
    assert len(policy.halted_queue) == 1
    released = policy.release_halted(1000.0)
    assert len(released) == 1
    assert len(policy.halted_queue) == 0


# ---------------------------------------------------------------- kernels


def _starvation_jobs() -> list[dict]:
    """Cluster 2 nodes x 8 = 16 GPUs. A 16-GPU 'hog' (M) runs until t=1000. A 2-GPU (XS) and a 6-GPU (S)
    job queue behind it from t=1. A 4-GPU (S) job arrives at t=100 with a 10 s threshold.

    At t=100 the pending p90 waits are XS 99 s and S 99 s, so the weights are 0.5 / 0.5 (every other
    category, the running hog's M included, has weight 0). Pending XS=2, S=6 -> x=[4, 12]. For the 4-GPU
    job (candidates 1..8): 2 GPUs (XS) -> x=[8,12], 400/(2*208) = 0.962; 1 GPU (XS) -> x=[6,12], 0.9;
    3..8 GPUs (S) are worse (4 GPUs -> x=[4,20], 0.692). So it becomes 2 GPUs, and its 100 s duration
    doubles to 200 s.
    """
    return [
        {"submit_s": 0.0, "gpus": 16, "duration_s": 1000.0, "nodes": 2, "job_id": "hog"},
        {"submit_s": 1.0, "gpus": 2, "duration_s": 10.0, "nodes": 1, "job_id": "xs"},
        {"submit_s": 1.0, "gpus": 6, "duration_s": 10.0, "nodes": 1, "job_id": "m"},
        {"submit_s": 100.0, "gpus": 4, "duration_s": 100.0, "nodes": 1, "job_id": "late"},
    ]


def _key(result) -> list[tuple]:
    return [(r.job_id, r.start_s, r.gpus, r.runtime_s) for r in result.jobs]


@pytest.mark.parametrize("policy", POLICIES)
def test_default_is_no_admission(policy: str) -> None:
    kw = {"policy": policy, "num_nodes": 2, "node_gpus": 8}
    base = schedule(_starvation_jobs(), **kw)
    none = schedule(_starvation_jobs(), admission="none", **kw)
    assert _key(base) == _key(none)
    assert not any(r.resized for r in base.jobs)
    assert not any(r.halted for r in base.jobs)
    assert all(r.category == "" for r in base.jobs)  # no categories without a policy
    assert all(r.orig_gpus == r.gpus and r.orig_duration_s == r.runtime_s for r in base.jobs)


@pytest.mark.parametrize("policy", POLICIES)
def test_policy_dormant_below_threshold_changes_nothing(policy: str) -> None:
    kw = {"policy": policy, "num_nodes": 2, "node_gpus": 8}
    base = schedule(_starvation_jobs(), **kw)
    on = schedule(_starvation_jobs(), admission="job-resize", admission_threshold_s=1e9, **kw)
    assert _key(base) == _key(on)
    assert not any(r.resized for r in on.jobs)


@pytest.mark.parametrize("policy", POLICIES)
def test_policy_resizes_the_late_job_and_records_the_change(policy: str) -> None:
    result = schedule(
        _starvation_jobs(), policy=policy, num_nodes=2, node_gpus=8, admission="job-resize",
        admission_threshold_s=10.0,
    )
    rec = {r.job_id: r for r in result.jobs}
    assert [j for j, r in rec.items() if r.resized] == ["late"]
    late = rec["late"]
    assert (late.orig_gpus, late.gpus) == (4, 2)
    assert (late.orig_duration_s, late.runtime_s) == (100.0, 200.0)  # linear: half the GPUs, double the time
    assert late.end_s - late.start_s == pytest.approx(200.0)
    assert (late.orig_category, late.category) == ("S", "XS")
    assert rec["hog"].category == "M" and rec["hog"].orig_gpus == 16
    assert result.admission == "job-resize"


@pytest.mark.parametrize("policy", POLICIES)
def test_policy_halt_halts_jobs_from_different_categories(policy: str) -> None:
    # Trace where S is dominant starved:
    # hog (16 GPUs, category M) runs 0..1000.
    # s1 (6 GPUs, category S) submitted at t=1, waits behind hog.
    # s2 (6 GPUs, category S) submitted at t=1, waits behind hog.
    # At t=100, S has waited 99s (> threshold 10s) and holds 100% of queue wait.
    # Dominant starved category is S.
    # At t=100:
    # - 'late_s' (4 GPUs, category S): same category -> NOT halted -> enters queue.
    # - 'late_xs' (2 GPUs, category XS): different category -> HALTED -> does not enter queue.
    # At t=1000: hog finishes, s1 and s2 run 1000..1010, then late_s runs.
    # When queue is no longer starved (t=1000), late_xs is unhalted and enters queue.
    jobs = [
        {"submit_s": 0.0, "gpus": 16, "duration_s": 1000.0, "nodes": 2, "job_id": "hog"},
        {"submit_s": 1.0, "gpus": 6, "duration_s": 10.0, "nodes": 1, "job_id": "s1"},
        {"submit_s": 1.0, "gpus": 6, "duration_s": 10.0, "nodes": 1, "job_id": "s2"},
        {"submit_s": 100.0, "gpus": 4, "duration_s": 50.0, "nodes": 1, "job_id": "late_s"},
        {"submit_s": 100.0, "gpus": 2, "duration_s": 50.0, "nodes": 1, "job_id": "late_xs"},
    ]
    result = schedule(
        jobs, policy=policy, num_nodes=2, node_gpus=8, admission="job-halt",
        admission_threshold_s=10.0,
    )
    rec = {r.job_id: r for r in result.jobs}
    assert result.admission == "job-halt"
    assert rec["late_xs"].halted
    assert not rec["late_s"].halted
    assert not rec["s1"].halted
    assert not rec["s2"].halted
    assert not rec["hog"].halted
    assert result.cluster.n_halted == 1
    assert result.cluster.n_resized == 0


@pytest.mark.parametrize("policy", POLICIES)
def test_custom_categories_change_the_decision(policy: str) -> None:
    # With {A: 2, B: 8, C: null} the 4-GPU job is in B. Pending XS(2) -> A, M(6) -> B; hog (16) -> C has
    # weight 0. x=[4,12]; 2 GPUs (A) -> [8,12] 0.962 beats 1 GPU (A, 0.9) and any B size (<= 0.71).
    result = schedule(
        _starvation_jobs(), policy=policy, num_nodes=2, node_gpus=8, admission="job-resize",
        admission_threshold_s=10.0, admission_categories={"A": 2, "B": 8, "C": None},
    )
    late = next(r for r in result.jobs if r.job_id == "late")
    assert (late.orig_category, late.category, late.gpus) == ("B", "A", 2)


@pytest.mark.parametrize("policy", POLICIES)
def test_gpu_time_is_conserved_and_bounds_hold_on_a_busier_trace(policy: str) -> None:
    jobs = [{"submit_s": 0.0, "gpus": 16, "duration_s": 1000.0, "nodes": 2, "job_id": "hog"}]
    sizes = [1, 2, 3, 5, 6, 9, 12, 4, 7, 2, 10, 3]
    jobs += [
        {"submit_s": 1.0 + 10 * i, "gpus": g, "duration_s": 60.0 + i, "nodes": 1, "job_id": f"j{i}"}
        for i, g in enumerate(sizes)
    ]
    result = schedule(
        jobs, policy=policy, num_nodes=2, node_gpus=8, admission="job-resize", admission_threshold_s=10.0
    )
    assert not result.dropped
    assert any(r.resized for r in result.jobs)
    for r in result.jobs:
        assert 1 <= r.gpus <= min(2 * r.orig_gpus, 16)
        # GPU-time conserved up to rounding the new duration to whole seconds (<= 0.5 s per GPU)
        assert r.gpus * r.runtime_s == pytest.approx(r.orig_gpus * r.orig_duration_s, abs=0.5 * r.gpus)
        assert r.resized == (r.gpus != r.orig_gpus)


@pytest.mark.parametrize("policy", POLICIES)
def test_vc_quota_bounds_resized_jobs(policy: str) -> None:
    jobs = _starvation_jobs()
    for job in jobs:
        job["vc"] = "a"
    result = schedule(
        jobs, policy=policy, num_nodes=2, node_gpus=8, vc_quotas={"a": 16},
        admission="job-resize", admission_threshold_s=10.0,
    )
    assert all(r.gpus <= 16 for r in result.jobs)
    assert not result.dropped


def test_invalid_admission_rejected() -> None:
    with pytest.raises(ValueError, match="admission must be one of"):
        schedule([(0, 1, 1)], num_nodes=1, node_gpus=1, admission="nope")


def _min_gpus_jobs(min_gpus) -> list[dict]:
    jobs = _starvation_jobs()
    jobs[-1]["min_gpus"] = min_gpus  # only the 'late' job carries a floor
    return jobs


@pytest.mark.parametrize("policy", POLICIES)
def test_min_gpus_column_is_a_floor_in_every_policy(policy: str) -> None:
    # In the starvation scenario 'late' (4 GPUs) shrinks to 2 without a floor. With min_gpus=3 the
    # candidates are 3..8, all in S (pending S=6 -> x=[4,12]): 3 GPUs -> x=[4,18], 22^2/(2*340) = 0.712,
    # 4 -> 0.692, ... so it shrinks only to 3, and its duration becomes 100 s * 4/3.
    result = schedule(
        _min_gpus_jobs(3), policy=policy, num_nodes=2, node_gpus=8, admission="job-resize",
        admission_threshold_s=10.0,
    )
    late = next(r for r in result.jobs if r.job_id == "late")
    assert (late.orig_gpus, late.gpus, late.resized) == (4, 3, True)
    assert late.runtime_s == pytest.approx(400 / 3, abs=0.5)  # rounded to whole seconds


@pytest.mark.parametrize("min_gpus", [None, float("nan"), ""])
def test_blank_min_gpus_means_no_oom_check(min_gpus) -> None:
    result = schedule(
        _min_gpus_jobs(min_gpus), policy="consolidated-backfill", num_nodes=2, node_gpus=8,
        admission="job-resize", admission_threshold_s=10.0,
    )
    assert next(r for r in result.jobs if r.job_id == "late").gpus == 2  # free to shrink to 2


def test_invalid_min_gpus_rejected() -> None:
    with pytest.raises(ValueError, match="min_gpus must be >= 1"):
        schedule(_min_gpus_jobs(0), num_nodes=2, node_gpus=8, admission="job-resize")


def test_invalid_categories_rejected_by_schedule() -> None:
    with pytest.raises(ValueError, match="no upper bound"):
        schedule(
            [(0, 1, 1)], num_nodes=1, node_gpus=1, admission="job-resize", admission_categories={"S": 4}
        )


# ---------------------------------------------------------------- CLI + YAML config

_JOBS_CSV = (
    "job_id,submit_s,gpus,duration_s,nodes\n"
    "hog,0,16,1000,2\n"
    "xs,1,2,10,1\n"
    "m,1,6,10,1\n"
    "late,100,4,100,1\n"
)
_COMMON = ["--policy", "consolidated-backfill", "--num-nodes", "2", "--node-gpus", "8"]


def _run_cli(args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, "-m", "kavier.cli", "cluster", *args], capture_output=True, text=True)


def _rows(path: Path) -> dict[str, dict[str, str]]:
    with path.open(newline="") as handle:
        return {row["job_id"]: row for row in csv.DictReader(handle)}


def _jobs_file(tmp_path: Path) -> Path:
    jobs = tmp_path / "jobs.csv"
    jobs.write_text(_JOBS_CSV)
    return jobs


def test_cli_flag_writes_resize_columns(tmp_path: Path) -> None:
    jobs, out = _jobs_file(tmp_path), tmp_path / "on.csv"
    proc = _run_cli(
        ["--jobs", str(jobs), *_COMMON, "--admission-policy", "job-resize", "--admission-threshold-s", "10",
         "--out", str(out)]
    )
    assert proc.returncode == 0, proc.stderr
    summary = json.loads(proc.stdout[proc.stdout.index("{") :])
    assert (summary["admission"], summary["n_resized"]) == ("job-resize", 1)
    assert "n_resized_details" not in summary
    (detail,) = json.loads((tmp_path / "on-summary-job-resize-details.json").read_text())
    assert (detail["job_id"], detail["orig_category"], detail["new_category"]) == ("late", "S", "XS")
    assert (detail["orig_gpus"], detail["new_gpus"]) == (4, 2)
    assert detail["resize"] == "down"
    assert (detail["orig_nodes"], detail["new_nodes"]) == (1, 1)
    assert list(detail)[:2] == ["job_id", "resize"]  # right after the job id
    assert (detail["orig_duration_s"], detail["new_duration_s"]) == (100.0, 200.0)
    assert "submit_s" not in detail and "start_s" not in detail
    weights = detail["jain_weights"]  # category -> weight, only categories with weight > 0
    assert weights and all(w > 0 for w in weights.values())
    assert detail["target_gpu"] >= 1 and detail["capped_reason"] in (
        "min_gpus", "growth_limit", "none"
    )
    assert sum(weights.values()) == pytest.approx(1.0)
    assert 0.0 < detail["jain_index_before"] <= 1.0
    assert detail["jain_index"] >= detail["jain_index_before"]  # the policy only resizes to the best index
    # every float in the entry (including the nested weights) is rounded to 2 decimals
    for value in [*detail.values(), *detail["jain_weights"].values()]:
        if isinstance(value, float):
            assert value == round(value, 2)
    assert detail["queue_wait_behind_jobs_s"] + detail["queue_wait_gpus_s"] == pytest.approx(detail["wait_s"])
    assert detail["queue_len_at_submit"] >= 0
    rows = _rows(out)
    late = rows["late"]
    assert (late["resized"], late["orig_gpus"], late["new_gpus"]) == ("True", "4", "2")
    assert (float(late["orig_duration_s"]), float(late["new_duration_s"])) == (100.0, 200.0)
    assert (late["orig_category"], late["new_category"]) == ("S", "XS")
    assert late["gpus"] == "2" and float(late["runtime_s"]) == 200.0  # the config actually run
    assert rows["hog"]["resized"] == "False" and rows["hog"]["orig_gpus"] == rows["hog"]["new_gpus"] == "16"


def test_cli_default_has_no_policy_and_no_resize_columns(tmp_path: Path) -> None:
    jobs, out = _jobs_file(tmp_path), tmp_path / "off.csv"
    proc = _run_cli(["--jobs", str(jobs), *_COMMON, "--out", str(out)])
    assert proc.returncode == 0, proc.stderr
    assert "admission" not in json.loads(proc.stdout[proc.stdout.index("{") :])
    header = out.read_text().splitlines()[0].split(",")
    assert "resized" not in header and "orig_gpus" not in header


def test_cli_inline_categories_in_yaml_config(tmp_path: Path) -> None:
    jobs, out, config = _jobs_file(tmp_path), tmp_path / "cfg.csv", tmp_path / "run.yaml"
    config.write_text(
        "admission_policy: job-resize\n"
        "admission_threshold_s: 10\n"
        "admission_categories:\n  A: 2\n  B: 8\n  C: null\n"
    )
    proc = _run_cli(["--jobs", str(jobs), *_COMMON, "--config", str(config), "--out", str(out)])
    assert proc.returncode == 0, proc.stderr
    late = _rows(out)["late"]
    assert (late["orig_category"], late["new_category"], late["new_gpus"]) == ("B", "A", "2")


def test_cli_categories_from_separate_yaml_file(tmp_path: Path) -> None:
    jobs, out, cats = _jobs_file(tmp_path), tmp_path / "file.csv", tmp_path / "cats.yaml"
    cats.write_text("A: 2\nB: 8\nC: null\n")
    proc = _run_cli(
        ["--jobs", str(jobs), *_COMMON, "--admission-policy", "job-resize", "--admission-threshold-s", "10",
         "--admission-categories", str(cats), "--out", str(out)]
    )
    assert proc.returncode == 0, proc.stderr
    assert _rows(out)["late"]["new_category"] == "A"


def test_cli_min_gpus_column_is_a_floor(tmp_path: Path) -> None:
    jobs, out = tmp_path / "jobs.csv", tmp_path / "floor.csv"
    jobs.write_text(
        "job_id,submit_s,gpus,duration_s,nodes,min_gpus\n"
        "hog,0,16,1000,2,\n"  # blank min_gpus = unknown
        "xs,1,2,10,1,\n"
        "m,1,6,10,1,\n"
        "late,100,4,100,1,3\n"
    )
    proc = _run_cli(
        ["--jobs", str(jobs), *_COMMON, "--admission-policy", "job-resize", "--admission-threshold-s", "10",
         "--out", str(out)]
    )
    assert proc.returncode == 0, proc.stderr
    late = _rows(out)["late"]
    assert (late["orig_gpus"], late["new_gpus"]) == ("4", "3")  # floor 3 instead of shrinking to 2
    assert float(late["new_duration_s"]) == pytest.approx(400 / 3, abs=0.5)  # rounded to whole seconds


def test_cli_halt_policy(tmp_path: Path) -> None:
    jobs, out = tmp_path / "jobs.csv", tmp_path / "halt.csv"
    jobs.write_text(
        "job_id,submit_s,gpus,duration_s,nodes\n"
        "hog,0,16,1000,2\n"
        "s1,1,6,10,1\n"
        "s2,1,6,10,1\n"
        "late_s,100,4,50,1\n"
        "late_xs,100,2,50,1\n"
    )
    proc = _run_cli(
        ["--jobs", str(jobs), *_COMMON, "--admission-policy", "job-halt", "--admission-threshold-s", "10",
         "--out", str(out)]
    )
    assert proc.returncode == 0, proc.stderr
    summary = json.loads(proc.stdout[proc.stdout.index("{") :])
    assert summary["admission"] == "job-halt"
    assert summary["n_halted"] == 1
    rows = _rows(out)
    assert rows["late_xs"]["halted"] == "True"
    assert rows["late_s"]["halted"] == "False"


def test_cli_rejects_bad_categories_and_policy(tmp_path: Path) -> None:
    jobs, cats = _jobs_file(tmp_path), tmp_path / "bad.yaml"
    cats.write_text("A: 2\nB: 8\n")  # last category must be unbounded
    base = ["--jobs", str(jobs), *_COMMON, "--admission-policy", "job-resize"]
    bad = _run_cli([*base, "--admission-categories", str(cats)])
    assert bad.returncode == 2 and "no upper bound" in bad.stderr
    missing = _run_cli([*base, "--admission-categories", str(tmp_path / "nope.yaml")])
    assert missing.returncode == 2 and "not found" in missing.stderr
    assert _run_cli(["--jobs", str(jobs), *_COMMON, "--admission-policy", "bogus"]).returncode == 2


# ---------------------------------------------------------------- queue_gputime rounding residue


@pytest.mark.parametrize("policy", ["distributed-backfill", "consolidated-backfill"])
def test_queue_gputime_is_exactly_zero_for_an_empty_queue_on_a_large_trace(policy: str) -> None:
    # Pending GPU-time is a difference of two float running sums. On a trace with ~1e10 total GPU-seconds
    # that left a +-1e-5 residue (so "negative" queue_gputime) on jobs whose queue was empty.
    import random

    rng = random.Random(1)
    t, jobs = 1.7e9, []
    for _ in range(1500):
        t += rng.expovariate(1 / 1.2e6)
        jobs.append({
            "submit_s": t, "gpus": rng.choice([1, 2, 4, 8, 16, 16]),
            "duration_s": (rng.lognormvariate(6, 1.2) + rng.random()) * 3000, "nodes": 1,
        })
    result = schedule(jobs, policy=policy, num_nodes=4, node_gpus=8)
    assert any(r.queue_len == 0 for r in result.jobs)
    assert all(r.queue_gputime >= 0 for r in result.jobs)
    assert all(r.queue_gputime == 0 for r in result.jobs if r.queue_len == 0)


def test_resized_job_widens_its_node_count_until_it_places() -> None:
    from kavier.sdk.cluster.core.admission import resized_nodes

    empty = [8] * 8
    assert resized_nodes(4, 64, empty) == 8  # 64 GPUs over 4 nodes would need 16 per node
    assert resized_nodes(4, 16, empty) == 4  # a request that already places is kept
    assert resized_nodes(4, 2, empty) == 2  # never more nodes than GPUs
    assert resized_nodes(1, 12, empty) == 2  # 12 GPUs on one node would need 12 per node
    assert resized_nodes(1, 12, [4, 8, 8]) == 2  # heterogeneous: shares 6+6 fit the two 8-GPU nodes
    assert resized_nodes(1, 100, [8, 8]) == 2  # homogeneous: never more than every node
    assert resized_nodes(1, 100, [4, 8]) == 1  # heterogeneous and nothing places: the starting value is kept
