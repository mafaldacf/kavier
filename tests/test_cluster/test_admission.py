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

from kavier.cli.cluster import _load_admission_recommendations
from kavier.sdk.cluster import schedule
from kavier.sdk.cluster.core import admission as admission_module
from kavier.sdk.cluster.core.admission import (
    DEFAULT_CATEGORIES,
    AdmissionPolicyJobHalt,
    AdmissionPolicyJobResize,
    Categories,
    Recommendation,
    Resize,
    p90,
    weighted_jain,
)

POLICIES = ["distributed-fcfs", "distributed-backfill", "consolidated-fcfs", "consolidated-backfill"]
SML = Categories.from_mapping({"S": 8, "M": 16, "L": None})  # 3 categories keep the hand maths short


@pytest.fixture(autouse=True)
def _pin_policy_constants(monkeypatch: pytest.MonkeyPatch) -> None:
    """The hand-derived oracles below assume the original rules: <= 2x growth, 50% dominant share, plain index."""
    monkeypatch.setattr(admission_module, "DEFAULT_MAX_GROWTH_FACTOR", 2)
    monkeypatch.setattr(admission_module, "DEFAULT_GROW_TO_CEILING_WHEN_CAPPED", False)
    monkeypatch.setattr(admission_module, "DEFAULT_ONE_SIDED_DOMINANT_PENALTY", False)
    monkeypatch.setattr(admission_module, "DEFAULT_DOMINANT_SHARE", 0.5)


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
    policy = AdmissionPolicyJobResize(base_threshold_s=100.0, categories=SML, cluster_capacity_gpus=1 << 20)
    pending = [(16, 0.0)]  # one M job (9-16 GPUs -> threshold 16 * 100) submitted at t=0
    assert policy.admit(1600.0, 0, 2, 50.0, pending, [], _anything) == (2, 50.0)  # p90 1600 is not > 1600
    assert not policy.policy_action_enabled
    policy.admit(1601.0, 1, 2, 50.0, pending, [], _anything)  # refreshed at every admit: 1601 > 1600
    assert policy.policy_action_enabled
    assert policy.dominant_category == "M"


def test_threshold_grows_with_the_category_upper_gpu_bound() -> None:
    policy = AdmissionPolicyJobResize(base_threshold_s=10.0)  # default categories: XS 1-2, S 3-8, M 9-16, L 17-32, XL > 32
    # the unbounded last category counts as twice the previous bound (64)
    assert [policy.threshold_s(i) for i in range(5)] == [20.0, 80.0, 160.0, 320.0, 640.0]


def test_weights_are_share_of_p90_queue_time() -> None:
    policy = AdmissionPolicyJobResize(base_threshold_s=10.0, categories=SML)
    # S job waited 100 s, M job 300 s, L job 600 s -> shares 0.1 / 0.3 / 0.6
    policy.check_starvation(1000.0, [(4, 900.0), (12, 700.0), (24, 400.0)])
    assert policy.policy_action_enabled
    assert policy.dominant_category == "L"
    assert policy.weights == pytest.approx([0.1, 0.3, 0.6])


def test_category_without_waiting_jobs_gets_weight_zero() -> None:
    policy = AdmissionPolicyJobResize(base_threshold_s=10.0)  # default 5 categories: XS, S, M, L, XL
    policy.check_starvation(100.0, [(4, 0.0)])  # only an S job waits
    assert policy.weights == pytest.approx([0, 1, 0, 0, 0])


def test_weights_refresh_at_every_call() -> None:
    policy = AdmissionPolicyJobResize(base_threshold_s=10.0, categories=SML)
    policy.check_starvation(100.0, [(4, 0.0)])
    assert policy.weights == pytest.approx([1.0, 0.0, 0.0])
    policy.check_starvation(101.0, [(24, 0.0)])  # no minimum interval between refreshes
    assert policy.weights == pytest.approx([0.0, 0.0, 1.0])


# ---------------------------------------------------------------- re-sizing


def _on(
    weights: list[float], categories: Categories = SML, min_gpus: dict[int, int] | None = None
) -> AdmissionPolicyJobResize:
    policy = AdmissionPolicyJobResize(categories=categories, min_gpus=min_gpus, cluster_capacity_gpus=1 << 20)
    policy.policy_action_enabled = True
    policy.weights = weights
    policy.check_starvation = lambda now, pending: None  # type: ignore[method-assign]  # keep the hand-set weights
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
    assert policy.best_gpus[0] == 20  # the constrained choice, what the details JSON reports as target_gpu
    assert policy.best_nodes[0] >= 1  # nodes the policy gives the job at that size, reported as target_nodes
    # A job whose best count lies under its min_gpus floor is held back by the floor.
    shrink = _on([1 / 3, 1 / 3, 1 / 3], min_gpus={0: 10})
    shrink.admit(1.0, 0, 20, 100.0, [], [12, 20], _anything)
    assert shrink.target_gpus[0] == 8 and shrink.capped_reasons[0] == "min_gpus"
    # Nothing limits a job that reaches its target.
    free = _on([1 / 3, 1 / 3, 1 / 3])
    assert free.admit(1.0, 0, 20, 100.0, [], [12, 20], _anything)[0] == 8
    assert (free.target_gpus[0], free.capped_reasons[0]) == (8, "none")
    # The unlimited target is a power of 2 within the cluster capacity (100 GPUs -> 64), not the 2x growth limit.
    cluster = _on([0.01, 0.01, 0.98])
    cluster.cluster_capacity_gpus = 100
    cluster.admit(1.0, 0, 10, 100.0, [], [8, 9], _anything)
    assert cluster.target_gpus[0] == 64 and cluster.capped_reasons[0] == "growth_limit"
    # Only categories with weight > 0 are recorded.
    assert set(free.jain_weights[0]) == {"S", "M", "L"}
    zero = _on([0.5, 0.5, 0.0])
    zero.admit(1.0, 0, 4, 10.0, [], [10], _anything)
    assert set(zero.jain_weights[0]) == {"S", "M"}


def test_targets_by_fairness_lists_every_option_best_jain_index_first() -> None:
    policy = _on([0.01, 0.01, 0.98])
    policy.admit(1.0, 0, 10, 100.0, [], [8, 9], _anything)
    targets = policy.targets_by_fairness[0]
    assert targets[0].gpus == policy.best_gpus[0] == 20  # the policy's own choice comes first
    assert {t.gpus for t in targets} == set(range(1, 21))  # floor 1 .. 2x the request
    scores = [t.jain_index for t in targets]
    assert scores == sorted(scores, reverse=True)
    assert all(t.nodes >= 1 for t in targets)
    assert targets[0].nodes == policy.best_nodes[0]


def test_never_grows_beyond_the_cluster_capacity() -> None:
    # Weights [.01,.01,.98]; running 8 S + 9 M GPUs -> x=[800, 900, 0]. For a 10-GPU job a larger L size always
    # gives a higher x3, so the best is the largest allowed count: capped by the cluster capacity (18 GPUs).
    policy = _on([0.01, 0.01, 0.98])
    policy.cluster_capacity_gpus = 18
    assert policy.admit(1.0, 0, 10, 100.0, [], [8, 9], _anything)[0] == 18
    # A job above the capacity is rejected.
    with pytest.raises(ValueError, match="exceed cluster capacity"):
        policy.admit(1.0, 1, 30, 100.0, [], [8, 9], _anything)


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
    with pytest.raises(ValueError, match="base_threshold_s"):
        AdmissionPolicyJobResize(base_threshold_s=0)
    with pytest.raises(ValueError, match="base_threshold_s"):
        AdmissionPolicyJobHalt(base_threshold_s=0)


# ---------------------------------------------------------------- job-halt unit tests


def test_halt_admission_dormant_and_tracking() -> None:
    policy = AdmissionPolicyJobHalt(base_threshold_s=10.0, categories=SML)
    # S job waited 100 s, M job 300 s, L job 600 s -> L is dominant starved (share 0.6 >= 0.5)
    policy.check_starvation(1000.0, [(4, 900.0), (12, 700.0), (24, 400.0)])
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
    assert policy.release_halted(1000.0) == []  # held back while the policy action is enabled
    policy.policy_action_enabled = False
    released = policy.release_halted(1001.0)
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
    on = schedule(_starvation_jobs(), admission="job-resize", admission_base_threshold_s=1e9, **kw)
    assert _key(base) == _key(on)
    assert not any(r.resized for r in on.jobs)


@pytest.mark.parametrize("policy", POLICIES)
def test_policy_resizes_the_late_job_and_records_the_change(policy: str) -> None:
    result = schedule(
        _starvation_jobs(), policy=policy, num_nodes=2, node_gpus=8, admission="job-resize",
        admission_base_threshold_s=10.0,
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
        admission_base_threshold_s=10.0,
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
        admission_base_threshold_s=10.0, admission_categories={"A": 2, "B": 8, "C": None},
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
        jobs, policy=policy, num_nodes=2, node_gpus=8, admission="job-resize", admission_base_threshold_s=10.0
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
        admission="job-resize", admission_base_threshold_s=10.0,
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
        admission_base_threshold_s=10.0,
    )
    late = next(r for r in result.jobs if r.job_id == "late")
    assert (late.orig_gpus, late.gpus, late.resized) == (4, 3, True)
    assert late.runtime_s == pytest.approx(400 / 3, abs=0.5)  # rounded to whole seconds


@pytest.mark.parametrize("min_gpus", [None, float("nan"), ""])
def test_blank_min_gpus_means_no_oom_check(min_gpus) -> None:
    result = schedule(
        _min_gpus_jobs(min_gpus), policy="consolidated-backfill", num_nodes=2, node_gpus=8,
        admission="job-resize", admission_base_threshold_s=10.0,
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
    "m,90,6,10,1\n"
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
        ["--jobs", str(jobs), *_COMMON, "--admission-policy", "job-resize", "--admission-base-threshold-s", "10",
         "--out", str(out)]
    )
    assert proc.returncode == 0, proc.stderr
    summary = json.loads(proc.stdout[proc.stdout.index("{") :])
    assert (summary["admission"], summary["n_resized"]) == ("job-resize", 1)
    assert "n_resized_details" not in summary
    (detail,) = json.loads((tmp_path / "on-summary-job-resize-details.json").read_text())
    policy = detail["admission_policy"]
    assert detail["job_id"] == "late"
    assert (detail["resources"]["category"], policy["new_category"]) == ("S", "XS")
    assert (detail["resources"]["gpus"], policy["new_gpus"]) == (4, 2)
    assert policy["resize"] == "down"
    assert (detail["resources"]["nodes"], policy["new_nodes"]) == (1, 1)
    assert list(detail)[:2] == ["job_id", "training"]
    assert (detail["output"]["duration_s"], policy["new_duration_s"]) == (100.0, 200.0)
    assert "submit_s" not in detail and "start_s" not in detail
    weights = detail["jain_weights"]  # category -> weight, only categories with weight > 0
    assert weights and all(w > 0 for w in weights.values())
    assert policy["target_gpu"] >= 1 and policy["capped_reason"] in ("min_gpus", "growth_limit", "none")
    assert sum(weights.values()) == pytest.approx(1.0, abs=0.01)  # weights are rounded to 2 decimals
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
        "admission_base_threshold_s: 10\n"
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
        ["--jobs", str(jobs), *_COMMON, "--admission-policy", "job-resize", "--admission-base-threshold-s", "10",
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
        "m,90,6,10,1,\n"
        "late,100,4,100,1,3\n"
    )
    proc = _run_cli(
        ["--jobs", str(jobs), *_COMMON, "--admission-policy", "job-resize", "--admission-base-threshold-s", "10",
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
        ["--jobs", str(jobs), *_COMMON, "--admission-policy", "job-halt", "--admission-base-threshold-s", "10",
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


# ---------------------------------------------------------------- recommendations


def _rec_policy(recommendations: dict[int, Recommendation], capacity: int = 64) -> AdmissionPolicyJobResize:
    """Equal weights, running 12 M + 20 L GPUs: a 20-GPU job 0 is shrunk to 8 GPUs (250 s) by the policy."""
    policy = _on([1 / 3, 1 / 3, 1 / 3])
    policy.cluster_capacity_gpus = capacity
    policy.recommendations = recommendations
    return policy


def _admit_job0(policy: AdmissionPolicyJobResize) -> tuple[int, float]:
    return policy.admit(1.0, 0, 20, 100.0, [], [12, 20], _anything)


def _policy_target() -> int:
    plain = _rec_policy({})
    _admit_job0(plain)
    return plain.target_gpus[0]


def test_recommendation_replaces_policy_size_and_duration() -> None:
    target = _policy_target()
    policy = _rec_policy({0: Recommendation(target, 4, 321.0)})
    assert _admit_job0(policy) == (4, 321.0)
    assert policy.resizes[0] == Resize(20, 100.0, 4, 321.0)
    assert policy.capped_reasons[0] == "recommended"
    assert policy.target_gpus[0] == target
    assert policy.recommendation_used == {0}


def test_recommendation_with_blank_duration_rescales_linearly() -> None:
    policy = _rec_policy({0: Recommendation(_policy_target(), 4, None)})
    assert _admit_job0(policy) == (4, 500.0)  # 100 s * 20/4


def test_recommendation_is_used_whatever_its_target() -> None:
    policy = _rec_policy({0: Recommendation(_policy_target() * 2, 4, 321.0)})
    assert _admit_job0(policy) == (4, 321.0)
    assert policy.recommendation_used == {0}
    assert policy.capped_reasons[0] == "recommended"


def test_recommendation_above_the_cluster_capacity_is_ignored() -> None:
    policy = _rec_policy({0: Recommendation(_policy_target(), 128, 10.0)})
    assert _admit_job0(policy) == (8, 250.0)
    assert policy.recommendation_used == set()


def test_job_without_recommendation_keeps_the_policy_size() -> None:
    policy = _rec_policy({1: Recommendation(_policy_target(), 4, 321.0)})
    assert _admit_job0(policy) == (8, 250.0)
    assert policy.recommendation_used == set()


def test_recommendation_does_not_resize_a_job_the_policy_keeps() -> None:
    policy = _on([1.0, 0.0, 0.0])  # a single weighted category: the policy keeps the job as submitted
    policy.cluster_capacity_gpus = 64
    policy.recommendations = {0: Recommendation(4, 2, 5.0)}
    assert policy.admit(1.0, 0, 4, 10.0, [], [], _anything) == (4, 10.0)
    assert policy.resizes == {} and policy.recommendation_used == set()


def test_schedule_rejects_bad_recommendations() -> None:
    jobs = _starvation_jobs()
    rec = {"nope": Recommendation(2, 2, None)}
    with pytest.raises(ValueError, match="not in the jobs"):
        schedule(jobs, policy="consolidated-fcfs", num_nodes=2, node_gpus=8, admission="job-resize",
                 admission_recommendations=rec)
    with pytest.raises(ValueError, match="job-resize"):
        schedule(jobs, policy="consolidated-fcfs", num_nodes=2, node_gpus=8, admission="job-halt",
                 admission_recommendations={"late": Recommendation(2, 2, None)})


def test_schedule_uses_recommendation_and_cli_details(tmp_path: Path) -> None:
    # "m" (S) waits 99 s at t=100 while "xs" waits 10 s: S dominates, so "late" (4 GPUs) is grown to 8 (target 8)
    jobs, out, details = tmp_path / "jobs.csv", tmp_path / "on.csv", tmp_path / "on-summary-job-resize-details.json"
    jobs.write_text(
        "job_id,submit_s,gpus,duration_s,nodes\n"
        "hog,0,16,1000,2\n"
        "xs,90,2,10,1\n"
        "m,1,6,10,1\n"
        "late,100,4,100,1\n"
    )
    args = ["--jobs", str(jobs), *_COMMON, "--admission-policy", "job-resize", "--admission-base-threshold-s", "10"]
    assert _run_cli([*args, "--out", str(out)]).returncode == 0
    (first,) = json.loads(details.read_text())
    assert "recommendation_used" not in first["admission_policy"]
    target = first["admission_policy"]["target_gpu"]

    recs = tmp_path / "recs.csv"
    recs.write_text(f"job_id,target_gpu,recommended_gpus,duration_s\nlate,{target},2,333.0\n")
    out2 = tmp_path / "rec.csv"
    proc = _run_cli([*args, "--admission-recommendations", str(recs), "--out", str(out2)])
    assert proc.returncode == 0, proc.stderr
    (detail,) = json.loads((tmp_path / "rec-summary-job-resize-details.json").read_text())
    assert detail["admission_policy"]["recommendation_used"] is True
    assert (detail["admission_policy"]["new_gpus"], detail["admission_policy"]["new_duration_s"]) == (2, 333.0)
    assert detail["admission_policy"]["capped_reason"] == "recommended"

    # a row made for another target is used all the same: the target is not matched
    recs.write_text(f"job_id,target_gpu,recommended_gpus,duration_s\nlate,{target + 1000},2,333.0\n")
    out3 = tmp_path / "other.csv"
    assert _run_cli([*args, "--admission-recommendations", str(recs), "--out", str(out3)]).returncode == 0
    (other,) = json.loads((tmp_path / "other-summary-job-resize-details.json").read_text())
    assert other["admission_policy"]["recommendation_used"] is True
    assert other["admission_policy"]["new_gpus"] == 2


def test_cli_rejects_recommendations_without_job_resize(tmp_path: Path) -> None:
    recs = tmp_path / "recs.csv"
    recs.write_text("job_id,target_gpu,recommended_gpus,duration_s\nlate,2,2,\n")
    proc = _run_cli(["--jobs", str(_jobs_file(tmp_path)), *_COMMON, "--admission-recommendations", str(recs)])
    assert proc.returncode == 2 and "job-resize" in proc.stderr


def test_load_admission_recommendations(tmp_path: Path) -> None:
    path = tmp_path / "recs.csv"
    path.write_text("job_id,target_gpu,recommended_gpus,duration_s\na,64,32,441.04\nb,1,2,\nc,,4,9\n")
    assert _load_admission_recommendations(path) == {
        "a": Recommendation(64, 32, 441.04),
        "b": Recommendation(1, 2, None),
    }  # c has no target_gpu: skipped
    for header in ("target_gpu,recommended_gpus", "job_id,recommended_gpus", "job_id,target_gpu"):
        path.write_text(f"{header}\n")
        with pytest.raises(ValueError, match="missing required column"):
            _load_admission_recommendations(path)
    path.write_text("job_id,target_gpu,recommended_gpus\na,2,0\n")
    with pytest.raises(ValueError, match="< 1"):
        _load_admission_recommendations(path)
    with pytest.raises(ValueError, match="not found"):
        _load_admission_recommendations(tmp_path / "nope.csv")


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


# ---------------------------------------------------------------- recommended nodes


def test_nodes_after_admit_uses_a_valid_recommended_node_count() -> None:
    policy = _rec_policy({0: Recommendation(_policy_target(), 8, None, 4)})
    assert _admit_job0(policy) == (8, 250.0)
    assert policy.recommended_nodes == {0: 4}
    assert policy.nodes_after_admit(0, 1, 8, [8] * 4) == 4  # recommended; the policy's own rule would give 1
    assert policy.nodes_after_admit(1, 1, 8, [8] * 4) == 1  # no recommendation for job 1: the policy's rule


def test_nodes_after_admit_falls_back_when_recommended_nodes_do_not_fit() -> None:
    policy = _rec_policy({0: Recommendation(_policy_target(), 8, None, 16)})
    _admit_job0(policy)
    assert policy.nodes_after_admit(0, 1, 8, [8] * 4) == 1  # 16 nodes do not exist
    policy.recommended_nodes[0] = 3
    assert policy.nodes_after_admit(0, 1, 2, [8] * 4) == 1  # more nodes than GPUs
    assert policy.nodes_after_admit(0, 1, 8, [2, 2, 2, 2]) == 4  # 3 nodes of 2 cannot take 8 GPUs: policy's rule


def test_recommended_nodes_used_whatever_the_target() -> None:
    policy = _rec_policy({0: Recommendation(_policy_target() * 2, 8, None, 4)})
    _admit_job0(policy)
    assert policy.recommended_nodes == {0: 4}


@pytest.mark.parametrize("policy", ["consolidated-fcfs", "consolidated-backfill"])
def test_schedule_places_the_job_on_the_recommended_nodes(policy: str) -> None:
    jobs = _starvation_jobs()  # "late" (4 GPUs) is resized to 2 GPUs at target 2
    plain = {r.job_id: r for r in schedule(
        jobs, policy=policy, num_nodes=2, node_gpus=8, admission="job-resize", admission_base_threshold_s=10.0).jobs}
    target = plain["late"].target_gpu
    rec = {"late": Recommendation(target, 2, None, 2)}
    result = schedule(jobs, policy=policy, num_nodes=2, node_gpus=8, admission="job-resize",
                      admission_base_threshold_s=10.0, admission_recommendations=rec)
    late = {r.job_id: r for r in result.jobs}["late"]
    assert late.gpus == 2 and late.recommendation_used
    assert len(late.nodes) == 2 and sorted(count for _, count in late.nodes) == [1, 1]  # 1 GPU on each of 2 nodes


def test_load_admission_recommendations_with_nodes(tmp_path: Path) -> None:
    path = tmp_path / "recs.csv"
    path.write_text(
        "job_id,target_gpu,target_nodes,recommended_gpus,recommended_nodes,duration_s\n"
        "a,64,8,32,4,441.04\nb,1,,2,,\n"
    )
    assert _load_admission_recommendations(path) == {
        "a": Recommendation(64, 32, 441.04, 4, 8),
        "b": Recommendation(1, 2, None, None, None),
    }
    path.write_text("job_id,target_gpu,recommended_gpus,recommended_nodes\na,2,2,0\n")
    with pytest.raises(ValueError, match="recommended_nodes"):
        _load_admission_recommendations(path)


# ---------------------------------------------------------------- recommendation service integration


def _valid_job_spec(job_id: str = "j0", orig_gpus: int = 20, orig_nodes: int = 1, duration_s: float = 100.0) -> dict:
    return {
        "job_id": job_id,
        "gpus": orig_gpus,
        "nodes": orig_nodes,
        "duration_s": duration_s,
        "metadata": {
            "metadata.model_name": "granite-3.1-8b-instruct",
            "metadata.method": "full",
            "metadata.tokens_per_sample": "20000",
            "metadata.batch_size": "8",
            "metadata.train_runtime": "50.0",
        },
    }


def test_service_recommendation_applied() -> None:
    from kavier.sdk.cluster.core.recommender import Recommendation as ServiceRecommendation

    calls = []

    def mock_recommend(req):
        calls.append(req)
        return ServiceRecommendation(gpus=4, nodes=1, duration_s=321.0, est_duration_linear_s=500.0)

    policy = _rec_policy({}, capacity=64)
    policy.service_recommend_fn = mock_recommend
    policy.job_specs = {0: _valid_job_spec("j0", 20, 1, 100.0)}

    assert _admit_job0(policy) == (4, 321.0)
    assert len(calls) == 1
    req = calls[0]
    assert req.job_id == "j0"
    assert req.direction == "down"
    assert req.orig_gpus == 20
    assert req.target_gpus == 8  # the policy's constrained choice (best) is passed as target for "down"
    assert policy.recommendation_used == {0}
    assert policy.recommendation_source[0] == "service"
    assert policy.recommendation_linear_estimates[0] == 500.0


def test_service_recommendation_none_skips_resize() -> None:
    calls = []

    def mock_recommend(req):
        calls.append(req)
        return None

    policy = _rec_policy({}, capacity=64)
    policy.service_recommend_fn = mock_recommend
    policy.job_specs = {0: _valid_job_spec("j0", 20, 1, 100.0)}

    # No recommendation from the service: job is left unchanged
    assert _admit_job0(policy) == (20, 100.0)
    assert len(calls) == 1
    assert policy.resizes == {}
    assert policy.resize_skipped == {0}
    assert policy.recommendation_source[0] == "fallback"
    assert policy.recommendation_fallback_reason[0] == "no-recommendation"


def test_memoization_same_request_calls_once() -> None:
    from kavier.sdk.cluster.core.recommender import Recommendation as ServiceRecommendation

    calls = []

    def mock_recommend(req):
        calls.append(req)
        return ServiceRecommendation(gpus=4, nodes=1, duration_s=321.0)

    policy = _rec_policy({}, capacity=64)
    policy.service_recommend_fn = mock_recommend
    policy.job_specs = {0: _valid_job_spec("j0", 20, 1, 100.0)}

    assert _admit_job0(policy) == (4, 321.0)
    assert len(calls) == 1

    # Second admit with the exact same request uses the memo
    assert _admit_job0(policy) == (4, 321.0)
    assert len(calls) == 1


def test_changed_target_triggers_new_request() -> None:
    from kavier.sdk.cluster.core.recommender import Recommendation as ServiceRecommendation

    calls = []

    def mock_recommend(req):
        calls.append(req)
        if req.target_gpus == 8:
            return ServiceRecommendation(gpus=6, nodes=1, duration_s=300.0)
        return ServiceRecommendation(gpus=16, nodes=2, duration_s=150.0)

    policy = AdmissionPolicyJobResize(categories=SML, cluster_capacity_gpus=64)
    policy.policy_action_enabled = True
    policy.check_starvation = lambda now, pending: None  # type: ignore[method-assign]
    policy.service_recommend_fn = mock_recommend
    policy.job_specs = {0: _valid_job_spec("j0", 4, 1, 100.0)}

    # First state: weights [0.5, 0.5, 0.0], running [10 M GPUs] -> grows to 8 (target 8)
    policy.weights = [0.5, 0.5, 0.0]
    res1 = policy.admit(1.0, 0, 4, 100.0, [], [10], _anything)
    assert res1 == (6, 300.0)
    assert len(calls) == 1
    assert calls[0].target_gpus == 8

    # Second state: weights [0.1, 0.1, 0.8], running 8 S + 9 M GPUs -> 12-GPU job grows to 24 (target 24)
    policy.weights = [0.1, 0.1, 0.8]
    policy.job_specs = {0: _valid_job_spec("j0", 12, 1, 100.0)}
    res2 = policy.admit(2.0, 0, 12, 100.0, [(8, 0.0)], [9], _anything)
    assert res2 == (16, 150.0)
    assert len(calls) == 2
    assert calls[1].target_gpus == 24 and calls[0].target_gpus == 8


def test_flip_between_up_and_down_triggers_new_request() -> None:
    from kavier.sdk.cluster.core.recommender import Recommendation as ServiceRecommendation

    calls = []

    def mock_recommend(req):
        calls.append(req)
        return ServiceRecommendation(gpus=8, nodes=1, duration_s=100.0)

    policy = AdmissionPolicyJobResize(categories=SML, cluster_capacity_gpus=64)
    policy.policy_action_enabled = True
    policy.check_starvation = lambda now, pending: None  # type: ignore[method-assign]
    policy.service_recommend_fn = mock_recommend
    policy.job_specs = {0: _valid_job_spec("j0", 12, 1, 100.0)}

    # State 1: shrink from 12 to 8 (direction "down")
    policy.weights = [1 / 3, 1 / 3, 1 / 3]
    policy.admit(1.0, 0, 12, 100.0, [], [12, 20], _anything)
    assert len(calls) == 1
    assert calls[0].direction == "down"

    # State 2: grow from 12 to 24 (direction "up")
    policy.weights = [0.1, 0.1, 0.8]
    policy.admit(2.0, 0, 12, 100.0, [(8, 0.0)], [9], _anything)
    assert len(calls) == 2
    assert calls[1].direction == "up"


def test_file_and_service_recommendations_identical_details(tmp_path: Path) -> None:
    from kavier.cli.cluster import _resized_details
    from kavier.sdk.cluster.core.recommender import Recommendation as ServiceRecommendation

    # Setup starvation trace
    jobs = [
        {"submit_s": 0.0, "gpus": 16, "duration_s": 1000.0, "nodes": 2, "job_id": "hog",
         "metadata": {"metadata.model_name": "m", "metadata.method": "f", "metadata.tokens_per_sample": "100", "metadata.batch_size": "8"}},
        {"submit_s": 1.0, "gpus": 2, "duration_s": 10.0, "nodes": 1, "job_id": "xs",
         "metadata": {"metadata.model_name": "m", "metadata.method": "f", "metadata.tokens_per_sample": "100", "metadata.batch_size": "8"}},
        {"submit_s": 1.0, "gpus": 6, "duration_s": 10.0, "nodes": 1, "job_id": "m",
         "metadata": {"metadata.model_name": "m", "metadata.method": "f", "metadata.tokens_per_sample": "100", "metadata.batch_size": "8"}},
        {"submit_s": 100.0, "gpus": 4, "duration_s": 100.0, "nodes": 1, "job_id": "late",
         "metadata": {"metadata.model_name": "m", "metadata.method": "f", "metadata.tokens_per_sample": "100", "metadata.batch_size": "8", "metadata.train_runtime": "50.0"}},
    ]
    meta_dict = {j["job_id"]: j["metadata"] for j in jobs}

    # Run 1: file recommendation
    rec_file = {"late": Recommendation(target_gpu=2, gpus=2, duration_s=333.0, nodes=1)}
    res_file = schedule(
        jobs, policy="consolidated-backfill", num_nodes=2, node_gpus=8,
        admission="job-resize", admission_base_threshold_s=10.0, admission_recommendations=rec_file
    )
    details_file = _resized_details(res_file, meta_dict)

    # Run 2: service recommendation
    def service_rec(req):
        return ServiceRecommendation(gpus=2, nodes=1, duration_s=333.0)

    res_service = schedule(
        jobs, policy="consolidated-backfill", num_nodes=2, node_gpus=8,
        admission="job-resize", admission_base_threshold_s=10.0, admission_recommend=service_rec
    )
    details_service = _resized_details(res_service, meta_dict)

    # Except for recommendation_source (file vs service), details are identical
    assert len(details_file) == len(details_service) == 1
    assert details_file[0]["admission_policy"]["recommendation_used"] == details_service[0]["admission_policy"]["recommendation_used"] == True
    assert details_file[0]["admission_policy"]["new_gpus"] == details_service[0]["admission_policy"]["new_gpus"]
    assert details_file[0]["admission_policy"]["new_duration_s"] == details_service[0]["admission_policy"]["new_duration_s"]
    assert details_file[0]["admission_policy"]["capped_reason"] == details_service[0]["admission_policy"]["capped_reason"] == "recommended"


def test_cli_mutual_exclusion_recommender_flags(tmp_path: Path) -> None:
    jobs = tmp_path / "jobs.csv"
    jobs.write_text(
        "job_id,submit_s,gpus,duration_s,nodes,metadata.model_name,metadata.method,metadata.tokens_per_sample,metadata.batch_size\n"
        "j1,0,4,100,1,m,f,100,8\n"
    )
    recs = tmp_path / "recs.csv"
    recs.write_text("job_id,target_gpu,recommended_gpus\nj1,2,2\n")

    proc = _run_cli([
        "--jobs", str(jobs), *_COMMON, "--admission-policy", "job-resize",
        "--admission-recommendations", str(recs),
        "--admission-recommender-url", "http://127.0.0.1:8765"
    ])
    assert proc.returncode == 2 and "mutually exclusive" in proc.stderr


def test_cli_recommender_url_requires_job_resize(tmp_path: Path) -> None:
    jobs = tmp_path / "jobs.csv"
    jobs.write_text("job_id,submit_s,gpus,duration_s,nodes\nj1,0,4,100,1\n")
    proc = _run_cli([
        "--jobs", str(jobs), *_COMMON, "--admission-policy", "job-halt",
        "--admission-recommender-url", "http://127.0.0.1:8765"
    ])
    assert proc.returncode == 2 and "job-resize" in proc.stderr


@pytest.mark.parametrize(
    ("training_time", "expected_output_value", "expected_new_training_time"),
    [
        ("", None, None),  # trace without training_time_seconds
        ("80", 80.0, 280.0),  # 80 * 350 / 100
    ],
)
def test_cli_with_recommender_service(
    tmp_path: Path, training_time: str, expected_output_value: float | None, expected_new_training_time: float | None
) -> None:
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    received: list[dict] = []

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, *args): pass
        def do_GET(self):
            if self.path == "/health":
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"status": "ok"}')
            else:
                self.send_response(404); self.end_headers()
        def do_POST(self):
            if self.path == "/recommend":
                length = int(self.headers.get("Content-Length", 0))
                req = json.loads(self.rfile.read(length))
                received.append(req)
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                resp = {
                    "job_id": req["job_id"],
                    "recommended": True,
                    "gpus": 2,
                    "nodes": 1,
                    "est_duration_s": 350.0,
                    "est_duration_linear_s": 200.0,
                }
                self.wfile.write(json.dumps(resp).encode("utf-8"))
            else:
                self.send_response(404); self.end_headers()

    server = HTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        jobs = tmp_path / "jobs.csv"
        jobs.write_text(
            "job_id,submit_s,gpus,duration_s,nodes,metadata.model_name,metadata.method,metadata.tokens_per_sample,metadata.batch_size,metadata.train_runtime,metadata.training_time_seconds\n"
            "hog,0,16,1000,2,m,f,100,8,500,\n"
            "xs,1,2,10,1,m,f,100,8,5,\n"
            "m,90,6,10,1,m,f,100,8,5,\n"
            f"late,100,4,100,1,m,f,100,8,50,{training_time}\n"
        )
        out = tmp_path / "out.csv"
        proc = _run_cli([
            "--jobs", str(jobs), *_COMMON, "--admission-policy", "job-resize", "--admission-base-threshold-s", "10",
            "--admission-recommender-url", f"http://127.0.0.1:{port}",
            "--out", str(out),
        ])
        assert proc.returncode == 0, proc.stderr
        summary = json.loads(proc.stdout[proc.stdout.index("{") :])
        assert summary["admission"] == "job-resize"
        assert summary["recommender"] == "service"
        assert summary["recommender_url"] == f"http://127.0.0.1:{port}"
        assert summary["recommender_requests"] == 1
        assert summary["recommender_answered"] == 1
        assert summary["recommender_no_recommendation"] == 0

        details = json.loads((tmp_path / "out-summary-job-resize-details.json").read_text())
        assert len(details) == 1
        d = details[0]
        assert d["admission_policy"]["recommendation_used"] is True
        assert d["admission_policy"]["recommendation_source"] == "service"
        assert d["admission_policy"]["new_gpus"] == 2
        assert d["admission_policy"]["new_duration_s"] == 350.0
        # What the simulator sent to the service: training_time_seconds next to train_runtime and duration_s
        assert len(received) == 1
        assert received[0]["output"] == {
            "train_runtime": 50.0,
            "duration_s": 100.0,
            "training_time_seconds": expected_output_value,
        }
        assert d["admission_policy"]["new_train_runtime"] == 175.0  # 50 * 350 / 100
        assert d["admission_policy"]["new_training_time_seconds"] == expected_new_training_time
        assert d["output"] == {"train_runtime": 50.0, "duration_s": 100.0, "training_time_seconds": expected_output_value}
        assert d["estimations_linear"]["est_duration_linear_s"] == 200.0
    finally:
        server.shutdown()
        server.server_close()


def test_cli_with_recommender_service_fallback(tmp_path: Path) -> None:
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, *args): pass
        def do_GET(self):
            if self.path == "/health":
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"status": "ok"}')
            else:
                self.send_response(404); self.end_headers()
        def do_POST(self):
            if self.path == "/recommend":
                self.send_response(500)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"error": "the recommender failed"}')
            else:
                self.send_response(404); self.end_headers()

    server = HTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        jobs = tmp_path / "jobs.csv"
        jobs.write_text(
            "job_id,submit_s,gpus,duration_s,nodes,metadata.model_name,metadata.method,metadata.tokens_per_sample,metadata.batch_size,metadata.train_runtime\n"
            "hog,0,16,1000,2,m,f,100,8,500\n"
            "xs,1,2,10,1,m,f,100,8,5\n"
            "m,90,6,10,1,m,f,100,8,5\n"
            "late,100,4,100,1,m,f,100,8,50\n"
        )
        out = tmp_path / "out.csv"
        proc = _run_cli([
            "--jobs", str(jobs), *_COMMON, "--admission-policy", "job-resize", "--admission-base-threshold-s", "10",
            "--admission-recommender-url", f"http://127.0.0.1:{port}",
            "--admission-recommender-on-error", "fallback",
            "--out", str(out),
        ])
        assert proc.returncode == 0, proc.stderr
        summary = json.loads(proc.stdout[proc.stdout.index("{") :])
        assert summary["admission"] == "job-resize"
        assert summary["recommender"] == "service"
        assert summary["recommender_requests"] == 1
        assert summary["recommender_answered"] == 0
        assert summary["recommender_fallbacks"]["service-error"] == 1

        details = json.loads((tmp_path / "out-summary-job-resize-details.json").read_text())
        assert len(details) == 1
        d = details[0]
        assert "recommendation_used" not in d["admission_policy"]
        assert d["admission_policy"]["recommendation_source"] == "fallback"
        assert d["admission_policy"]["recommendation_fallback_reason"] == "service-error"
        # Service had no recommendation: job is skipped (kept unchanged), no new_* fields
        assert d["admission_policy"]["skipped"] is True
        assert "new_gpus" not in d["admission_policy"]
        assert "new_duration_s" not in d["admission_policy"]
    finally:
        server.shutdown()
        server.server_close()
