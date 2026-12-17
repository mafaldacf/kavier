"""Admission policies: categories, p90 weights, the re-sizing rule (fair-gpu),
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
from kavier.sdk.cluster.core import admission as admission_module
from kavier.sdk.cluster.core.admission import base as _admission_base
from kavier.sdk.cluster.core.admission import fair_gpu as _admission_fair_gpu
from kavier.sdk.cluster.core.admission import (
    DEFAULT_CATEGORIES,
    DEFAULT_OVERTAKEN,
    AdmissionPolicyFairGPU,
    AdmissionPolicyHold,
    AdmissionPolicyJobHalt,
    AdmissionPolicyFairGPU,
    Categories,
    FairGPUAdmission,
    HoldAdmission,
    Resize,
    p90,
    weighted_jain,
    weighted_jain_per_job,
)

POLICIES = ["distributed-fcfs", "distributed-backfill", "consolidated-fcfs", "consolidated-backfill"]
SML = Categories.from_mapping({"S": 1, "M": 9, "L": 17})  # 3 categories keep the hand maths short


@pytest.fixture(autouse=True)
def _pin_policy_constants(monkeypatch: pytest.MonkeyPatch) -> None:
    """The hand-derived oracles below assume the original rules: <= 2x growth, 50% dominant share, and no
    overtaken requirement (their tiny scenarios cannot overtake 5 jobs)."""
    monkeypatch.setattr(admission_module, "DEFAULT_MAX_GROWTH_FACTOR", 2)
    monkeypatch.setattr(admission_module, "DEFAULT_DOMINANT_SHARE", 0.5)
    monkeypatch.setattr(_admission_base, "DEFAULT_MAX_GROWTH_FACTOR", 2)
    monkeypatch.setattr(_admission_base, "DEFAULT_DOMINANT_SHARE", 0.5)
    monkeypatch.setattr(_admission_base, "DEFAULT_OVERTAKEN", 0)
    monkeypatch.setattr(_admission_fair_gpu, "DEFAULT_MAX_GROWTH_FACTOR", 2)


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
    cats = Categories.from_mapping({"S": 1, "M": 9, "L": 17})
    assert len(cats) == 3
    assert [cats.index(g) for g in (1, 8, 9, 16, 17, 99)] == [0, 0, 1, 1, 2, 2]


@pytest.mark.parametrize(
    ("spec", "message"),
    [
        ({}, "non-empty mapping"),
        ({"S": 2, "L": 16}, "must start at 1"),  # first must be 1
        ({"S": 1, "M": 9, "L": 9}, "greater than the previous"),  # not strictly ascending
        ({"S": 1, "M": 9, "L": 4}, "greater than the previous"),
        ({"S": 0, "L": 9}, "greater than the previous"),
        ({"S": 1, "L": 2.5}, "greater than the previous"),
        ({"S": 1, "L": None}, "greater than the previous"),  # null is no longer allowed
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
    assert weighted_jain([1, 2, 8], [1, 2, 8]) == pytest.approx(1.0)
    assert weighted_jain([4, 0, 0], [1, 1, 1]) == pytest.approx(1 / 3)
    assert weighted_jain([0, 0, 0], [1, 1, 1]) == 1.0


def test_weighted_jain_per_job() -> None:
    # 2 jobs with equal shares -> Jain index is 1.0
    # Pending: 1 S job with 8 GPUs, candidate: 8 GPUs (S), weights: [0.1, 0.1, 0.8] -> shares [80, 80]
    assert weighted_jain_per_job([(8, 0.0)], 8, [0.1, 0.1, 0.8], SML) == pytest.approx(1.0)
    # Single job -> Jain index is 1.0
    assert weighted_jain_per_job([], 4, [0.1, 0.1, 0.8], SML) == pytest.approx(1.0)
    # Shares 80 and 30 -> (110)^2 / (2 * (6400 + 900)) = 12100 / 14600 ≈ 0.828767
    assert weighted_jain_per_job([(8, 0.0)], 24, [0.1, 0.1, 0.8], SML) == pytest.approx(12100 / 14600)


# ---------------------------------------------------------------- weights


def test_dormant_until_threshold_crossed() -> None:
    policy = AdmissionPolicyFairGPU(base_threshold_s=100.0, categories=SML, cluster_capacity_gpus=1 << 20)
    pending = [(16, 0.0)]  # one M job (9-16 GPUs -> threshold 16 * 100) submitted at t=0
    assert policy.admit(1600.0, 0, 2, 50.0, pending, [], _anything) == (2, 50.0)  # p90 1600 is not > 1600
    assert not policy.policy_action_enabled
    policy.admit(1601.0, 1, 2, 50.0, pending, [], _anything)  # refreshed at every admit: 1601 > 1600
    assert policy.policy_action_enabled
    assert policy.dominant_category == "M"


def test_threshold_grows_with_the_category_upper_gpu_bound() -> None:
    policy = AdmissionPolicyFairGPU(base_threshold_s=10.0)  # default categories: XS 1-2, S 3-8, M 9-16, L 17-32, XL > 32
    assert [policy.threshold_s(i) for i in range(5)] == [20.0, 80.0, 160.0, 320.0, 640.0]


def test_weights_are_epsilon_smoothed() -> None:
    policy = AdmissionPolicyFairGPU(base_threshold_s=10.0, categories=SML)
    # S job waited 100 s, M job 300 s, L job 600 s; the same epsilon (base_threshold_s = 10) for every category
    # Smoothed: S = 100+10=110, M = 300+10=310, L = 600+10=610; sum = 1030
    # Weights = [110/1030, 310/1030, 610/1030]
    policy.check_hol_blocking(1000.0, [(24, 400.0), (12, 700.0), (4, 900.0)])
    assert policy.policy_action_enabled
    assert policy.dominant_category == "L"
    assert policy.weights == pytest.approx([110 / 1030, 310 / 1030, 610 / 1030])


def test_category_without_waiting_jobs_gets_positive_smoothed_weight() -> None:
    policy = AdmissionPolicyFairGPU(base_threshold_s=10.0)  # default 5 categories: XS, S, M, L, XL
    policy.check_hol_blocking(100.0, [(4, 0.0)])  # only an S job waits (wait 100 s)
    # epsilon = base_threshold_s = 10 for every category; S smoothed = 100+10 = 110, others = 10; sum = 150
    # All weights remain strictly positive
    assert all(w > 0 for w in policy.weights)
    assert policy.weights == pytest.approx([10 / 150, 110 / 150, 10 / 150, 10 / 150, 10 / 150])


def test_weights_refresh_at_every_call() -> None:
    policy = AdmissionPolicyFairGPU(base_threshold_s=10.0, categories=SML)
    policy.check_hol_blocking(100.0, [(4, 0.0)])  # S waits 100 s
    assert policy.weights == pytest.approx([110 / 130, 10 / 130, 10 / 130])
    policy.check_hol_blocking(101.0, [(24, 0.0)])  # L waits 101 s
    assert policy.weights == pytest.approx([10 / 131, 10 / 131, 111 / 131])


# ---------------------------------------------------------------- re-sizing


def _on(
    weights: list[float], categories: Categories = SML, min_gpus: dict[int, int] | None = None
) -> AdmissionPolicyFairGPU:
    policy = AdmissionPolicyFairGPU(categories=categories, min_gpus=min_gpus, cluster_capacity_gpus=1 << 20)
    policy.policy_action_enabled = True
    policy.weights = weights
    policy.check_starvation = lambda *args, **kwargs: None  # type: ignore[method-assign]
    policy.check_hol_blocking = lambda *args, **kwargs: None  # type: ignore[method-assign]
    return policy


def test_sizes_job_to_balance_pending_queue_shares() -> None:
    # Weights [.1, .1, .8]; pending holds 8 S-GPUs (share = 8 / 0.1 = 80).
    # A 12-GPU job arrives (candidates 1..24).
    # Candidate g=8 (S) gives share = 8 / 0.1 = 80 -> shares [80, 80], Jain = 1.0 (perfect balance).
    policy = _on([0.1, 0.1, 0.8])
    assert policy.admit(1.0, 7, 12, 100.0, pending=[(8, 0.0)], running=[9], feasible=_anything) == (8, 150.0)
    assert policy.resizes[7] == Resize(12, 100.0, 8, 150.0)


def test_target_gpu_and_capped_reason() -> None:
    # Pending 1 L job of 24 GPUs (weight 0.6, share = 40); arriving job has 10 GPUs.
    # At g=24 (L), share = 24 / 0.6 = 40 (Jain 1.0). Target is 24, but 2x cap restricts to 20 -> growth_limit.
    policy = _on([0.5, 0.5, 0.6])
    assert policy.admit(1.0, 0, 10, 100.0, [(24, 0.0)], [8, 9], _anything)[0] == 20
    assert policy.target_gpus[0] == 24 and policy.capped_reasons[0] == "growth_limit"
    assert policy.best_gpus[0] == 20
    assert policy.best_nodes[0] >= 1

    # A job whose best count lies under its min_gpus floor is held back by the floor.
    shrink = _on([1 / 3, 1 / 3, 1 / 3], min_gpus={0: 10})
    shrink.admit(1.0, 0, 20, 100.0, [(8, 0.0)], [12, 20], _anything)
    assert shrink.target_gpus[0] == 8 and shrink.capped_reasons[0] == "min_gpus"

    # Nothing limits a job that reaches its target.
    free = _on([1 / 3, 1 / 3, 1 / 3])
    assert free.admit(1.0, 0, 20, 100.0, [(8, 0.0)], [12, 20], _anything)[0] == 8
    assert (free.target_gpus[0], free.capped_reasons[0]) == (8, "none")


def test_never_grows_beyond_the_cluster_capacity() -> None:
    # Pending L job of 18 GPUs (weight 0.98, share 18.37).
    # For a 10-GPU job, candidate in L (weight 0.98) has share g / 0.98. Larger g gets closer to 18.37.
    # The best is the largest allowed count, capped by the cluster capacity (18 GPUs).
    policy = _on([0.01, 0.01, 0.98])
    policy.cluster_capacity_gpus = 18
    assert policy.admit(1.0, 0, 10, 100.0, [(18, 0.0)], [8, 9], _anything)[0] == 18
    # A job above the capacity is rejected.
    with pytest.raises(ValueError, match="exceed cluster capacity"):
        policy.admit(1.0, 1, 30, 100.0, [], [8, 9], _anything)


def test_shrinks_job_and_stretches_duration() -> None:
    # Equal weights; pending holds one 8-GPU S job (share = 24). A 20-GPU job arrives.
    # Shrunk to 8 GPUs -> share 24 -> Jain = 1.0. Duration scales inversely: 100 s * 20/8 = 250 s.
    policy = _on([1 / 3, 1 / 3, 1 / 3])
    assert policy.admit(1.0, 0, 20, 100.0, [(8, 0.0)], [12, 20], _anything) == (8, 250.0)
    assert policy.resizes[0] == Resize(20, 100.0, 8, 250.0)


def test_min_gpus_is_a_floor_for_that_job_only() -> None:
    # Equal weights; pending holds one 8-GPU S job (share = 24). Job 0 is a 20-GPU job.
    # With min_gpus=10, S sizes (1..8) are out of reach: closest is 10 GPUs. Duration: 100 * 20/10 = 200 s.
    policy = _on([1 / 3, 1 / 3, 1 / 3], min_gpus={0: 10})
    assert policy.admit(1.0, 0, 20, 100.0, [(8, 0.0)], [12, 20], _anything) == (10, 200.0)
    # Job 1 has no min_gpus entry -> no OOM check -> it may still shrink to 8.
    assert policy.admit(1.0, 1, 20, 100.0, [(8, 0.0)], [12, 20], _anything) == (8, 250.0)


def test_min_gpus_above_the_requested_gpus_never_forces_growth() -> None:
    policy = _on([1 / 3, 1 / 3, 1 / 3], min_gpus={0: 30})
    assert policy.admit(1.0, 0, 20, 100.0, [(20, 0.0)], [12, 20], _anything) == (20, 100.0)
    assert policy.resizes == {}


def test_unchanged_job_is_not_recorded() -> None:
    policy = _on([1.0, 0.0, 0.0])  # a single weighted category: every candidate scores 1.0 -> tie -> keep
    assert policy.admit(1.0, 0, 4, 10.0, [], [], _anything) == (4, 10.0)
    assert policy.resizes == {}


def test_invalid_parameters() -> None:
    with pytest.raises(ValueError, match="base_threshold_s"):
        AdmissionPolicyFairGPU(base_threshold_s=0)
    with pytest.raises(ValueError, match="base_threshold_s"):
        AdmissionPolicyJobHalt(base_threshold_s=0)


def test_queue_snapshot_includes_job_id_hash() -> None:
    policy = AdmissionPolicyFairGPU(
        categories=SML,
        job_specs={
            10: {"job_id": "job-hash-123", "gpus": 8},
            20: {"job_id": "job-hash-456", "gpus": 16},
        },
    )
    # Pending tuples formatted as (gpus, submit_s, overtaken, job_idx)
    pending = [(8, 10.0, 2, 10), (16, 20.0, 0, 20)]
    snapshot = policy._queue_snapshot(100.0, pending)
    assert snapshot == [
        ("job-hash-123", 8, 90.0, 2),
        ("job-hash-456", 16, 80.0, 0),
    ]


def test_queue_snapshot_under_fcfs_counts_hol_blocked_jobs() -> None:
    policy = AdmissionPolicyFairGPU(categories=SML)
    pending = [(8, 10.0, 0, 10), (16, 20.0, 0, 20), (4, 30.0, 0, 30)]
    snapshot = policy._queue_snapshot(100.0, pending, is_backfill=False)
    assert [entry[3] for entry in snapshot] == [2, 1, 0]  # jobs queued behind each one

# ---------------------------------------------------------------- job-halt unit tests


def test_halt_admission_dormant_and_tracking() -> None:
    policy = AdmissionPolicyHold(base_threshold_s=10.0, categories=SML, cluster_capacity_gpus=64)
    assert not policy.should_halt(2, 4)  # dormant: nothing is held before the starvation check
    # S job waited 100 s, M job 300 s, L job 600 s -> L is dominant starved (share 0.6 >= 0.5)
    policy.check_hol_blocking(1000.0, [(24, 400.0), (12, 700.0), (4, 900.0)])
    assert policy.policy_action_enabled
    assert policy.dominant_category == "L"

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
def test_no_admission_still_records_the_jain_index(policy: str) -> None:
    result = schedule(_starvation_jobs(), policy=policy, num_nodes=2, node_gpus=8)
    assert len(result.jain_trace) == len(result.jobs)  # one point per job entering the queue
    assert all(0.0 < jain <= 1.0 for *_, jain in result.jain_trace)
    assert result.cluster.avg_jain_index == pytest.approx(sum(p[3] for p in result.jain_trace) / len(result.jain_trace))


@pytest.mark.parametrize("policy", POLICIES)
def test_policy_dormant_below_threshold_changes_nothing(policy: str) -> None:
    kw = {"policy": policy, "num_nodes": 2, "node_gpus": 8}
    base = schedule(_starvation_jobs(), **kw)
    on = schedule(_starvation_jobs(), admission="fair-gpu", admission_base_threshold_s=1e9, **kw)
    assert _key(base) == _key(on)
    assert not any(r.resized for r in on.jobs)


@pytest.mark.parametrize("policy", POLICIES)
def test_policy_resizes_the_late_job_and_records_the_change(policy: str) -> None:
    result = schedule(
        _starvation_jobs(), policy=policy, num_nodes=2, node_gpus=8, admission="fair-gpu",
        admission_base_threshold_s=10.0,
    )
    rec = {r.job_id: r for r in result.jobs}
    assert [j for j, r in rec.items() if r.resized] == ["late"]
    late = rec["late"]
    assert (late.orig_gpus, late.gpus) == (4, 5)
    assert (late.orig_duration_s, late.runtime_s) == (100.0, 80.0)  # linear: 100 * 4/5 = 80 s
    assert late.end_s - late.start_s == pytest.approx(80.0)
    assert (late.orig_category, late.category) == ("S", "S")
    assert rec["hog"].category == "M" and rec["hog"].orig_gpus == 16
    assert result.admission == "fair-gpu"


_HOLD_JOBS = [
    # hog (16 GPUs) runs 0..1000; s1, s2 (6 GPUs) queue behind it from t=1, so at t=100 S is the dominant starved category.
    # At t=100 fair-gpu would grow 'late_s' (4 -> 6) and 'late_xs' (2 -> 4).
    {"submit_s": 0.0, "gpus": 16, "duration_s": 1000.0, "nodes": 2, "job_id": "hog"},
    {"submit_s": 1.0, "gpus": 6, "duration_s": 10.0, "nodes": 1, "job_id": "s1"},
    {"submit_s": 1.0, "gpus": 6, "duration_s": 10.0, "nodes": 1, "job_id": "s2"},
    {"submit_s": 100.0, "gpus": 4, "duration_s": 50.0, "nodes": 1, "job_id": "late_s"},
    {"submit_s": 100.0, "gpus": 2, "duration_s": 50.0, "nodes": 1, "job_id": "late_xs"},
]


@pytest.mark.parametrize("policy", POLICIES)
def test_policy_hold_holds_the_jobs_fair_gpu_would_resize_and_never_resizes(policy: str) -> None:
    # Hold evaluates each arrival like fair-gpu: both late jobs would change size (a grow), so both are held with their
    # original size until the hog ends the starvation (t=1000). The jobs that keep their size (hog, s1, s2: submitted
    # before the starvation) are not held. Nothing is resized.
    kw = {"policy": policy, "num_nodes": 2, "node_gpus": 8, "admission_base_threshold_s": 10.0}
    fair = {r.job_id: r for r in schedule(_HOLD_JOBS, admission="fair-gpu", **kw).jobs}
    assert (fair["late_s"].gpus, fair["late_xs"].gpus) == (6, 4)  # fair-gpu grows both
    result = schedule(_HOLD_JOBS, admission="hold", **kw)
    rec = {r.job_id: r for r in result.jobs}
    assert result.admission == "hold"
    assert rec["late_s"].halted and rec["late_xs"].halted
    assert not any(rec[j].halted for j in ("hog", "s1", "s2"))
    assert (rec["late_s"].gpus, rec["late_xs"].gpus) == (4, 2)  # original sizes
    assert all(r.gpus == r.orig_gpus and not r.resized for r in result.jobs)
    assert rec["late_s"].released_at_s >= 1000.0 and rec["late_s"].admission_time_s > 0
    assert result.cluster.n_halted == 2
    assert result.cluster.n_resized == 0


@pytest.mark.parametrize("policy", POLICIES)
def test_policy_hold_holds_both_a_grow_and_a_shrink(policy: str) -> None:
    # `test_mix_fair_gpu_hold_holds_the_jobs_fair_gpu_would_shrink` trace: fair-gpu shrinks 'late12' (12 -> 5) and
    # grows 'late3' (3 -> 5). Hold holds both with their original size (mix-fair-gpu-hold only holds the shrink).
    jobs = [
        {"submit_s": 0.0, "gpus": 16, "duration_s": 1000.0, "nodes": 2, "job_id": "hog"},
        {"submit_s": 1.0, "gpus": 2, "duration_s": 10.0, "nodes": 1, "job_id": "xs"},
        {"submit_s": 1.0, "gpus": 6, "duration_s": 10.0, "nodes": 1, "job_id": "m"},
        {"submit_s": 100.0, "gpus": 12, "duration_s": 100.0, "nodes": 2, "job_id": "late12"},
        {"submit_s": 100.0, "gpus": 3, "duration_s": 100.0, "nodes": 1, "job_id": "late3"},
    ]
    result = schedule(
        jobs, policy=policy, num_nodes=2, node_gpus=8, admission="hold", admission_base_threshold_s=10.0,
        admission_dominant_share=0.5, admission_max_growth_factor=2, admission_trigger_overtaken=0,
    )
    rec = {r.job_id: r for r in result.jobs}
    assert rec["late12"].halted and rec["late3"].halted
    assert (rec["late12"].gpus, rec["late12"].runtime_s) == (12, 100.0)
    assert (rec["late3"].gpus, rec["late3"].runtime_s) == (3, 100.0)
    assert all(r.gpus == r.orig_gpus and not r.resized for r in result.jobs)
    assert (result.cluster.n_resized, result.cluster.n_halted) == (0, 2)


def test_policy_hold_dormant_below_threshold_changes_nothing() -> None:
    kw = {"policy": "consolidated-fcfs", "num_nodes": 2, "node_gpus": 8}
    base = schedule(_starvation_jobs(), **kw)
    on = schedule(_starvation_jobs(), admission="hold", admission_base_threshold_s=1e9, **kw)
    assert _key(base) == _key(on)


@pytest.mark.parametrize("policy", POLICIES)
def test_mix_fair_gpu_hold_holds_the_jobs_fair_gpu_would_shrink(policy: str) -> None:
    # Same starvation as `_starvation_jobs`: fair-gpu shrinks 'late12' (12 -> 5 GPUs) and grows 'late3' (3 -> 5).
    # Mix Fair-GPU Hold grows 'late3' the same way, but holds 'late12' with its original 12 GPUs until the hog
    # (t=1000) ends the starvation, instead of shrinking it.
    jobs = [
        {"submit_s": 0.0, "gpus": 16, "duration_s": 1000.0, "nodes": 2, "job_id": "hog"},
        {"submit_s": 1.0, "gpus": 2, "duration_s": 10.0, "nodes": 1, "job_id": "xs"},
        {"submit_s": 1.0, "gpus": 6, "duration_s": 10.0, "nodes": 1, "job_id": "m"},
        {"submit_s": 100.0, "gpus": 12, "duration_s": 100.0, "nodes": 2, "job_id": "late12"},
        {"submit_s": 100.0, "gpus": 3, "duration_s": 100.0, "nodes": 1, "job_id": "late3"},
    ]
    kw = {
        "policy": policy, "num_nodes": 2, "node_gpus": 8, "admission_base_threshold_s": 10.0,
        "admission_dominant_share": 0.5, "admission_max_growth_factor": 2, "admission_trigger_overtaken": 0,
    }
    fair = {r.job_id: r for r in schedule(jobs, admission="fair-gpu", **kw).jobs}
    assert (fair["late12"].gpus, fair["late3"].gpus) == (5, 5)  # the scenario shrinks one job

    result = schedule(jobs, admission="mix-fair-gpu-hold", **kw)
    rec = {r.job_id: r for r in result.jobs}
    assert result.admission == "mix-fair-gpu-hold"
    assert rec["late12"].halted and not rec["late12"].resized
    assert (rec["late12"].gpus, rec["late12"].runtime_s) == (12, 100.0)  # original config
    assert rec["late12"].halted_at_s == 100.0 and rec["late12"].released_at_s >= 1000.0
    assert rec["late12"].admission_time_s > 0
    assert rec["late3"].resized and not rec["late3"].halted and rec["late3"].gpus == 5  # grown as in fair-gpu
    assert (result.cluster.n_resized, result.cluster.n_halted) == (1, 1)
    assert not any(r.gpus < r.orig_gpus for r in result.jobs)  # never shrunk


def test_mix_fair_gpu_hold_dormant_below_threshold_changes_nothing() -> None:
    kw = {"policy": "consolidated-fcfs", "num_nodes": 2, "node_gpus": 8}
    base = schedule(_starvation_jobs(), **kw)
    on = schedule(_starvation_jobs(), admission="mix-fair-gpu-hold", admission_base_threshold_s=1e9, **kw)
    assert _key(base) == _key(on)


@pytest.mark.parametrize("policy", POLICIES)
def test_custom_categories_change_the_decision(policy: str) -> None:
    # With {A: 1, B: 3, C: 9} the 4-GPU job is in B. Pending XS(2) -> A, M(6) -> B; hog (16) -> C has
    # weight 0. x=[4,12]; 2 GPUs (A) -> [8,12] 0.962 beats 1 GPU (A, 0.9) and any B size (<= 0.71).
    result = schedule(
        _starvation_jobs(), policy=policy, num_nodes=2, node_gpus=8, admission="fair-gpu",
        admission_base_threshold_s=10.0, admission_categories={"A": 1, "B": 3, "C": 9},
    )
    late = next(r for r in result.jobs if r.job_id == "late")
    assert (late.orig_category, late.category, late.gpus) == ("B", "B", 5)


@pytest.mark.parametrize("policy", POLICIES)
def test_gpu_time_is_conserved_and_bounds_hold_on_a_busier_trace(policy: str) -> None:
    jobs = [{"submit_s": 0.0, "gpus": 16, "duration_s": 1000.0, "nodes": 2, "job_id": "hog"}]
    sizes = [1, 2, 3, 5, 6, 9, 12, 4, 7, 2, 10, 3]
    jobs += [
        {"submit_s": 1.0 + 10 * i, "gpus": g, "duration_s": 60.0 + i, "nodes": 1, "job_id": f"j{i}"}
        for i, g in enumerate(sizes)
    ]
    result = schedule(
        jobs, policy=policy, num_nodes=2, node_gpus=8, admission="fair-gpu", admission_base_threshold_s=10.0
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
        admission="fair-gpu", admission_base_threshold_s=10.0,
    )
    assert all(r.gpus <= 16 for r in result.jobs)
    assert not result.dropped


def test_invalid_admission_rejected() -> None:
    with pytest.raises(ValueError, match="admission must be one of"):
        schedule([(0, 1, 1)], num_nodes=1, node_gpus=1, admission="nope")


def _min_gpus_jobs(min_gpus) -> list[dict]:
    jobs = _starvation_jobs()
    jobs[-1]["gpus"] = 8  # 8-GPU job that shrinks to 5 under starvation
    jobs[-1]["min_gpus"] = min_gpus  # only the 'late' job carries a floor
    return jobs


@pytest.mark.parametrize("policy", POLICIES)
def test_min_gpus_column_is_a_floor_in_every_policy(policy: str) -> None:
    # In the starvation scenario 'late' (8 GPUs) shrinks to 5 without a floor. With min_gpus=6 the
    # candidates are 6..16: it shrinks only to 6, and its duration becomes 100 s * 8/6.
    result = schedule(
        _min_gpus_jobs(6), policy=policy, num_nodes=2, node_gpus=8, admission="fair-gpu",
        admission_base_threshold_s=10.0,
    )
    late = next(r for r in result.jobs if r.job_id == "late")
    assert (late.orig_gpus, late.gpus, late.resized) == (8, 6, True)
    assert late.runtime_s == pytest.approx(800 / 6, abs=0.5)  # rounded to whole seconds


@pytest.mark.parametrize("min_gpus", [None, float("nan"), ""])
def test_blank_min_gpus_means_no_oom_check(min_gpus) -> None:
    result = schedule(
        _min_gpus_jobs(min_gpus), policy="consolidated-backfill", num_nodes=2, node_gpus=8,
        admission="fair-gpu", admission_base_threshold_s=10.0,
    )
    assert next(r for r in result.jobs if r.job_id == "late").gpus == 5


def test_invalid_min_gpus_rejected() -> None:
    with pytest.raises(ValueError, match="min_gpus must be >= 1"):
        schedule(_min_gpus_jobs(0), num_nodes=2, node_gpus=8, admission="fair-gpu")


def test_invalid_categories_rejected_by_schedule() -> None:
    with pytest.raises(ValueError, match="must start at 1"):
        schedule(
            [(0, 1, 1)], num_nodes=1, node_gpus=1, admission="fair-gpu", admission_categories={"S": 4}
        )


# ---------------------------------------------------------------- one policy per VC (vc_queues)

_VC_QUOTAS = {"vc_a": 1000, "vc_b": 1000}  # loose: the quotas never bind, only the per-VC queues matter


@pytest.mark.parametrize("policy", POLICIES)
def test_vc_queues_resize_is_recorded_and_only_the_starved_vc_is_resized(policy: str) -> None:
    """Same starvation as :func:`_starvation_jobs`, all in vc_a (so it alone is starved); a 4-GPU job of vc_b, whose
    queue is empty, arrives with it. With one policy per VC, vc_a's 'late' job becomes 5 GPUs / 80 s and the result
    records it (the per-VC copies write into the parent's records); vc_b's job is left as it was."""
    jobs = [{**job, "vc": "vc_a"} for job in _starvation_jobs()]
    jobs.append({"submit_s": 100.0, "gpus": 4, "duration_s": 100.0, "nodes": 1, "job_id": "other", "vc": "vc_b"})
    result = schedule(
        jobs, policy=policy, num_nodes=2, node_gpus=8, admission="fair-gpu", admission_base_threshold_s=10.0,
        vc_quotas=_VC_QUOTAS, vc_queues=True,
    )
    rec = {r.job_id: r for r in result.jobs}
    assert [j for j, r in rec.items() if r.resized] == ["late"]
    late = rec["late"]
    assert (late.orig_gpus, late.gpus) == (4, 5)
    assert (late.orig_duration_s, late.runtime_s) == (100.0, 80.0)  # the duration the engine ran, not the original
    assert late.end_s - late.start_s == pytest.approx(80.0)
    assert late.jain_index > 0 and late.queue_job_gpus  # the other per-job records come through as well
    assert (rec["other"].orig_gpus, rec["other"].gpus, rec["other"].runtime_s) == (4, 4, 100.0)
    assert result.cluster.n_resized == 1


@pytest.mark.parametrize("policy", POLICIES)
def test_vc_queues_hold_is_recorded_and_only_the_starved_vc_holds(policy: str) -> None:
    """Same trace as :func:`test_policy_hold_holds_the_jobs_fair_gpu_would_resize_and_never_resizes` in vc_a, plus a
    2-GPU (XS) job of vc_b arriving with it. vc_a is starved: its late jobs are held until the hog ends, and the
    result records the hold and the time held. vc_b is not starved, so its job is not held."""
    jobs = [{**job, "vc": "vc_a"} for job in _HOLD_JOBS]
    jobs.append({"submit_s": 100.0, "gpus": 2, "duration_s": 50.0, "nodes": 1, "job_id": "other_xs", "vc": "vc_b"})
    result = schedule(
        jobs, policy=policy, num_nodes=2, node_gpus=8, admission="hold", admission_base_threshold_s=10.0,
        vc_quotas=_VC_QUOTAS, vc_queues=True,
    )
    rec = {r.job_id: r for r in result.jobs}
    assert sorted(j for j, r in rec.items() if r.halted) == ["late_s", "late_xs"]
    held = rec["late_xs"]
    assert held.admission_time_s > 0  # held back from the queue until the hog ended the starvation
    assert held.halted_by == "S"
    assert held.released_at_s > held.halted_at_s == 100.0
    assert rec["other_xs"].admission_time_s == 0
    assert result.cluster.n_halted == 2


def test_for_queue_copies_share_the_per_job_records_but_not_the_starvation_state() -> None:
    parent = AdmissionPolicyFairGPU(cluster_capacity_gpus=16)
    copy_a, copy_b = parent.for_queue("vc_a"), parent.for_queue("vc_b")
    assert copy_a.resizes is parent.resizes is copy_b.resizes
    assert copy_a.jain_index is parent.jain_index and copy_a.best_gpus is parent.best_gpus
    assert copy_a.weights is not parent.weights and copy_a._request_memo is not parent._request_memo
    copy_a.policy_action_enabled = True
    assert not parent.policy_action_enabled and not copy_b.policy_action_enabled


def test_for_queue_hold_copies_share_halted_records_and_keep_their_own_halted_queue() -> None:
    parent = AdmissionPolicyHold()
    copy = parent.for_queue("vc_a")
    assert copy.halted_indices is parent.halted_indices and copy.halted_at_s is parent.halted_at_s
    assert copy.halted_by is parent.halted_by and copy.released_at_s is parent.released_at_s
    assert copy.halted_queue is not parent.halted_queue


def test_for_queue_mix_copies_share_both_the_resize_and_the_halt_records() -> None:
    from kavier.sdk.cluster.core.admission import AdmissionPolicyMixFairGPUHold

    parent = AdmissionPolicyMixFairGPUHold(cluster_capacity_gpus=16)
    copy = parent.for_queue("vc_a")
    assert copy.resizes is parent.resizes and copy.halted_indices is parent.halted_indices
    assert copy.halted_queue is not parent.halted_queue


# ---------------------------------------------------------------- CLI + YAML config

_JOBS_CSV = (
    "job_id,submit_s,gpus,duration_s,nodes\n"
    "hog,0,16,1000,2\n"
    "m,1,6,10,1\n"
    "late,100,4,100,1\n"
)
_COMMON = ["--policy", "consolidated-backfill", "--num-nodes", "2", "--node-gpus", "8",
           "--admission-trigger-overtaken", "0"]  # tiny scenarios cannot overtake the default 5 jobs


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
        ["--jobs", str(jobs), *_COMMON, "--admission-policy", "fair-gpu", "--admission-base-threshold-s", "10",
         "--out", str(out)]
    )
    assert proc.returncode == 0, proc.stderr
    summary = json.loads(proc.stdout[proc.stdout.index("{") :])
    assert (summary["admission"], summary["n_resized"]) == ("fair-gpu", 1)
    assert "n_resized_details" not in summary
    (detail,) = json.loads((tmp_path / "on-summary-fair-gpu-details.json").read_text())
    policy = detail["admission_policy"]
    assert detail["job_id"] == "late"
    assert (detail["resources"]["category"], policy["resources"]["new_category"]) == ("S", "S")
    assert (detail["resources"]["gpus"], policy["resources"]["new_gpus"]) == (4, 6)
    assert policy["resize"] == "up"
    assert (detail["resources"]["nodes"], policy["resources"]["new_nodes"]) == (1, 1)
    assert "new_throughput" not in policy["resources"]  # no recommender service: no throughput
    assert list(detail)[:2] == ["job_id", "training"]
    assert "output" not in detail
    assert (detail["duration"]["duration_s"], policy["duration"]["new_duration_s"]) == (100.0, pytest.approx(400 / 6, abs=0.5))
    assert "submit_s" not in detail and "start_s" not in detail
    weights = policy["jain"]["jain_weights"]  # category -> weight, only categories with weight > 0
    assert weights and all(w > 0 for w in weights.values())
    assert "target_gpu" not in policy and "target_nodes" not in policy and "admission_time_s" not in policy
    assert policy["capped_reason"] in ("min_gpus", "growth_limit", "none")
    assert sum(weights.values()) == pytest.approx(1.0, abs=0.02)  # weights are rounded to 2 decimals
    assert 0.0 < policy["jain"]["jain_index_before"] <= 1.0
    assert policy["jain"]["jain_index"] >= policy["jain"]["jain_index_before"]  # the policy only resizes to the best index
    assert list(policy["jain"]) == ["jain_index_before", "jain_index", "jain_weights"] and list(policy)[-1] == "jain"
    assert "jain_weights" not in detail and "jain_index" not in detail
    queue_gpus = detail["queue_state_before_admission"]["job_gpus_wait_overtaken_by"]  # (job_id, GPUs, wait until admission, jobs overtaken) of the queued jobs, without this job
    assert len(queue_gpus) == 1 and queue_gpus[0][0] == "m" and queue_gpus[0][1] == 6 and queue_gpus[0][2] >= 0
    assert len(queue_gpus[0]) == 4 and queue_gpus[0][3] >= 0  # (job_id, GPUs, wait, jobs overtaken)
    # every float in the entry (including the nested weights) is rounded to 2 decimals
    for value in [*detail.values(), *policy["jain"]["jain_weights"].values()]:
        if isinstance(value, float):
            assert value == round(value, 2)
    perf = detail["job_performance"]
    assert set(perf) == {"wait_s", "queue_time_s", "total_wait_s", "queue_wait_behind_jobs_s", "queue_wait_gpus_s"}
    assert perf["queue_wait_behind_jobs_s"] + perf["queue_wait_gpus_s"] == pytest.approx(perf["queue_time_s"])
    assert detail["queue_state_before_admission"]["length"] == len(queue_gpus)
    rows = _rows(out)
    late = rows["late"]
    assert (late["resized"], late["orig_gpus"], late["new_gpus"]) == ("True", "4", "6")
    assert float(late["orig_duration_s"]) == 100.0 and float(late["new_duration_s"]) == pytest.approx(400 / 6, abs=0.5)
    assert (late["orig_category"], late["new_category"]) == ("S", "S")
    assert late["gpus"] == "6" and float(late["runtime_s"]) == pytest.approx(400 / 6, abs=0.5)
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
        "admission_policy: fair-gpu\n"
        "admission_base_threshold_s: 10\n"
        "admission_categories:\n  A: 1\n  B: 3\n  C: 9\n"
    )
    proc = _run_cli(["--jobs", str(jobs), *_COMMON, "--config", str(config), "--out", str(out)])
    assert proc.returncode == 0, proc.stderr
    late = _rows(out)["late"]
    assert (late["orig_category"], late["new_category"], late["new_gpus"]) == ("B", "B", "6")


def test_cli_categories_from_separate_yaml_file(tmp_path: Path) -> None:
    jobs, out, cats = _jobs_file(tmp_path), tmp_path / "file.csv", tmp_path / "cats.yaml"
    cats.write_text("A: 1\nB: 3\nC: 9\n")
    proc = _run_cli(
        ["--jobs", str(jobs), *_COMMON, "--admission-policy", "fair-gpu", "--admission-base-threshold-s", "10",
         "--admission-categories", str(cats), "--out", str(out)]
    )
    assert proc.returncode == 0, proc.stderr
    assert _rows(out)["late"]["new_category"] == "B"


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
        ["--jobs", str(jobs), *_COMMON, "--admission-policy", "fair-gpu", "--admission-base-threshold-s", "10",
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
        ["--jobs", str(jobs), *_COMMON, "--admission-policy", "hold", "--admission-base-threshold-s", "10",
         "--out", str(out)]
    )
    assert proc.returncode == 0, proc.stderr
    summary = json.loads(proc.stdout[proc.stdout.index("{") :])
    assert summary["admission"] == "hold"
    assert summary["n_halted"] == 2  # both late jobs would be resized by fair-gpu: held, never resized
    rows = _rows(out)
    assert rows["late_xs"]["halted"] == "True"
    assert rows["late_s"]["halted"] == "True"
    assert rows["late_s"]["gpus"] == "4"


def test_cli_rejects_bad_categories_and_policy(tmp_path: Path) -> None:
    jobs, cats = _jobs_file(tmp_path), tmp_path / "bad.yaml"
    cats.write_text("A: 2\nB: 8\n")  # the first category must start at 1
    base = ["--jobs", str(jobs), *_COMMON, "--admission-policy", "fair-gpu"]
    bad = _run_cli([*base, "--admission-categories", str(cats)])
    assert bad.returncode == 2 and "must start at 1" in bad.stderr
    missing = _run_cli([*base, "--admission-categories", str(tmp_path / "nope.yaml")])
    assert missing.returncode == 2 and "not found" in missing.stderr
    assert _run_cli(["--jobs", str(jobs), *_COMMON, "--admission-policy", "bogus"]).returncode == 2

# ---------------------------------------------------------------- recommendation service integration helpers


def _admit_job0(policy: AdmissionPolicyFairGPU) -> tuple[int, float]:
    return policy.admit(1.0, 0, 20, 100.0, [(8, 0.0)], [12, 20], _anything)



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

    policy = _on([1 / 3, 1 / 3, 1 / 3])
    policy.cluster_capacity_gpus = 64
    policy.service_recommend_fn = mock_recommend
    policy.job_specs = {0: _valid_job_spec("j0", 20, 1, 100.0)}

    assert _admit_job0(policy) == (4, 321.0)
    assert len(calls) == 1
    req = calls[0]
    assert req.job_id == "j0"
    assert req.orig_gpus == 20
    assert req.target_gpus == 8  # the policy's constrained choice (best) is passed as the size to estimate
    assert policy.recommendation_used == {0}
    assert policy.recommendation_source[0] == "service"
    assert policy.recommendation_linear_estimates[0] == 500.0


def test_service_recommendation_none_skips_resize() -> None:
    calls = []

    def mock_recommend(req):
        calls.append(req)
        return None

    policy = _on([1 / 3, 1 / 3, 1 / 3])
    policy.cluster_capacity_gpus = 64
    policy.service_recommend_fn = mock_recommend
    policy.job_specs = {0: _valid_job_spec("j0", 20, 1, 100.0)}

    # No recommendation from the service: job is left unchanged
    assert _admit_job0(policy) == (20, 100.0)
    assert len(calls) == 1
    assert policy.resizes == {}
    assert policy.resize_skipped == {0}
    assert policy.recommendation_source[0] == "fallback"
    assert policy.recommendation_fallback_reason[0] == "no-recommendation"


class _SizingClient:
    """A recommendation client without HTTP: /recommend answers ``best`` (None: no valid size), /duration a duration."""

    def __init__(self, best: object | None) -> None:
        self.best = best
        self.last_fallback_reason: str | None = None
        self.duration_requests: list = []

    def best_candidate(self, request: object) -> object | None:
        self.last_fallback_reason = None if self.best is not None else "no-valid-size"
        return self.best

    def recommend(self, request):  # noqa: ANN001, ANN201
        from kavier.sdk.cluster.core.recommender import Recommendation as ServiceRecommendation

        self.duration_requests.append(request)
        return ServiceRecommendation(gpus=request.target_gpus, nodes=1, duration_s=321.0)


def _policy_with_sizing_client(client: _SizingClient) -> AdmissionPolicyFairGPU:
    policy = _on([1 / 3, 1 / 3, 1 / 3])
    policy.cluster_capacity_gpus = 64
    policy.service_recommend_fn = client.recommend
    policy.job_specs = {0: _valid_job_spec("j0", 20, 1, 100.0)}
    return policy


@pytest.mark.parametrize(
    ("throughput", "orig_throughput", "sent"),
    [
        (12.5, 40.0, 40.0),  # both known: both go to /duration
        (12.5, None, None),  # the original's is unknown: /duration looks it up
        (None, 40.0, None),  # the new size's is unknown: /duration looks up both, so they come from the same values
    ],
)
def test_duration_request_carries_the_original_throughput_from_the_same_recommend_answer(
    throughput: float | None, orig_throughput: float | None, sent: float | None
) -> None:
    from kavier.sdk.cluster.core.recommender import BestCandidate

    client = _SizingClient(BestCandidate(4, 1, throughput, 0.9, 0.0, orig_throughput=orig_throughput))
    policy = _policy_with_sizing_client(client)
    assert _admit_job0(policy) == (4, 321.0)
    (request,) = client.duration_requests
    assert (request.target_gpus, request.new_throughput, request.orig_throughput) == (4, throughput, sent)


def test_no_valid_size_from_recommend_keeps_the_job_and_records_the_skip() -> None:
    from kavier.sdk.cluster.core.recommender import BestCandidate

    # The service checks the sizes (e.g. against the job's minimum GPUs) and finds none valid: the job keeps its 20 GPUs
    # instead of the fairest size, and /duration is never asked.
    client = _SizingClient(None)
    policy = _policy_with_sizing_client(client)
    assert _admit_job0(policy) == (20, 100.0)
    assert client.duration_requests == []
    assert policy.resizes == {}
    assert policy.resize_skipped == {0}
    assert policy.recommendation_source[0] == "fallback"
    assert policy.recommendation_fallback_reason[0] == "no-valid-size"
    assert [queued[1] for queued in policy.queue_job_gpus[0]] == [8]  # the queue is recorded for the details JSON
    # The next sizing of the job starts clean: with an answer it is resized as usual
    client.best = BestCandidate(4, 1, 12.5, 0.9, 0.0)
    assert _admit_job0(policy) == (4, 321.0)
    assert policy.resize_skipped == set() and 0 not in policy.recommendation_fallback_reason


def test_hold_does_not_hold_a_job_the_service_has_no_size_for() -> None:
    client = _SizingClient(None)
    policy = AdmissionPolicyHold(
        base_threshold_s=10.0, categories=SML, cluster_capacity_gpus=64, service_recommend_fn=client.recommend
    )
    policy.job_specs = {0: _valid_job_spec("j0", 20, 1, 100.0)}
    policy.policy_action_enabled = True
    policy.weights = [1 / 3, 1 / 3, 1 / 3]
    policy._queue_at_check = [(8, 0.0)]
    assert policy.should_halt(0, 20) is False
    assert client.duration_requests == []


def _hold_policy_with_service(answer_gpus: int | None, calls: list) -> AdmissionPolicyHold:
    from kavier.sdk.cluster.core.recommender import Recommendation as ServiceRecommendation

    def mock_recommend(req):
        calls.append(req)
        return None if answer_gpus is None else ServiceRecommendation(gpus=answer_gpus, nodes=1, duration_s=321.0)

    policy = AdmissionPolicyHold(base_threshold_s=10.0, categories=SML, cluster_capacity_gpus=64, service_recommend_fn=mock_recommend)
    policy.job_specs = {0: _valid_job_spec("j0", 20, 1, 100.0)}
    policy.policy_action_enabled = True
    policy.weights = [1 / 3, 1 / 3, 1 / 3]
    policy._queue_at_check = [(8, 0.0)]  # as in `_admit_job0`: the policy's own choice for the 20-GPU job is 8, so it asks the service
    return policy


@pytest.mark.parametrize(("answer", "held"), [(4, True), (32, True), (20, False), (None, False)])
def test_hold_asks_the_recommender_and_holds_a_job_whose_size_would_change(answer: int | None, held: bool) -> None:
    # The service's answer decides: a smaller (4) or a larger (32) size than the 20 GPUs asked holds the job, the same
    # size (20) or no answer (fair-gpu would skip the resize) lets it in. The job is never resized.
    calls: list = []
    policy = _hold_policy_with_service(answer, calls)
    assert policy.should_halt(0, 20) is held
    assert len(calls) == 1 and calls[0].orig_gpus == 20
    assert policy.admit(1.0, 0, 20, 100.0, [(8, 0.0)], [12], _anything) == (20, 100.0)
    assert policy.resizes == {}


@pytest.mark.parametrize(("answer", "held"), [(4, True), (32, False)])
def test_mix_fair_gpu_hold_holds_only_the_recommenders_shrink(answer: int, held: bool) -> None:
    from kavier.sdk.cluster.core.admission import AdmissionPolicyMixFairGPUHold

    calls: list = []
    policy = _hold_policy_with_service(answer, calls)
    mix = AdmissionPolicyMixFairGPUHold(
        base_threshold_s=10.0, categories=SML, cluster_capacity_gpus=64, service_recommend_fn=policy.service_recommend_fn
    )
    mix.job_specs, mix.policy_action_enabled, mix.weights = policy.job_specs, True, policy.weights
    mix._queue_at_check = policy._queue_at_check
    assert mix.should_halt(0, 20) is held



def test_memoization_same_request_calls_once() -> None:
    from kavier.sdk.cluster.core.recommender import Recommendation as ServiceRecommendation

    calls = []

    def mock_recommend(req):
        calls.append(req)
        return ServiceRecommendation(gpus=4, nodes=1, duration_s=321.0)

    policy = _on([1 / 3, 1 / 3, 1 / 3])
    policy.cluster_capacity_gpus = 64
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

    policy = AdmissionPolicyFairGPU(categories=SML, cluster_capacity_gpus=64)
    policy.policy_action_enabled = True
    policy.check_starvation = lambda now, pending: None  # type: ignore[method-assign]
    policy.check_hol_blocking = lambda now, pending: None  # type: ignore[method-assign]
    policy.service_recommend_fn = mock_recommend
    policy.job_specs = {0: _valid_job_spec("j0", 4, 1, 100.0)}

    # First state: pending 8 S GPUs (share 80) -> arriving 12-GPU job shrinks to 8 (target 8)
    policy.weights = [0.1, 0.1, 0.8]
    policy.job_specs = {0: _valid_job_spec("j0", 12, 1, 100.0)}
    res1 = policy.admit(1.0, 0, 12, 100.0, [(8, 0.0)], [10], _anything)
    assert res1 == (6, 300.0)
    assert len(calls) == 1
    assert calls[0].target_gpus == 8

    # Second state: pending 24 L GPUs (share 40) -> arriving 10-GPU job grows to 24 (target 24)
    policy.weights = [0.5, 0.5, 0.6]
    policy.job_specs = {0: _valid_job_spec("j0", 10, 1, 100.0)}
    res2 = policy.admit(2.0, 0, 10, 100.0, [(24, 0.0)], [9], _anything)
    assert res2 == (16, 150.0)
    assert len(calls) == 2
    assert calls[1].target_gpus == 20 and calls[0].target_gpus == 8


def test_flip_between_up_and_down_triggers_new_request() -> None:
    from kavier.sdk.cluster.core.recommender import Recommendation as ServiceRecommendation

    calls = []

    def mock_recommend(req):
        calls.append(req)
        return ServiceRecommendation(gpus=8, nodes=1, duration_s=100.0)

    policy = AdmissionPolicyFairGPU(categories=SML, cluster_capacity_gpus=64)
    policy.policy_action_enabled = True
    policy.check_starvation = lambda now, pending: None  # type: ignore[method-assign]
    policy.check_hol_blocking = lambda now, pending: None  # type: ignore[method-assign]
    policy.service_recommend_fn = mock_recommend
    policy.job_specs = {0: _valid_job_spec("j0", 12, 1, 100.0)}

    # State 1: pending 8 S GPUs (share 80) -> shrink from 12 to 8 (down)
    policy.weights = [0.1, 0.1, 0.8]
    policy.admit(1.0, 0, 12, 100.0, [(8, 0.0)], [12, 20], _anything)
    assert len(calls) == 1
    assert (calls[0].orig_gpus, calls[0].target_gpus) == (12, 8)

    # State 2: pending 24 L GPUs (share 40) -> grow from 10 to 24 (up)
    policy.weights = [0.5, 0.5, 0.6]
    policy.job_specs = {0: _valid_job_spec("j0", 10, 1, 100.0)}
    policy.admit(2.0, 0, 10, 100.0, [(24, 0.0)], [9], _anything)
    assert len(calls) == 2
    assert calls[1].orig_gpus == 10 and calls[1].target_gpus > 10


def test_cli_recommender_url_requires_a_sizing_policy(tmp_path: Path) -> None:
    jobs = tmp_path / "jobs.csv"
    jobs.write_text("job_id,submit_s,gpus,duration_s,nodes\nj1,0,4,100,1\n")
    proc = _run_cli([
        "--jobs", str(jobs), *_COMMON, "--admission-policy", "none",
        "--admission-recommender-url", "http://127.0.0.1:8765"
    ])
    assert proc.returncode == 2 and "fair-gpu" in proc.stderr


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
    candidates: list[dict] = []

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
                candidates.append(req)
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                best = min(req["candidates"], key=lambda c: abs(c["gpus"] - 2))
                resp = {"job_id": req["job_id"], "recommended": True, "gpus": best["gpus"], "nodes": 1,
                        "throughput": 12.5, "jain_index": best["jain_index"], "throughput_gain": 1.0}
                self.wfile.write(json.dumps(resp).encode("utf-8"))
            elif self.path == "/duration":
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
            "m,1,6,10,1,m,f,100,8,5,\n"
            f"late,100,4,100,1,m,f,100,8,50,{training_time}\n"
            "small,5000,2,10,1,m,f,100,8,5,\n"  # 2 GPUs: the fewest requested by any job, so a candidate size
        )
        out = tmp_path / "out.csv"
        proc = _run_cli([
            "--jobs", str(jobs), *_COMMON, "--admission-policy", "fair-gpu", "--admission-base-threshold-s", "10",
            "--admission-recommender-url", f"http://127.0.0.1:{port}",
            "--out", str(out),
        ])
        assert proc.returncode == 0, proc.stderr
        summary = json.loads(proc.stdout[proc.stdout.index("{") :])
        assert summary["admission"] == "fair-gpu"
        assert summary["recommender"] == "service"
        assert summary["recommender_url"] == f"http://127.0.0.1:{port}"
        assert summary["recommender_requests"] == 2  # POST /recommend (size) + POST /duration (duration)
        assert summary["recommender_answered"] == 2
        assert summary["recommender_no_recommendation"] == 0

        details = json.loads((tmp_path / "out-summary-fair-gpu-details.json").read_text())
        assert len(details) == 1
        d = details[0]
        assert d["admission_policy"]["recommendation_used"] is True
        assert d["admission_policy"]["recommendation_source"] == "service"
        assert d["admission_policy"]["resources"]["new_gpus"] == 2
        assert d["admission_policy"]["resources"]["new_throughput"] == 12.5  # the service's throughput of the new size
        assert "throughput" not in d["resources"]  # the original throughput is not known to the simulator
        assert d["admission_policy"]["duration"]["new_duration_s"] == 350.0
        # What the simulator sent to the service: training_time_seconds next to train_runtime and duration_s
        assert len(candidates) >= 1  # the service chose the size among the candidates
        assert all(set(c) == {"gpus", "jain_index"} for c in candidates[0]["candidates"])
        assert len(received) == 1
        assert received[0]["new_throughput"] == 12.5  # the throughput of the chosen size goes on to /duration
        assert received[0]["output"] == {
            "train_runtime": 50.0,
            "duration_s": 100.0,
            "training_time_seconds": expected_output_value,
        }
        assert d["admission_policy"]["duration"]["new_train_runtime"] == 175.0  # 50 * 350 / 100
        assert d["admission_policy"]["duration"]["new_training_time_seconds"] == expected_new_training_time
        assert d["duration"] == {"train_runtime": 50.0, "duration_s": 100.0, "training_time_seconds": expected_output_value}
        assert d["estimations_linear"]["est_duration_linear_s"] == 200.0
    finally:
        server.shutdown()
        server.server_close()


def test_cli_sends_selection_rule_fraction_and_scheduling_policy(tmp_path: Path) -> None:
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    bodies: dict[str, dict] = {}

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, *args): pass
        def _reply(self, payload):
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(payload).encode("utf-8"))
        def do_GET(self):
            self._reply({"status": "ok"})
        def do_POST(self):
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            bodies[self.path] = req
            if self.path == "/recommend":
                best = min(req["candidates"], key=lambda c: abs(c["gpus"] - 2))
                self._reply({"job_id": req["job_id"], "recommended": True, "gpus": best["gpus"], "nodes": 1,
                             "throughput": 12.5, "jain_index": best["jain_index"], "throughput_gain": 1.0})
            else:
                self._reply({"job_id": req["job_id"], "recommended": True, "gpus": 2, "nodes": 1,
                             "est_duration_s": 350.0, "est_duration_linear_s": 200.0})

    server = HTTPServer(("127.0.0.1", 0), _Handler)
    url = f"http://127.0.0.1:{server.server_address[1]}"
    threading.Thread(target=server.serve_forever, daemon=True).start()
    jobs = tmp_path / "jobs.csv"
    jobs.write_text(
        "job_id,submit_s,gpus,duration_s,nodes,metadata.model_name,metadata.method,metadata.tokens_per_sample,metadata.batch_size,metadata.train_runtime\n"
        "hog,0,16,1000,2,m,f,100,8,500\n"
        "m,1,6,10,1,m,f,100,8,5\n"
        "late,100,4,100,1,m,f,100,8,50\n"
        "small,5000,2,10,1,m,f,100,8,5\n"  # 2 GPUs: the fewest requested by any job, so a candidate size
    )
    try:
        proc = _run_cli([
            "--jobs", str(jobs), *_COMMON, "--admission-policy", "fair-gpu", "--admission-base-threshold-s", "10",
            "--admission-recommender-url", url,
            "--admission-selection-rule", "pick_most_efficient_among_fairest",
            "--admission-min-efficiency-ratio", "0.2",
            "--out", str(tmp_path / "out.csv"),
        ])
        assert proc.returncode == 0, proc.stderr
        assert bodies["/recommend"]["selection_rule"] == "pick_most_efficient_among_fairest"
        assert bodies["/recommend"]["min_efficiency_ratio"] == 0.2
        assert bodies["/recommend"]["scheduling_policy"] == "backfill"  # _COMMON uses consolidated-backfill
        assert bodies["/duration"]["scheduling_policy"] == "backfill"
        assert "selection_rule" not in bodies["/duration"]
    finally:
        server.shutdown()
        server.server_close()


def test_cli_recommender_flags_are_forwarded_as_a_list(tmp_path: Path) -> None:
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    bodies: dict[str, dict] = {}

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, *args): pass
        def _reply(self, body):
            data = json.dumps(body).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        def do_GET(self):
            self._reply({"status": "ok"})
        def do_POST(self):
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            bodies[self.path] = req
            if self.path == "/recommend":
                best = min(req["candidates"], key=lambda c: abs(c["gpus"] - 2))
                self._reply({"job_id": req["job_id"], "recommended": True, "gpus": best["gpus"], "nodes": 1,
                             "throughput": 12.5, "jain_index": best["jain_index"], "throughput_gain": 1.0})
            else:
                self._reply({"job_id": req["job_id"], "recommended": True, "gpus": 2, "nodes": 1,
                             "est_duration_s": 350.0, "est_duration_linear_s": 200.0})

    server = HTTPServer(("127.0.0.1", 0), _Handler)
    url = f"http://127.0.0.1:{server.server_address[1]}"
    threading.Thread(target=server.serve_forever, daemon=True).start()
    jobs = tmp_path / "jobs.csv"
    jobs.write_text(
        "job_id,submit_s,gpus,duration_s,nodes,metadata.model_name,metadata.method,metadata.tokens_per_sample,metadata.batch_size,metadata.train_runtime\n"
        "hog,0,16,1000,2,m,f,100,8,500\n"
        "m,1,6,10,1,m,f,100,8,5\n"
        "late,100,4,100,1,m,f,100,8,50\n"
        "small,5000,2,10,1,m,f,100,8,5\n"  # 2 GPUs: the fewest requested by any job, so a candidate size
    )
    try:
        proc = _run_cli([
            "--jobs", str(jobs), *_COMMON, "--admission-policy", "fair-gpu", "--admission-base-threshold-s", "10",
            "--admission-recommender-url", url,
            "--admission-recommender-flags", "--max-shrink-slowdown 1.5 --x 'a b'",  # split like a shell command line
            "--out", str(tmp_path / "out.csv"),
        ])
        assert proc.returncode == 0, proc.stderr
        assert bodies["/recommend"]["flags"] == ["--max-shrink-slowdown", "1.5", "--x", "a b"]
        assert "flags" not in bodies["/duration"]
    finally:
        server.shutdown()
        server.server_close()


def test_cli_recommender_flags_need_the_recommender_url(tmp_path: Path) -> None:
    jobs = tmp_path / "jobs.csv"
    jobs.write_text("job_id,submit_s,gpus,duration_s,nodes\na,0,1,10,1\n")
    proc = _run_cli(["--jobs", str(jobs), *_COMMON, "--admission-recommender-flags", "--max-shrink-slowdown 1.5"])
    assert proc.returncode != 0
    assert "need --admission-recommender-url" in proc.stderr


def test_cli_selection_rule_needs_the_recommender_url(tmp_path: Path) -> None:
    jobs = tmp_path / "jobs.csv"
    jobs.write_text("job_id,submit_s,gpus,duration_s,nodes\na,0,1,10,1\n")
    proc = _run_cli(["--jobs", str(jobs), *_COMMON, "--admission-selection-rule", "pick_progressive_filling"])
    assert proc.returncode != 0
    assert "need --admission-recommender-url" in proc.stderr


@pytest.mark.parametrize(
    ("recommend_answer", "on_error", "reason"),
    [
        (None, "fallback", "service-error"),  # POST /recommend fails (HTTP 500)
        ({"recommended": False}, "fail", "no-valid-size"),  # POST /recommend has no valid size for the job
    ],
)
def test_cli_with_recommender_service_fallback(
    tmp_path: Path, recommend_answer: dict | None, on_error: str, reason: str
) -> None:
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
            if self.path == "/recommend" and recommend_answer is not None:
                req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"job_id": req["job_id"], **recommend_answer}).encode("utf-8"))
            elif self.path in ("/recommend", "/duration"):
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
            "m,1,6,10,1,m,f,100,8,5\n"
            "late,100,4,100,1,m,f,100,8,50\n"
        )
        out = tmp_path / "out.csv"
        proc = _run_cli([
            "--jobs", str(jobs), *_COMMON, "--admission-policy", "fair-gpu", "--admission-base-threshold-s", "10",
            "--admission-recommender-url", f"http://127.0.0.1:{port}",
            "--admission-recommender-on-error", on_error,
            "--out", str(out),
        ])
        assert proc.returncode == 0, proc.stderr
        summary = json.loads(proc.stdout[proc.stdout.index("{") :])
        assert summary["admission"] == "fair-gpu"
        assert summary["recommender"] == "service"
        # Only POST /recommend: with no size from it, the job keeps its size and /duration is never asked
        assert summary["recommender_requests"] == 1
        assert summary["recommender_answered"] == 0
        assert summary["recommender_fallbacks"]["service-error"] == (1 if recommend_answer is None else 0)
        assert summary["recommender_no_recommendation"] == (0 if recommend_answer is None else 1)

        assert summary["n_resized"] == 0
        assert _rows(out)["late"]["gpus"] == "4"  # the job runs with the size it asked for

        details = json.loads((tmp_path / "out-summary-fair-gpu-details.json").read_text())
        assert len(details) == 1
        d = details[0]
        assert d["job_id"] == "late" and d["resources"]["gpus"] == 4
        assert "recommendation_used" not in d["admission_policy"]
        assert d["admission_policy"]["recommendation_source"] == "fallback"
        assert d["admission_policy"]["recommendation_fallback_reason"] == reason
        # Service had no size: job is skipped (kept unchanged), no new_* fields
        assert d["admission_policy"]["skipped"] is True
        assert "new_gpus" not in d["admission_policy"]
        assert "new_duration_s" not in d["admission_policy"]
    finally:
        server.shutdown()
        server.server_close()


def test_count_overtaken_counts_newer_jobs_started_ahead() -> None:
    from kavier.sdk.cluster.core.engine import _count_overtaken

    pending = [(10, 0.0), (11, 1.0), (12, 2.0), (13, 3.0)]  # rows start with the job idx, queue order = age
    counts: dict[int, int] = {}
    _count_overtaken(counts, pending, admitted=[2, 3])  # the two newest start; 10 and 11 are overtaken twice
    assert counts == {10: 2, 11: 2}
    _count_overtaken(counts, [(10, 0.0), (11, 1.0)], admitted=[1])  # 11 starts later: 10 is overtaken once more
    assert counts == {10: 3, 11: 2}
    _count_overtaken(counts, [(10, 0.0)], admitted=[])  # nothing started: unchanged
    assert counts == {10: 3, 11: 2}

def test_hol_blocked_per_category_computes_queue_depth_behind() -> None:
    from kavier.sdk.cluster.core.admission.base import BaseAdmission

    admission = BaseAdmission()
    # pending: (gpus, submit_s)
    # index 0: 32 GPUs (L), 4 jobs behind it
    # index 1: 4 GPUs (S), 3 jobs behind it
    # index 2: 4 GPUs (S), 2 jobs behind it
    # index 3: 2 GPUs (XS), 1 job behind it
    # index 4: 2 GPUs (XS), 0 jobs behind it
    pending = [(32, 0.0), (4, 1.0), (4, 2.0), (2, 3.0), (2, 4.0)]
    blocked = admission._hol_blocked_per_category(pending)
    # categories: XS(0), S(1), M(2), L(3), XL(4)
    # XS: [1.0, 0.0] -> p90 is 1.0
    # S: [3.0, 2.0] -> p90 is 3.0
    # M: [] -> 0.0
    # L: [4.0] -> p90 is 4.0
    # XL: [] -> 0.0
    assert blocked[admission.categories.index(32)] == 4.0
    assert blocked[admission.categories.index(4)] == 3.0
    assert blocked[admission.categories.index(2)] == 1.0
    assert blocked[admission.categories.index(12)] == 0.0


def test_fcfs_starvation_with_trigger_hol_blocked_jobs() -> None:
    from kavier.sdk.cluster.core.admission.base import BaseAdmission

    # Category S (4 GPUs, upper bound 8, threshold_s = 10 * 8 = 80s)
    # When now=200, submit=0: wait=200 > 80.
    pending_few = [(4, 0.0), (2, 10.0)]  # only 1 job behind S
    pending_many = [(4, 0.0), (2, 1.0), (2, 2.0), (2, 3.0), (2, 4.0)]  # 4 jobs behind S

    # When trigger_hol_blocked_jobs is None (default), 1 job behind is enough
    adm_default = BaseAdmission(trigger_hol_blocked_jobs=None)
    adm_default.check_hol_blocking(now=200.0, pending=pending_few)
    assert adm_default.policy_action_enabled is True

    # When trigger_hol_blocked_jobs is 3, pending_few (1 job behind) does NOT trigger
    adm_gated = BaseAdmission(trigger_hol_blocked_jobs=3)
    adm_gated.check_hol_blocking(now=200.0, pending=pending_few)
    assert adm_gated.policy_action_enabled is False

    # But pending_many (4 jobs behind) DOES trigger
    adm_gated.check_hol_blocking(now=200.0, pending=pending_many)
    assert adm_gated.policy_action_enabled is True


def test_hol_blocking_requires_dominant_share() -> None:
    from kavier.sdk.cluster.core.admission.base import BaseAdmission

    # Waits at now=1000: L (24 GPUs) 900 s, M (12 GPUs) 800 s, S (4 GPUs) 100 s. Thresholds: S 80 s, M 160 s, L 320 s.
    # Shares of the waiting: L 50%, M ~44%, S ~6%. S exceeds its threshold but holds too little of the waiting.
    pending = [(24, 100.0), (12, 200.0), (4, 900.0), (4, 900.0)]
    policy = BaseAdmission(base_threshold_s=10.0, categories=SML, dominant_share=0.5)
    policy.check_hol_blocking(now=1000.0, pending=pending)
    assert policy.policy_action_enabled
    assert policy.dominant_category == "L"  # the only category holding >= dominant_share of the waiting

    # No category holds 100% of the waiting: the action stays off
    policy = BaseAdmission(base_threshold_s=10.0, categories=SML, dominant_share=1.0)
    policy.check_hol_blocking(now=1000.0, pending=pending)
    assert not policy.policy_action_enabled
    assert policy.dominant_category is None

    # Without any category over its threshold the action stays off
    policy.check_hol_blocking(now=10.0, pending=pending)
    assert not policy.policy_action_enabled
    assert policy.dominant_category is None


def test_fcfs_schedule_with_admission_trigger_hol_blocked_jobs() -> None:
    jobs = [
        {"submit_s": 0.0, "gpus": 16, "duration_s": 1000.0, "nodes": 2, "job_id": "hog"},
        {"submit_s": 1.0, "gpus": 6, "duration_s": 10.0, "nodes": 1, "job_id": "m1"},
        {"submit_s": 100.0, "gpus": 12, "duration_s": 100.0, "nodes": 2, "job_id": "late12"},
    ]
    kw = {
        "policy": "consolidated-fcfs",
        "num_nodes": 2,
        "node_gpus": 8,
        "admission_base_threshold_s": 10.0,
        "admission_dominant_share": 0.5,
    }
    # With threshold = 5 blocked jobs: at late12 arrival, only 0 jobs blocked behind m1 -> no resize
    res_high = schedule(jobs, admission="fair-gpu", admission_trigger_hol_blocked_jobs=5, **kw)
    assert not any(r.resized for r in res_high.jobs)

    # With threshold = 0 blocked jobs: starvation condition triggers -> late12 gets resized
    res_low = schedule(jobs, admission="fair-gpu", admission_trigger_hol_blocked_jobs=0, **kw)
    assert any(r.resized for r in res_low.jobs)


def _no_recommender_policy(client: object | None) -> AdmissionPolicyFairGPU:
    from kavier.sdk.cluster.core.admission import AdmissionPolicyFairGPUNoRecommender

    policy = AdmissionPolicyFairGPUNoRecommender(
        categories=SML, cluster_capacity_gpus=1 << 20, recommend=getattr(client, "recommend", None)
    )
    policy.policy_action_enabled = True
    policy.weights = [1 / 3, 1 / 3, 1 / 3]
    policy.check_starvation = lambda *args, **kwargs: None  # type: ignore[method-assign]
    policy.check_hol_blocking = lambda *args, **kwargs: None  # type: ignore[method-assign]
    return policy


def test_fair_gpu_no_recommender_sizes_by_fairness_and_takes_only_the_duration_from_the_service() -> None:
    from kavier.sdk.cluster.core.recommender import Recommendation

    class _Client:
        """Answers /duration with another size and a duration; has no ``best_candidate`` (/recommend)."""

        def __init__(self) -> None:
            self.requests: list[object] = []

        def recommend(self, request: object) -> Recommendation:
            self.requests.append(request)
            return Recommendation(gpus=99, nodes=7, duration_s=123.0)

    client = _Client()
    policy = _no_recommender_policy(client)
    # The fairest size is 8 GPUs; the service is asked only for its duration.
    assert policy.admit(1.0, 0, 20, 100.0, [(8, 0.0)], [12, 20], _anything) == (8, 123.0)
    assert len(client.requests) == 1 and client.requests[0].target_gpus == 8  # type: ignore[attr-defined]
    assert policy.recommended_nodes == {}  # the service's size and nodes are ignored


def test_fair_gpu_no_recommender_without_a_service_rescales_linearly() -> None:
    policy = _no_recommender_policy(None)
    assert policy.admit(1.0, 0, 20, 100.0, [(8, 0.0)], [12, 20], _anything) == (8, 250.0)
    assert policy.recommendation_source[0] == "none"


def test_fair_gpu_jobcount_weight_is_wait_share_over_squared_count_share() -> None:
    from kavier.sdk.cluster.core.admission import AdmissionPolicyFairGPUJobCount

    policy = AdmissionPolicyFairGPUJobCount(base_threshold_s=10.0, categories=SML, cluster_capacity_gpus=1 << 20)
    # 3 S jobs and 1 L job pending, all waiting 100 s: the percentile waits are [100, 0, 100] (M is empty)
    policy.check_starvation(100.0, [(2, 0.0, 0)] * 3 + [(24, 0.0, 0)])
    wait_share = [110 / 230, 10 / 230, 110 / 230]  # (wait_c + eps) / (total_wait + K * eps)
    assert policy.weights == pytest.approx([wait_share[0] / (3 / 4) ** 2, wait_share[1], wait_share[2] / (1 / 4) ** 2])


# ---------------------------------------------------------------- jobs with empty training metadata


_EMPTY_TRAINING = {
    "metadata.model_name": "",
    "metadata.method": "",
    "metadata.tokens_per_sample": "",
    "metadata.batch_size": "",
}


def _unreachable_service():
    """The bound ``recommend`` of a client whose service does not exist: any request to it raises an error."""
    from kavier.sdk.cluster.core.recommender import RecommendationClient

    return RecommendationClient("http://127.0.0.1:1", timeout_s=0.5, on_error="fail").recommend


@pytest.mark.parametrize("admission", ["fair-gpu", "fair-gpu-jobcount"])
@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("with_service", [True, False])
def test_fair_gpu_lets_jobs_with_empty_training_metadata_pass(admission: str, policy: str, with_service: bool) -> None:
    # Same trace as the hold tests: fair-gpu grows both late jobs, unless their training metadata is empty.
    kw = {"policy": policy, "num_nodes": 2, "node_gpus": 8, "admission_base_threshold_s": 10.0}
    without_columns = schedule(_HOLD_JOBS, admission=admission, **kw)
    assert {r.job_id for r in without_columns.jobs if r.resized} == {"late_s", "late_xs"}

    jobs = [{**job, "metadata": dict(_EMPTY_TRAINING)} for job in _HOLD_JOBS]
    service = {"admission_recommend": _unreachable_service()} if with_service else {}
    result = schedule(jobs, admission=admission, **service, **kw)
    assert not any(r.resized or r.halted for r in result.jobs)
    assert _key(result) == _key(schedule(_HOLD_JOBS, **{k: v for k, v in kw.items() if not k.startswith("admission")}))


@pytest.mark.parametrize("policy", POLICIES)
def test_hold_holds_jobs_with_empty_training_metadata_without_asking_the_service(policy: str) -> None:
    kw = {"policy": policy, "num_nodes": 2, "node_gpus": 8, "admission_base_threshold_s": 10.0}
    jobs = [{**job, "metadata": dict(_EMPTY_TRAINING)} for job in _HOLD_JOBS]
    result = schedule(jobs, admission="hold", admission_recommend=_unreachable_service(), **kw)
    rec = {r.job_id: r for r in result.jobs}
    assert {j for j, r in rec.items() if r.halted} == {"late_s", "late_xs"}  # as without a service
    assert rec["late_s"].released_at_s >= 1000.0
    assert not any(r.resized for r in result.jobs)


@pytest.mark.parametrize("admission", ["fair-gpu", "fair-gpu-jobcount", "hold"])
@pytest.mark.parametrize("policy", POLICIES)
def test_zero_gpu_jobs_with_empty_training_metadata_do_not_fail(admission: str, policy: str) -> None:
    cpu = {"submit_s": 100.0, "gpus": 0, "duration_s": 50.0, "nodes": 1, "job_id": "cpu"}
    jobs = [{**job, "metadata": dict(_EMPTY_TRAINING)} for job in [*_HOLD_JOBS, cpu]]
    result = schedule(
        jobs,
        policy=policy,
        num_nodes=2,
        node_gpus=8,
        admission=admission,
        admission_base_threshold_s=10.0,
        admission_recommend=_unreachable_service(),
    )
    rec = {r.job_id: r for r in result.jobs}
    assert rec["cpu"].gpus == 0 and not rec["cpu"].resized and not rec["cpu"].halted


@pytest.mark.parametrize("admission", ["fair-gpu", "fair-gpu-jobcount", "hold"])
@pytest.mark.parametrize("policy", POLICIES)
def test_zero_gpu_jobs_with_training_metadata_skip_the_service(admission: str, policy: str) -> None:
    # The service rejects requests with 0 GPUs. Only the 0-GPU job has training metadata here.
    cpu = {**_valid_job_spec("cpu", orig_gpus=0, duration_s=50.0), "submit_s": 100.0}
    jobs = [*({**job, "metadata": dict(_EMPTY_TRAINING)} for job in _HOLD_JOBS), cpu]
    result = schedule(
        jobs,
        policy=policy,
        num_nodes=2,
        node_gpus=8,
        admission=admission,
        admission_base_threshold_s=10.0,
        admission_recommend=_unreachable_service(),
    )
    rec = {r.job_id: r for r in result.jobs}
    assert rec["cpu"].gpus == 0 and not rec["cpu"].resized and not rec["cpu"].halted
    assert rec["cpu"].end_s - rec["cpu"].start_s == 50.0


@pytest.mark.parametrize(
    "admission", ["fair-gpu", "fair-gpu-jobcount", "fair-gpu-no-recommender", "mix-fair-gpu-hold", "hold"]
)
@pytest.mark.parametrize("policy", POLICIES)
def test_zero_second_jobs_with_training_metadata_skip_the_service(admission: str, policy: str) -> None:
    # Only the 0-second job has training metadata here. It asks for 4 GPUs like 'late_s', which fair-gpu would grow.
    failed = {**_valid_job_spec("failed", orig_gpus=4, duration_s=0.0), "submit_s": 100.0}
    jobs = [*({**job, "metadata": dict(_EMPTY_TRAINING)} for job in _HOLD_JOBS), failed]
    result = schedule(
        jobs,
        policy=policy,
        num_nodes=2,
        node_gpus=8,
        admission=admission,
        admission_base_threshold_s=10.0,
        admission_recommend=_unreachable_service(),
    )
    rec = {r.job_id: r for r in result.jobs}
    assert rec["failed"].gpus == 4 and not rec["failed"].resized and not rec["failed"].halted
    assert rec["failed"].end_s == rec["failed"].start_s


@pytest.mark.parametrize("gpus,duration_s", [(0, 50.0), (4, 0.0)])
@pytest.mark.parametrize("policy", POLICIES)
def test_hold_lets_zero_gpu_and_zero_second_jobs_pass(policy: str, gpus: int, duration_s: float) -> None:
    # The fairest size of both jobs differs from the requested one. No growth limit: 2x of 0 GPUs would still be 0.
    job = {"submit_s": 100.0, "gpus": gpus, "duration_s": duration_s, "nodes": 1, "job_id": "zero"}
    result = schedule(
        [*_HOLD_JOBS, job],
        policy=policy,
        num_nodes=2,
        node_gpus=8,
        admission="hold",
        admission_base_threshold_s=10.0,
        admission_max_growth_factor=-1,
    )
    assert {r.job_id for r in result.jobs if r.halted} == {"late_s", "late_xs"}  # the other jobs are still held


def test_only_the_jobs_with_empty_training_metadata_skip_the_service() -> None:
    from kavier.sdk.cluster.core.recommender import Recommendation as ServiceRecommendation

    calls: list = []

    def mock_recommend(req):
        calls.append(req.job_id)
        return ServiceRecommendation(gpus=4, nodes=1, duration_s=321.0)

    policy = _on([1 / 3, 1 / 3, 1 / 3])
    policy.cluster_capacity_gpus = 64
    policy.service_recommend_fn = mock_recommend
    unmatched = {**_valid_job_spec("unmatched"), "metadata": {**_EMPTY_TRAINING, "metadata.status": "failed"}}
    policy.job_specs = {0: _valid_job_spec("matched"), 1: unmatched}
    assert policy.admit(1.0, 0, 20, 100.0, [(8, 0.0)], [12, 20], _anything) == (4, 321.0)
    assert policy.admit(1.0, 1, 20, 100.0, [(8, 0.0)], [12, 20], _anything) == (20, 100.0)
    assert calls == ["matched"] and list(policy.resizes) == [0]


def test_a_job_with_only_some_training_metadata_still_fails() -> None:
    policy = _on([1 / 3, 1 / 3, 1 / 3])
    policy.cluster_capacity_gpus = 64
    policy.service_recommend_fn = _unreachable_service()
    spec = _valid_job_spec()
    spec["metadata"]["metadata.batch_size"] = ""
    policy.job_specs = {0: spec}
    with pytest.raises(ValueError, match="training.batch_size"):
        _admit_job0(policy)
