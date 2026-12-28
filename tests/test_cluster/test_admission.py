"""Admission policies: categories, p90 weights, the re-sizing rule (jain-fair-thr-resize),
the halting rule (job-halt), kernel integration across the four scheduling policies, and the CLI / YAML config.

Oracles are hand-derived (see each test), not copied from a run.
"""

from __future__ import annotations

import csv
import json
import random
import subprocess
import sys
from bisect import bisect_left
from pathlib import Path

import pytest

from kavier.sdk.cluster import schedule
from kavier.sdk.cluster.core import admission as admission_module
from kavier.sdk.cluster.core import engine
from kavier.sdk.cluster.core.admission import base as _admission_base
from kavier.sdk.cluster.core.admission import fairness as _admission_fairness
from kavier.sdk.cluster.core.admission import (
    DEFAULT_CATEGORIES,
    DEFAULT_OVERTAKEN,
    Categories,
    JainFairHold,
    JainFairOomResize,
    JainFairOomResizeCountPenalty,
    JainFairThrResize,
    JainFairThrResizeCountPenalty,
    Resize,
    p90,
    weighted_jain,
    weighted_jain_per_job,
)
from kavier.sdk.cluster.core.admission.policies import resizing as _resizing
from kavier.sdk.cluster.core.admission.recommender.training import TRAINING_FIELDS

POLICIES = ["distributed-fcfs", "distributed-backfill", "consolidated-fcfs", "consolidated-backfill"]
SML = Categories.from_mapping({"S": 1, "M": 9, "L": 17})  # 3 categories keep the hand maths short
MAX_REQUESTED_GPUS = 64  # largest request in the hand-made scenarios (the largest candidate size)
_TRACE_SPECS = {-1: {"gpus": MAX_REQUESTED_GPUS}}  # job_specs with only that request, of a job no test admits


@pytest.fixture(autouse=True)
def _pin_policy_constants(monkeypatch: pytest.MonkeyPatch) -> None:
    """The hand-derived oracles below assume the original rules: <= 2x growth, 50% dominant share, and no
    overtaken requirement (their tiny scenarios cannot overtake 5 jobs)."""
    monkeypatch.setattr(admission_module, "DEFAULT_MAX_GROWTH_FACTOR", 2)
    monkeypatch.setattr(admission_module, "DEFAULT_DOMINANT_SHARE", 0.5)
    monkeypatch.setattr(_admission_base, "DEFAULT_MAX_GROWTH_FACTOR", 2)
    monkeypatch.setattr(_admission_base, "DEFAULT_DOMINANT_SHARE", 0.5)
    monkeypatch.setattr(_admission_base, "DEFAULT_OVERTAKEN", 0)
    monkeypatch.setattr(_resizing, "DEFAULT_MAX_GROWTH_FACTOR", 2)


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
    "spec",
    [
        DEFAULT_CATEGORIES,
        # the category sets of the admission task configs
        {"S": 1, "M": 2, "L": 4, "XL": 8},
        {"S": 1, "M": 2, "L": 8, "XL": 16},
        {"S": 1, "M": 4, "L": 8, "XL": 16},
        {"S": 1, "M": 5, "L": 9, "XL": 17},
    ],
)
def test_memoized_category_index_matches_bisect(spec: dict[str, int]) -> None:
    cats = Categories.from_mapping(spec)
    for _ in range(2):  # the second pass reads the cache
        assert [cats.index(g) for g in range(129)] == [bisect_left(cats.bounds, g) for g in range(129)]
    assert cats == Categories.from_mapping(spec) and hash(cats) == hash(Categories.from_mapping(spec))
    assert "_index_cache" not in repr(cats)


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


def _jain_per_job_in_one_list(pending_jobs, candidate_gpus, weights, categories) -> float:
    """The formula from before the queue's part was split out: all shares in one list, summed with sum()."""
    gpus = [item[0] if isinstance(item, (tuple, list)) else item for item in pending_jobs] + [candidate_gpus]
    shares = []
    for g in gpus:
        w = weights[categories.index(g)] if weights else 1.0
        shares.append(g / w if w > 0 else g / 1e-12)
    sum_squares = sum(s * s for s in shares)
    if sum_squares == 0:
        return 1.0
    return min(1.0, sum(shares) ** 2 / (len(shares) * sum_squares))


def test_jain_from_the_queue_part_is_the_same_float_as_one_list_of_all_shares() -> None:
    # Exact equality, not approx: the policy's choices and the details JSON must not change. sum() is compensated
    # since Python 3.12, so "sum of the queue + the size's share" would round differently in about 15% of cases.
    rng = random.Random(0)
    for _ in range(300):
        weights = rng.choice([[], [0.0, 0.3, 0.7], [rng.random() for _ in range(3)]])  # empty, a 0 weight, random
        pending = [  # tuples and plain ints, CPU-only jobs (0 GPUs) included
            rng.choice([rng.randint(0, 40), (rng.randint(0, 40), 0.0)]) for _ in range(rng.randint(0, 200))
        ]
        queue = _admission_fairness.queue_shares(pending, weights, SML)
        for gpus in (0, 1, 2, 3, 8, 16, 32, 64):
            expected = _jain_per_job_in_one_list(pending, gpus, weights, SML)
            assert weighted_jain_per_job(pending, gpus, weights, SML) == expected
            assert _admission_fairness.jain_with_candidate(queue, gpus, weights, SML) == expected


# ---------------------------------------------------------------- weights


def test_dormant_until_threshold_crossed() -> None:
    policy = JainFairThrResize(
        base_threshold_s=100.0, categories=SML, cluster_capacity_gpus=1 << 20, job_specs=_TRACE_SPECS
    )
    pending = [(16, 0.0)]  # one M job (9-16 GPUs -> threshold 16 * 100) submitted at t=0
    assert policy.admit(1600.0, 0, 2, 50.0, pending, [], _anything) == (2, 50.0)  # p90 1600 is not > 1600
    assert not policy.policy_action_enabled
    policy.admit(1601.0, 1, 2, 50.0, pending, [], _anything)  # refreshed at every admit: 1601 > 1600
    assert policy.policy_action_enabled
    assert policy.dominant_category == "M"


def test_threshold_grows_with_the_category_upper_gpu_bound() -> None:
    # default categories: XS 1-2, S 3-8, M 9-16, L 17-32, XL > 32
    policy = JainFairThrResize(base_threshold_s=10.0, job_specs=_TRACE_SPECS)
    assert [policy.threshold_s(i) for i in range(5)] == [20.0, 80.0, 160.0, 320.0, 640.0]


def test_weights_are_epsilon_smoothed() -> None:
    policy = JainFairThrResize(base_threshold_s=10.0, categories=SML, job_specs=_TRACE_SPECS)
    # S job waited 100 s, M job 300 s, L job 600 s; the same epsilon (base_threshold_s = 10) for every category
    # Smoothed: S = 100+10=110, M = 300+10=310, L = 600+10=610; sum = 1030
    # Weights = [110/1030, 310/1030, 610/1030]
    policy.check_hol_blocking(1000.0, [(24, 400.0), (12, 700.0), (4, 900.0)])
    assert policy.policy_action_enabled
    assert policy.dominant_category == "L"
    assert policy.weights == pytest.approx([110 / 1030, 310 / 1030, 610 / 1030])


def test_category_without_waiting_jobs_gets_positive_smoothed_weight() -> None:
    # default 5 categories: XS, S, M, L, XL
    policy = JainFairThrResize(base_threshold_s=10.0, job_specs=_TRACE_SPECS)
    policy.check_hol_blocking(100.0, [(4, 0.0)])  # only an S job waits (wait 100 s)
    # epsilon = base_threshold_s = 10 for every category; S smoothed = 100+10 = 110, others = 10; sum = 150
    # All weights remain strictly positive
    assert all(w > 0 for w in policy.weights)
    assert policy.weights == pytest.approx([10 / 150, 110 / 150, 10 / 150, 10 / 150, 10 / 150])


def test_weights_refresh_at_every_call() -> None:
    policy = JainFairThrResize(base_threshold_s=10.0, categories=SML, job_specs=_TRACE_SPECS)
    policy.check_hol_blocking(100.0, [(4, 0.0)])  # S waits 100 s
    assert policy.weights == pytest.approx([110 / 130, 10 / 130, 10 / 130])
    policy.check_hol_blocking(101.0, [(24, 0.0)])  # L waits 101 s
    assert policy.weights == pytest.approx([10 / 131, 10 / 131, 111 / 131])


# ---------------------------------------------------------------- re-sizing


def _on(weights: list[float], categories: Categories = SML) -> JainFairThrResize:
    policy = JainFairThrResize(categories=categories, cluster_capacity_gpus=1 << 20, job_specs=_TRACE_SPECS)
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
    # Pending 1 L job of 32 GPUs (weight 0.6); arriving job has 10 GPUs.
    # At g=32 (L) both jobs have the same share (Jain 1.0), so the target is 32. The 2x cap allows at most 20 GPUs,
    # and the largest candidate under it is 16 -> growth_limit.
    policy = _on([0.5, 0.5, 0.6])
    assert policy.admit(1.0, 0, 10, 100.0, [(32, 0.0)], [8, 9], _anything)[0] == 16
    assert policy.target_gpus[0] == 32 and policy.capped_reasons[0] == "growth_limit"
    assert policy.best_gpus[0] == 16
    assert policy.best_nodes[0] >= 1

    # A target under the request is capped when shrinking is off.
    shrink = _on([1 / 3, 1 / 3, 1 / 3])
    shrink.allow_shrink = False
    assert (shrink._capped_reason(0, 20, 8), shrink._capped_reason(0, 20, 20)) == ("no_shrink", "none")

    # Nothing limits a job that reaches its target.
    free = _on([1 / 3, 1 / 3, 1 / 3])
    assert free.admit(1.0, 0, 20, 100.0, [(8, 0.0)], [12, 20], _anything)[0] == 8
    assert (free.target_gpus[0], free.capped_reasons[0]) == (8, "none")


def test_never_grows_beyond_the_cluster_capacity() -> None:
    # Pending L job of 48 GPUs (weight 0.01) and no growth limit. A 10-GPU M job (weight 0.98) would grow to 64 (the
    # largest request) with a capacity of 64; with a capacity of 40 it stops at 32.
    policy = _on([0.01, 0.98, 0.01])
    policy.max_growth_factor = -1
    policy.cluster_capacity_gpus = 40
    assert policy.admit(1.0, 0, 10, 100.0, [(48, 0.0)], [8, 9], _anything)[0] == 32
    # A job above the capacity is rejected.
    with pytest.raises(ValueError, match="exceed cluster capacity"):
        policy.admit(1.0, 1, 50, 100.0, [], [8, 9], _anything)


def test_shrink_limit_keeps_a_share_of_the_request() -> None:
    # Same queue as test_shrinks_job_and_stretches_duration, whose fairest size for the 20-GPU job is 8. A 4x limit
    # gives a floor of ceil(20 / 4) = 5, so 8 is still allowed. A 2x limit gives a floor of 10, so the job keeps 16,
    # the fairest size left, and the limit is recorded as what capped it.
    loose = _on([1 / 3, 1 / 3, 1 / 3])
    loose.max_shrink_factor = 4
    assert loose.admit(1.0, 0, 20, 100.0, [(8, 0.0)], [12, 20], _anything)[0] == 8
    assert loose.capped_reasons[0] == "none"

    tight = _on([1 / 3, 1 / 3, 1 / 3])
    tight.max_shrink_factor = 2
    assert tight.admit(1.0, 0, 20, 100.0, [(8, 0.0)], [12, 20], _anything)[0] == 16
    assert (tight.target_gpus[0], tight.capped_reasons[0]) == (8, "shrink_limit")


@pytest.mark.parametrize(
    ("allow_shrink", "factor", "gpus", "floor"),
    [(True, -1, 32, 1), (True, 4, 32, 8), (True, 4, 12, 3), (True, 4, 2, 1), (True, 1, 32, 32), (False, 4, 32, 32)],
)
def test_shrink_floor(allow_shrink: bool, factor: int, gpus: int, floor: int) -> None:
    policy = JainFairThrResize(
        categories=SML, cluster_capacity_gpus=64, job_specs=_TRACE_SPECS, allow_shrink=allow_shrink,
        max_shrink_factor=factor,
    )
    assert policy._floor(0, gpus) == floor


@pytest.mark.parametrize("factor", [0, -2])
def test_shrink_factor_must_be_minus_one_or_at_least_one(factor: int) -> None:
    with pytest.raises(ValueError, match="max_shrink_factor"):
        JainFairThrResize(
            categories=SML, cluster_capacity_gpus=64, job_specs=_TRACE_SPECS, max_shrink_factor=factor
        )


def test_shrinks_job_and_stretches_duration() -> None:
    # Equal weights; pending holds one 8-GPU S job (share = 24). A 20-GPU job arrives.
    # Shrunk to 8 GPUs -> share 24 -> Jain = 1.0. Duration scales inversely: 100 s * 20/8 = 250 s.
    policy = _on([1 / 3, 1 / 3, 1 / 3])
    assert policy.admit(1.0, 0, 20, 100.0, [(8, 0.0)], [12, 20], _anything) == (8, 250.0)
    assert policy.resizes[0] == Resize(20, 100.0, 8, 250.0)


def test_unchanged_job_is_not_recorded() -> None:
    policy = _on([1.0, 0.0, 0.0])  # a single weighted category: every candidate scores 1.0 -> tie -> keep
    assert policy.admit(1.0, 0, 4, 10.0, [], [], _anything) == (4, 10.0)
    assert policy.resizes == {}


def test_invalid_parameters() -> None:
    with pytest.raises(ValueError, match="base_threshold_s"):
        JainFairThrResize(base_threshold_s=0)
    with pytest.raises(ValueError, match="base_threshold_s"):
        JainFairHold(base_threshold_s=0)


def test_queue_snapshot_includes_job_id_hash() -> None:
    policy = JainFairThrResize(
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
    policy = JainFairThrResize(categories=SML, job_specs=_TRACE_SPECS)
    pending = [(8, 10.0, 0, 10), (16, 20.0, 0, 20), (4, 30.0, 0, 30)]
    snapshot = policy._queue_snapshot(100.0, pending, is_backfill=False)
    assert [entry[3] for entry in snapshot] == [2, 1, 0]  # jobs queued behind each one

# ---------------------------------------------------------------- job-halt unit tests


def test_halt_admission_dormant_and_tracking() -> None:
    policy = JainFairHold(
        base_threshold_s=10.0, categories=SML, cluster_capacity_gpus=64, job_specs=_TRACE_SPECS
    )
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
    job queue behind it from t=1. A 3-GPU (S) job arrives at t=100 with a 10 s threshold.

    At t=100 XS and S are starved, so jain-fair-thr-resize resizes the late job. Its candidates are 1, 2, 3, 4, 8 and 16 GPUs
    (powers of two up to the largest request, plus its own size). It grows to 4 GPUs, and its 100 s duration
    becomes 75 s.
    """
    return [
        {"submit_s": 0.0, "gpus": 16, "duration_s": 1000.0, "nodes": 2, "job_id": "hog"},
        {"submit_s": 1.0, "gpus": 2, "duration_s": 10.0, "nodes": 1, "job_id": "xs"},
        {"submit_s": 1.0, "gpus": 6, "duration_s": 10.0, "nodes": 1, "job_id": "m"},
        {"submit_s": 100.0, "gpus": 3, "duration_s": 100.0, "nodes": 1, "job_id": "late"},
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


@pytest.mark.parametrize("admission", ["none", "jain-fair-thr-resize"])
@pytest.mark.parametrize("vc_queues", [False, True])
def test_without_the_jain_trace_the_average_is_still_computed(admission: str, vc_queues: bool) -> None:
    # Only a running sum is kept. The per-VC copies share it, or the parent would see no point.
    jobs = [{**job, "vc": "vc_a"} for job in _starvation_jobs()]
    kw = {
        "policy": "consolidated-backfill", "num_nodes": 2, "node_gpus": 8, "admission": admission,
        "admission_base_threshold_s": 10.0, "vc_quotas": _VC_QUOTAS if vc_queues else None, "vc_queues": vc_queues,
    }
    on = schedule(jobs, **kw)
    off = schedule(jobs, **kw, record_jain_trace=False)
    assert len(on.jain_trace) == len(jobs) and off.jain_trace == []
    assert off.cluster.avg_jain_index == pytest.approx(on.cluster.avg_jain_index)
    assert _key(off) == _key(on)


def test_without_admission_details_the_details_only_records_are_skipped() -> None:
    kw = {"policy": "consolidated-backfill", "num_nodes": 2, "node_gpus": 8, "admission": "jain-fair-thr-resize",
          "admission_base_threshold_s": 10.0}
    on = schedule(_starvation_jobs(), **kw)
    off = schedule(_starvation_jobs(), **kw, record_admission_details=False)
    assert _key(off) == _key(on)  # the same schedule and resizes
    late_on = next(r for r in on.jobs if r.job_id == "late")
    late_off = next(r for r in off.jobs if r.job_id == "late")
    assert late_on.resized and late_on.jain_index > 0 and late_on.jain_weights
    assert late_off.resized and (late_off.jain_index_before, late_off.jain_index, late_off.jain_weights) == (0.0, 0.0, {})
    assert off.cluster.avg_jain_index == on.cluster.avg_jain_index  # the trace is a separate setting


@pytest.mark.parametrize("policy", POLICIES)
def test_policy_dormant_below_threshold_changes_nothing(policy: str) -> None:
    kw = {"policy": policy, "num_nodes": 2, "node_gpus": 8}
    base = schedule(_starvation_jobs(), **kw)
    on = schedule(_starvation_jobs(), admission="jain-fair-thr-resize", admission_base_threshold_s=1e9, **kw)
    assert _key(base) == _key(on)
    assert not any(r.resized for r in on.jobs)


@pytest.mark.parametrize("policy", POLICIES)
def test_policy_resizes_the_late_job_and_records_the_change(policy: str) -> None:
    result = schedule(
        _starvation_jobs(), policy=policy, num_nodes=2, node_gpus=8, admission="jain-fair-thr-resize",
        admission_base_threshold_s=10.0,
    )
    rec = {r.job_id: r for r in result.jobs}
    assert [j for j, r in rec.items() if r.resized] == ["late"]
    late = rec["late"]
    assert (late.orig_gpus, late.gpus) == (3, 4)
    assert (late.orig_duration_s, late.runtime_s) == (100.0, 75.0)  # linear: 100 * 3/4 = 75 s
    assert late.end_s - late.start_s == pytest.approx(75.0)
    assert (late.orig_category, late.category) == ("S", "S")
    assert rec["hog"].category == "M" and rec["hog"].orig_gpus == 16
    assert result.admission == "jain-fair-thr-resize"


_HOLD_JOBS = [
    # hog (16 GPUs) runs 0..1000; s1, s2 (6 GPUs) queue behind it from t=1, so at t=100 S is the dominant starved category.
    # At t=100 jain-fair-thr-resize would grow 'late_s' (4 -> 8). It grows 'late_xs' (2 -> 4), or shrinks it (2 -> 1) when every
    # candidate is weighed with the category of the requested size (compute_weights_for_original_sizes).
    {"submit_s": 0.0, "gpus": 16, "duration_s": 1000.0, "nodes": 2, "job_id": "hog"},
    {"submit_s": 1.0, "gpus": 6, "duration_s": 10.0, "nodes": 1, "job_id": "s1"},
    {"submit_s": 1.0, "gpus": 6, "duration_s": 10.0, "nodes": 1, "job_id": "s2"},
    {"submit_s": 100.0, "gpus": 4, "duration_s": 50.0, "nodes": 1, "job_id": "late_s"},
    {"submit_s": 100.0, "gpus": 2, "duration_s": 50.0, "nodes": 1, "job_id": "late_xs"},
]


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize(("original_weights", "late_xs_gpus"), [(False, 4), (True, 1)])
def test_policy_hold_holds_the_jobs_fair_gpu_would_resize_and_never_resizes(
    policy: str, original_weights: bool, late_xs_gpus: int
) -> None:
    # Hold evaluates each arrival like jain-fair-thr-resize: both late jobs would change size, so both are held with their
    # original size until the hog ends the starvation (t=1000). The jobs that keep their size (hog, s1, s2: submitted
    # before the starvation) are not held. Nothing is resized.
    kw = {
        "policy": policy, "num_nodes": 2, "node_gpus": 8, "admission_base_threshold_s": 10.0,
        "admission_compute_weights_for_original_sizes": original_weights,
    }
    fair = {r.job_id: r for r in schedule(_HOLD_JOBS, admission="jain-fair-thr-resize", **kw).jobs}
    assert (fair["late_s"].gpus, fair["late_xs"].gpus) == (8, late_xs_gpus)
    result = schedule(_HOLD_JOBS, admission="jain-fair-hold", **kw)
    rec = {r.job_id: r for r in result.jobs}
    assert result.admission == "jain-fair-hold"
    assert rec["late_s"].halted and rec["late_xs"].halted
    assert not any(rec[j].halted for j in ("hog", "s1", "s2"))
    assert (rec["late_s"].gpus, rec["late_xs"].gpus) == (4, 2)  # original sizes
    assert all(r.gpus == r.orig_gpus and not r.resized for r in result.jobs)
    assert rec["late_s"].released_at_s >= 1000.0 and rec["late_s"].admission_time_s > 0
    assert result.cluster.n_halted == 2
    assert result.cluster.n_resized == 0


@pytest.mark.parametrize("policy", POLICIES)
def test_policy_hold_holds_both_a_grow_and_a_shrink(policy: str) -> None:
    # Same starvation as `_starvation_jobs`: jain-fair-thr-resize shrinks 'late12' (12 -> 4) and grows 'late3' (3 -> 4).
    # Hold holds both with their original size.
    jobs = [
        {"submit_s": 0.0, "gpus": 16, "duration_s": 1000.0, "nodes": 2, "job_id": "hog"},
        {"submit_s": 1.0, "gpus": 2, "duration_s": 10.0, "nodes": 1, "job_id": "xs"},
        {"submit_s": 1.0, "gpus": 6, "duration_s": 10.0, "nodes": 1, "job_id": "m"},
        {"submit_s": 100.0, "gpus": 12, "duration_s": 100.0, "nodes": 2, "job_id": "late12"},
        {"submit_s": 100.0, "gpus": 3, "duration_s": 100.0, "nodes": 1, "job_id": "late3"},
    ]
    result = schedule(
        jobs, policy=policy, num_nodes=2, node_gpus=8, admission="jain-fair-hold", admission_base_threshold_s=10.0,
        admission_dominant_share=0.5, admission_max_growth_factor=2, admission_trigger_overtaken=0,
    )
    rec = {r.job_id: r for r in result.jobs}
    assert rec["late12"].halted and rec["late3"].halted
    assert (rec["late12"].gpus, rec["late12"].runtime_s) == (12, 100.0)
    assert (rec["late3"].gpus, rec["late3"].runtime_s) == (3, 100.0)
    assert all(r.gpus == r.orig_gpus and not r.resized for r in result.jobs)
    assert (result.cluster.n_resized, result.cluster.n_halted) == (0, 2)


@pytest.mark.parametrize("policy", POLICIES)
def test_fair_gpu_counts_resizes_up_and_down(policy: str) -> None:
    # Same trace as `test_policy_hold_holds_both_a_grow_and_a_shrink`: jain-fair-thr-resize grows 'late3' and shrinks 'late12'.
    jobs = [
        {"submit_s": 0.0, "gpus": 16, "duration_s": 1000.0, "nodes": 2, "job_id": "hog"},
        {"submit_s": 1.0, "gpus": 2, "duration_s": 10.0, "nodes": 1, "job_id": "xs"},
        {"submit_s": 1.0, "gpus": 6, "duration_s": 10.0, "nodes": 1, "job_id": "m"},
        {"submit_s": 100.0, "gpus": 12, "duration_s": 100.0, "nodes": 2, "job_id": "late12"},
        {"submit_s": 100.0, "gpus": 3, "duration_s": 100.0, "nodes": 1, "job_id": "late3"},
    ]
    result = schedule(
        jobs, policy=policy, num_nodes=2, node_gpus=8, admission="jain-fair-thr-resize", admission_base_threshold_s=10.0,
        admission_dominant_share=0.5, admission_max_growth_factor=2, admission_trigger_overtaken=0,
    )
    rec = {r.job_id: r for r in result.jobs}
    assert rec["late3"].gpus > rec["late3"].orig_gpus and rec["late12"].gpus < rec["late12"].orig_gpus
    cluster = result.cluster
    assert (cluster.n_resized, cluster.n_resized_up, cluster.n_resized_down) == (2, 1, 1)


def test_policy_hold_dormant_below_threshold_changes_nothing() -> None:
    kw = {"policy": "consolidated-fcfs", "num_nodes": 2, "node_gpus": 8}
    base = schedule(_starvation_jobs(), **kw)
    on = schedule(_starvation_jobs(), admission="jain-fair-hold", admission_base_threshold_s=1e9, **kw)
    assert _key(base) == _key(on)


@pytest.mark.parametrize("policy", POLICIES)
def test_custom_categories_change_the_decision(policy: str) -> None:
    # With {A: 1, B: 3, C: 9} the 3-GPU job is in B. Pending XS(2) -> A, M(6) -> B; hog (16) -> C has
    # weight 0. The job grows to 4 GPUs, still in B.
    result = schedule(
        _starvation_jobs(), policy=policy, num_nodes=2, node_gpus=8, admission="jain-fair-thr-resize",
        admission_base_threshold_s=10.0, admission_categories={"A": 1, "B": 3, "C": 9},
    )
    late = next(r for r in result.jobs if r.job_id == "late")
    assert (late.orig_category, late.category, late.gpus) == ("B", "B", 4)


@pytest.mark.parametrize("policy", POLICIES)
def test_gpu_time_is_conserved_and_bounds_hold_on_a_busier_trace(policy: str) -> None:
    jobs = [{"submit_s": 0.0, "gpus": 16, "duration_s": 1000.0, "nodes": 2, "job_id": "hog"}]
    sizes = [1, 2, 3, 5, 6, 9, 12, 4, 7, 2, 10, 3]
    jobs += [
        {"submit_s": 1.0 + 10 * i, "gpus": g, "duration_s": 60.0 + i, "nodes": 1, "job_id": f"j{i}"}
        for i, g in enumerate(sizes)
    ]
    result = schedule(
        jobs, policy=policy, num_nodes=2, node_gpus=8, admission="jain-fair-thr-resize", admission_base_threshold_s=10.0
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
        admission="jain-fair-thr-resize", admission_base_threshold_s=10.0,
    )
    assert all(r.gpus <= 16 for r in result.jobs)
    assert not result.dropped


@pytest.mark.parametrize("admission", ["jain-fair-thr-resize", "jain-fair-thr-resize-count-penalty"])
@pytest.mark.parametrize("vc_queues", [False, True])
@pytest.mark.parametrize("policy", POLICIES)
def test_resized_job_stays_within_its_vc_quota(policy: str, vc_queues: bool, admission: str) -> None:
    """Same trace as ``_HOLD_JOBS``, where jain-fair-thr-resize grows 'late_s' from 4 to 8 GPUs, but the S jobs run in a VC
    with a 6-GPU quota. A job above its VC quota can never start, so it was dropped. In a strict VC queue it also
    blocked 'after', the next job of its VC, which was dropped too."""
    jobs = [{**job, "vc": "big" if job["job_id"] == "hog" else "small"} for job in _HOLD_JOBS]
    jobs.append({"submit_s": 200.0, "gpus": 1, "duration_s": 10.0, "nodes": 1, "job_id": "after", "vc": "small"})
    result = schedule(
        jobs, policy=policy, num_nodes=2, node_gpus=8, admission=admission, admission_base_threshold_s=10.0,
        vc_quotas={"big": 16, "small": 6}, vc_queues=vc_queues,
    )
    assert not result.dropped
    assert any(r.resized for r in result.jobs)  # the policy still acts, within the quota
    assert all(r.gpus <= 6 for r in result.jobs if r.job_id != "hog")


@pytest.mark.parametrize(
    "policy_class",
    [
        JainFairThrResize,
        JainFairThrResizeCountPenalty,
        JainFairOomResize,
        JainFairOomResizeCountPenalty,
    ],
)
def test_admit_never_picks_a_size_the_engine_cannot_place(policy_class: type[JainFairThrResize]) -> None:
    # Same queue as test_sizes_job_to_balance_pending_queue_shares, where 8 GPUs is the fairest size. When the engine
    # says 8 GPUs can never start (e.g. above the VC quota), the job keeps its 12 GPUs, the next fairest size.
    policy = policy_class(categories=SML, cluster_capacity_gpus=1 << 20, job_specs=_TRACE_SPECS)
    policy.policy_action_enabled = True
    policy.weights = [0.1, 0.1, 0.8]
    policy.check_starvation = lambda *args, **kwargs: None  # type: ignore[method-assign]
    policy.check_hol_blocking = lambda *args, **kwargs: None  # type: ignore[method-assign]
    assert policy.admit(1.0, 7, 12, 100.0, pending=[(8, 0.0)], running=[9], feasible=lambda g: g != 8) == (12, 100.0)
    assert 7 not in policy.resizes


def test_consolidated_feasible_uses_the_resized_node_count_and_the_vc_quota() -> None:
    from kavier.sdk.cluster.core.engine import Job, _consolidated_feasible

    job = Job(idx=0, submit_s=0.0, gpus=1, duration_s=10.0, nodes=1, vc="a")
    fits = _consolidated_feasible([8, 8], 1, 8, job, None)
    assert fits(16) and not fits(17)  # a 1-node job may grow over both nodes, but not past the cluster
    within_quota = _consolidated_feasible([8, 8], 1, 8, job, {"a": 6})
    assert within_quota(6) and not within_quota(8)


def test_invalid_admission_rejected() -> None:
    with pytest.raises(ValueError, match="admission must be one of"):
        schedule([(0, 1, 1)], num_nodes=1, node_gpus=1, admission="nope")


def test_invalid_categories_rejected_by_schedule() -> None:
    with pytest.raises(ValueError, match="must start at 1"):
        schedule(
            [(0, 1, 1)], num_nodes=1, node_gpus=1, admission="jain-fair-thr-resize", admission_categories={"S": 4}
        )


# ---------------------------------------------------------------- one policy per VC (vc_queues)

_VC_QUOTAS = {"vc_a": 1000, "vc_b": 1000}  # loose: the quotas never bind, only the per-VC queues matter


@pytest.mark.parametrize("policy", POLICIES)
def test_vc_queues_resize_is_recorded_and_only_the_starved_vc_is_resized(policy: str) -> None:
    """Same starvation as :func:`_starvation_jobs`, all in vc_a (so it alone is starved); a 4-GPU job of vc_b, whose
    queue is empty, arrives with it. With one policy per VC, vc_a's 'late' job becomes 4 GPUs / 75 s and the result
    records it (the per-VC copies write into the parent's records); vc_b's job is left as it was."""
    jobs = [{**job, "vc": "vc_a"} for job in _starvation_jobs()]
    jobs.append({"submit_s": 100.0, "gpus": 4, "duration_s": 100.0, "nodes": 1, "job_id": "other", "vc": "vc_b"})
    result = schedule(
        jobs, policy=policy, num_nodes=2, node_gpus=8, admission="jain-fair-thr-resize", admission_base_threshold_s=10.0,
        vc_quotas=_VC_QUOTAS, vc_queues=True, enable_queue_snapshots=True,
    )
    rec = {r.job_id: r for r in result.jobs}
    assert [j for j, r in rec.items() if r.resized] == ["late"]
    late = rec["late"]
    assert (late.orig_gpus, late.gpus) == (3, 4)
    assert (late.orig_duration_s, late.runtime_s) == (100.0, 75.0)  # the duration the engine ran, not the original
    assert late.end_s - late.start_s == pytest.approx(75.0)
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
        jobs, policy=policy, num_nodes=2, node_gpus=8, admission="jain-fair-hold", admission_base_threshold_s=10.0,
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


@pytest.mark.parametrize("policy", POLICIES)
def test_vc_queues_hold_releases_on_a_tick_with_no_arrivals(policy: str) -> None:
    """The per-VC step skips the VCs with no arrivals and no held jobs, but never a VC that holds jobs.

    vc_a holds its late jobs at t=100. s1 and s2 start when the hog ends (t=1000), still starved, and end at t=1010.
    No job arrives at t=1010, yet the switch turns off then and the held jobs are released and start on that tick.
    vc_b has a job queued from t=1 with no arrivals after it, so its VC is skipped on the later ticks.
    """
    jobs = [{**job, "vc": "vc_a"} for job in _HOLD_JOBS]
    jobs.append({"submit_s": 1.0, "gpus": 2, "duration_s": 5000.0, "nodes": 1, "job_id": "b_wait", "vc": "vc_b"})
    result = schedule(
        jobs, policy=policy, num_nodes=2, node_gpus=8, admission="jain-fair-hold", admission_base_threshold_s=10.0,
        vc_quotas=_VC_QUOTAS, vc_queues=True,
    )
    rec = {r.job_id: r for r in result.jobs}
    assert sorted(j for j, r in rec.items() if r.halted) == ["late_s", "late_xs"]
    for job_id in ("late_s", "late_xs"):
        assert (rec[job_id].halted_at_s, rec[job_id].released_at_s, rec[job_id].start_s) == (100.0, 1010.0, 1010.0)
    assert (rec["s1"].start_s, rec["s2"].start_s, rec["b_wait"].start_s) == (1000.0, 1000.0, 1000.0)
    assert not rec["b_wait"].halted


def _random_vc_jobs(seed: int, n: int = 150) -> list[dict]:
    """A busy trace over 3 VCs, where many arrivals share a tick."""
    rng = random.Random(seed)
    jobs = []
    for i in range(n):
        job = {
            "submit_s": float(rng.choice([rng.randint(0, 600), (i // 10) * 30])),
            "gpus": rng.choice([1, 1, 2, 4, 6, 8, 12, 16]),
            "duration_s": float(rng.randint(5, 400)),
            "nodes": 1,
            "job_id": f"j{i}",
            "vc": rng.choice(["vc_a", "vc_b", "vc_c"]),
        }
        job["nodes"] = max(1, -(-job["gpus"] // 8))
        jobs.append(job)
    return jobs


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("admission", ["none", "jain-fair-hold", "jain-fair-thr-resize", "jain-fair-thr-resize-count-penalty"])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_vc_queues_kept_between_ticks_match_a_fresh_split(policy: str, admission: str, seed: int) -> None:
    # The autouse fixture turns on CHECK_KEPT_VC_QUEUES, so every tick compares the kept per-VC queues with a fresh
    # split and raises on any difference. Tight quotas and a starvation threshold of 10 s make jobs wait, get held,
    # get released and get resized.
    result = schedule(
        _random_vc_jobs(seed), policy=policy, num_nodes=3, node_gpus=8, admission=admission,
        admission_base_threshold_s=10.0, vc_quotas={"vc_a": 12, "vc_b": 16, "vc_c": 24}, vc_queues=True,
    )
    assert len(result.jobs) == 150


def test_kept_vc_queues_check_catches_a_difference() -> None:
    jobs = {i: engine.Job(i, 0.0, 1, 10.0, 1, vc=vc) for i, vc in enumerate(["vc_a", "vc_b", "vc_a"])}
    queued = [(i, 0.0, 1, 10.0) for i in jobs]
    engine._check_kept_vc_queues({"vc_a": [queued[0], queued[2]], "vc_b": [queued[1]], "vc_c": []}, queued, jobs)
    with pytest.raises(AssertionError, match="kept per-VC queues"):
        engine._check_kept_vc_queues({"vc_a": [queued[2], queued[0]], "vc_b": [queued[1]]}, queued, jobs)


def test_for_queue_copies_share_the_per_job_records_but_not_the_starvation_state() -> None:
    parent = JainFairThrResize(cluster_capacity_gpus=16, job_specs=_TRACE_SPECS)
    copy_a, copy_b = parent.for_queue("vc_a"), parent.for_queue("vc_b")
    assert copy_a.resizes is parent.resizes is copy_b.resizes
    assert copy_a.jain_index is parent.jain_index and copy_a.best_gpus is parent.best_gpus
    assert copy_a.weights is not parent.weights and copy_a._request_memo is not parent._request_memo
    copy_a.policy_action_enabled = True
    assert not parent.policy_action_enabled and not copy_b.policy_action_enabled


def test_for_queue_hold_copies_share_halted_records_and_keep_their_own_halted_queue() -> None:
    parent = JainFairHold(job_specs=_TRACE_SPECS)
    copy = parent.for_queue("vc_a")
    assert copy.halted_indices is parent.halted_indices and copy.halted_at_s is parent.halted_at_s
    assert copy.halted_by is parent.halted_by and copy.released_at_s is parent.released_at_s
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


def test_cli_admission_policy_action_on_continuous_resizes_below_the_threshold(tmp_path: Path) -> None:
    jobs = _jobs_file(tmp_path)
    args = ["--jobs", str(jobs), *_COMMON, "--admission-base-threshold-s", "1e9"]

    def n_resized(proc: subprocess.CompletedProcess[str]) -> tuple[int, int]:
        assert proc.returncode == 0, proc.stderr
        summary = json.loads(proc.stdout[proc.stdout.index("{") :])
        return summary["n_resized"], summary["n_resized_up"]

    # No category is ever starved, so only --admission-policy-action-on continuous resizes 'late' (4 -> 8 GPUs, behind
    # the 6-GPU 'm')
    continuous = ["--admission-policy-action-on", "continuous"]
    assert n_resized(_run_cli([*args, "--admission-policy", "jain-fair-thr-resize"])) == (0, 0)
    assert n_resized(_run_cli([*args, "--admission-policy", "jain-fair-thr-resize", *continuous])) == (1, 1)
    refused = _run_cli([*args, "--admission-policy", "jain-fair-hold", *continuous])
    assert refused.returncode != 0 and "jain-fair-hold" in refused.stderr


def test_cli_admission_max_shrink_factor(tmp_path: Path) -> None:
    args = ["--jobs", str(_jobs_file(tmp_path)), *_COMMON, "--admission-policy", "jain-fair-thr-resize"]
    assert _run_cli([*args, "--admission-max-shrink-factor", "4"]).returncode == 0
    refused = _run_cli([*args, "--admission-max-shrink-factor", "0"])
    assert refused.returncode != 0 and "max_shrink_factor" in refused.stderr


def test_cli_flag_writes_resize_columns(tmp_path: Path) -> None:
    jobs, out = _jobs_file(tmp_path), tmp_path / "on.csv"
    proc = _run_cli(
        ["--jobs", str(jobs), *_COMMON, "--admission-policy", "jain-fair-thr-resize", "--admission-base-threshold-s", "10",
         "--out", str(out), "--enable-queue-snapshots"]
    )
    assert proc.returncode == 0, proc.stderr
    summary = json.loads(proc.stdout[proc.stdout.index("{") :])
    assert (summary["admission"], summary["n_resized"]) == ("jain-fair-thr-resize", 1)
    assert (summary["n_resized_up"], summary["n_resized_down"]) == (1, 0)  # 'late' grows from 4 to 8 GPUs
    assert "n_resized_details" not in summary
    (detail,) = json.loads((tmp_path / "on-summary-jain-fair-thr-resize-details.json").read_text())
    policy = detail["admission_policy"]
    assert detail["job_id"] == "late"
    assert (detail["resources"]["category"], policy["resources"]["new_category"]) == ("S", "S")
    assert (detail["resources"]["gpus"], policy["resources"]["new_gpus"]) == (4, 8)
    assert policy["resize"] == "up"
    assert (detail["resources"]["nodes"], policy["resources"]["new_nodes"]) == (1, 1)
    assert "new_throughput" not in policy["resources"]  # no recommender service: no throughput
    assert list(detail)[:2] == ["job_id", "training"]
    assert "output" not in detail
    assert (detail["duration"]["duration_s"], policy["duration"]["new_duration_s"]) == (100.0, pytest.approx(400 / 8, abs=0.5))
    assert "submit_s" not in detail and "start_s" not in detail
    weights = policy["jain"]["jain_weights"]  # category -> weight, only categories with weight > 0
    assert weights and all(w > 0 for w in weights.values())
    assert "target_gpu" not in policy and "target_nodes" not in policy and "admission_time_s" not in policy
    assert policy["capped_reason"] in ("no_shrink", "growth_limit", "none")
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
    assert (late["resized"], late["orig_gpus"], late["new_gpus"]) == ("True", "4", "8")
    assert float(late["orig_duration_s"]) == 100.0 and float(late["new_duration_s"]) == pytest.approx(400 / 8, abs=0.5)
    assert (late["orig_category"], late["new_category"]) == ("S", "S")
    assert late["gpus"] == "8" and float(late["runtime_s"]) == pytest.approx(400 / 8, abs=0.5)
    assert rows["hog"]["resized"] == "False" and rows["hog"]["orig_gpus"] == rows["hog"]["new_gpus"] == "16"


def test_cli_writes_queue_snapshots_only_with_the_flag(tmp_path: Path) -> None:
    # The queue snapshots grow with the queue, so both the CSV and the per-job queue state are opt-in
    jobs = _jobs_file(tmp_path)
    base = ["--jobs", str(jobs), *_COMMON, "--admission-policy", "jain-fair-thr-resize", "--admission-base-threshold-s", "10"]

    off = _run_cli([*base, "--out", str(tmp_path / "off.csv")])
    assert off.returncode == 0, off.stderr
    assert not (tmp_path / "off-summary-queue-snapshots.csv").exists()
    (detail,) = json.loads((tmp_path / "off-summary-jain-fair-thr-resize-details.json").read_text())
    assert "queue_state_before_admission" not in detail
    assert list(detail)[-3:-1] == ["duration", "admission_policy"]

    on = _run_cli([*base, "--out", str(tmp_path / "on.csv"), "--enable-queue-snapshots"])
    assert on.returncode == 0, on.stderr
    (detail,) = json.loads((tmp_path / "on-summary-jain-fair-thr-resize-details.json").read_text())
    assert list(detail)[3:5] == ["duration", "queue_state_before_admission"]
    with (tmp_path / "on-summary-queue-snapshots.csv").open(newline="") as handle:
        snapshots = list(csv.DictReader(handle))
    assert len(snapshots) == 3  # one per job submission


def test_cli_skips_the_details_and_jain_index_json_with_the_flags(tmp_path: Path) -> None:
    # Both files grow with the number of jobs; everything else the run writes stays the same
    jobs = _jobs_file(tmp_path)
    base = ["--jobs", str(jobs), *_COMMON, "--admission-policy", "jain-fair-thr-resize", "--admission-base-threshold-s", "10"]
    on = _run_cli([*base, "--out", str(tmp_path / "on.csv")])
    off = _run_cli([*base, "--out", str(tmp_path / "off.csv"), "--no-write-admission-details", "--no-write-jain-index"])
    assert on.returncode == 0, on.stderr
    assert off.returncode == 0, off.stderr
    assert (tmp_path / "on-summary-jain-fair-thr-resize-details.json").exists()
    assert (tmp_path / "on-summary-jain-index.json").exists()
    assert not (tmp_path / "off-summary-jain-fair-thr-resize-details.json").exists()
    assert not (tmp_path / "off-summary-jain-index.json").exists()
    assert (tmp_path / "off.csv").read_text() == (tmp_path / "on.csv").read_text()
    summary_on, summary_off = (json.loads(p.stdout[p.stdout.index("{") :]) for p in (on, off))
    assert summary_off.pop("avg_jain_index") == pytest.approx(summary_on.pop("avg_jain_index"))
    assert summary_off == summary_on


def test_queue_state_is_recorded_only_with_queue_snapshots() -> None:
    kwargs = {"policy": "consolidated-backfill", "num_nodes": 2, "node_gpus": 8, "admission": "jain-fair-thr-resize",
              "admission_base_threshold_s": 10.0}
    off = schedule(_starvation_jobs(), **kwargs)
    on = schedule(_starvation_jobs(), **kwargs, enable_queue_snapshots=True)
    assert off.cluster.n_resized == on.cluster.n_resized >= 1  # the flag only adds records, the run is the same
    assert off.queue_snapshots == [] and all(r.queue_job_gpus == [] for r in off.jobs)
    assert on.queue_snapshots and any(r.queue_job_gpus for r in on.jobs if r.resized)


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
        "admission_policy: jain-fair-thr-resize\n"
        "admission_base_threshold_s: 10\n"
        "admission_categories:\n  A: 1\n  B: 3\n  C: 9\n"
    )
    proc = _run_cli(["--jobs", str(jobs), *_COMMON, "--config", str(config), "--out", str(out)])
    assert proc.returncode == 0, proc.stderr
    late = _rows(out)["late"]
    assert (late["orig_category"], late["new_category"], late["new_gpus"]) == ("B", "B", "8")


def test_cli_categories_from_separate_yaml_file(tmp_path: Path) -> None:
    jobs, out, cats = _jobs_file(tmp_path), tmp_path / "file.csv", tmp_path / "cats.yaml"
    cats.write_text("A: 1\nB: 3\nC: 9\n")
    proc = _run_cli(
        ["--jobs", str(jobs), *_COMMON, "--admission-policy", "jain-fair-thr-resize", "--admission-base-threshold-s", "10",
         "--admission-categories", str(cats), "--out", str(out)]
    )
    assert proc.returncode == 0, proc.stderr
    assert _rows(out)["late"]["new_category"] == "B"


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
        ["--jobs", str(jobs), *_COMMON, "--admission-policy", "jain-fair-hold", "--admission-base-threshold-s", "10",
         "--out", str(out)]
    )
    assert proc.returncode == 0, proc.stderr
    summary = json.loads(proc.stdout[proc.stdout.index("{") :])
    assert summary["admission"] == "jain-fair-hold"
    assert summary["n_halted"] == 2  # both late jobs would be resized by jain-fair-thr-resize: held, never resized
    rows = _rows(out)
    assert rows["late_xs"]["halted"] == "True"
    assert rows["late_s"]["halted"] == "True"
    assert rows["late_s"]["gpus"] == "4"


def test_cli_rejects_bad_categories_and_policy(tmp_path: Path) -> None:
    jobs, cats = _jobs_file(tmp_path), tmp_path / "bad.yaml"
    cats.write_text("A: 2\nB: 8\n")  # the first category must start at 1
    base = ["--jobs", str(jobs), *_COMMON, "--admission-policy", "jain-fair-thr-resize"]
    bad = _run_cli([*base, "--admission-categories", str(cats)])
    assert bad.returncode == 2 and "must start at 1" in bad.stderr
    missing = _run_cli([*base, "--admission-categories", str(tmp_path / "nope.yaml")])
    assert missing.returncode == 2 and "not found" in missing.stderr
    assert _run_cli(["--jobs", str(jobs), *_COMMON, "--admission-policy", "bogus"]).returncode == 2

# ---------------------------------------------------------------- recommendation service integration helpers


def _admit_job0(policy: JainFairThrResize) -> tuple[int, float]:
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
    from kavier.sdk.cluster.core.admission.recommender import Recommendation as ServiceRecommendation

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


def test_service_answer_that_can_never_start_keeps_the_job_size() -> None:
    from kavier.sdk.cluster.core.admission.recommender import Recommendation as ServiceRecommendation

    def mock_recommend(_req):
        return ServiceRecommendation(gpus=4, nodes=1, duration_s=321.0, est_duration_linear_s=500.0)

    policy = _on([1 / 3, 1 / 3, 1 / 3])
    policy.cluster_capacity_gpus = 64
    policy.service_recommend_fn = mock_recommend
    policy.job_specs = {0: _valid_job_spec("j0", 20, 1, 100.0)}
    # The service answers 4 GPUs, but 4 GPUs can never start (e.g. above the VC quota): the job keeps its 20 GPUs
    assert policy.admit(1.0, 0, 20, 100.0, [(8, 0.0)], [12, 20], lambda g: g != 4) == (20, 100.0)
    assert policy.recommendation_fallback_reason[0] == "infeasible-size"
    assert 0 not in policy.resizes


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
    """A recommendation client without HTTP: /policies/jain-fair answers ``best`` (None: no valid size),
    /predictions/duration a duration."""

    def __init__(self, best: object | None) -> None:
        self.best = best
        self.last_fallback_reason: str | None = None
        self.duration_requests: list = []

    def recommend_jain_fair(self, request: object) -> object | None:
        self.last_fallback_reason = None if self.best is not None else "no-valid-size"
        return self.best

    def predict_duration(self, request):  # noqa: ANN001, ANN201
        from kavier.sdk.cluster.core.admission.recommender import Recommendation as ServiceRecommendation

        self.duration_requests.append(request)
        return ServiceRecommendation(gpus=request.target_gpus, nodes=1, duration_s=321.0)


def _policy_with_sizing_client(client: _SizingClient) -> JainFairThrResize:
    policy = _on([1 / 3, 1 / 3, 1 / 3])
    policy.cluster_capacity_gpus = 64
    policy.service_recommend_fn = client.predict_duration
    policy.job_specs = {0: _valid_job_spec("j0", 20, 1, 100.0)}
    return policy


@pytest.mark.parametrize(
    ("throughput", "orig_throughput", "sent"),
    [
        (12.5, 40.0, 40.0),  # both known: both go to /predictions/duration
        (12.5, None, None),  # the original's is unknown: /predictions/duration looks it up
        # the new size's is unknown: /predictions/duration looks up both, so they come from the same values
        (None, 40.0, None),
    ],
)
def test_duration_request_carries_the_original_throughput_from_the_same_recommend_answer(
    throughput: float | None, orig_throughput: float | None, sent: float | None
) -> None:
    from kavier.sdk.cluster.core.admission.recommender import BestCandidate

    client = _SizingClient(BestCandidate(4, 1, throughput, 0.9, 0.0, orig_throughput=orig_throughput))
    policy = _policy_with_sizing_client(client)
    assert _admit_job0(policy) == (4, 321.0)
    (request,) = client.duration_requests
    assert (request.target_gpus, request.new_throughput, request.orig_throughput) == (4, throughput, sent)


def test_no_valid_size_from_recommend_keeps_the_job_and_records_the_skip() -> None:
    from kavier.sdk.cluster.core.admission.recommender import BestCandidate

    # The service checks the sizes (e.g. against the job's minimum GPUs) and finds none valid: the job keeps its 20 GPUs
    # instead of the fairest size, and /predictions/duration is never asked.
    client = _SizingClient(None)
    policy = _policy_with_sizing_client(client)
    policy.queue_snapshots = []  # what enable_queue_snapshots does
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
    policy = JainFairHold(
        base_threshold_s=10.0, categories=SML, cluster_capacity_gpus=64, service_recommend_fn=client.predict_duration,
        job_specs=_TRACE_SPECS,
    )
    policy.job_specs = {0: _valid_job_spec("j0", 20, 1, 100.0)}
    policy.policy_action_enabled = True
    policy.weights = [1 / 3, 1 / 3, 1 / 3]
    policy._queue_at_check = [(8, 0.0)]
    assert policy.should_halt(0, 20) is False
    assert client.duration_requests == []


def _hold_policy_with_service(answer_gpus: int | None, calls: list) -> JainFairHold:
    from kavier.sdk.cluster.core.admission.recommender import Recommendation as ServiceRecommendation

    def mock_recommend(req):
        calls.append(req)
        return None if answer_gpus is None else ServiceRecommendation(gpus=answer_gpus, nodes=1, duration_s=321.0)

    policy = JainFairHold(
        base_threshold_s=10.0, categories=SML, cluster_capacity_gpus=64, service_recommend_fn=mock_recommend,
        job_specs=_TRACE_SPECS,
    )
    policy.job_specs = {0: _valid_job_spec("j0", 20, 1, 100.0)}
    policy.policy_action_enabled = True
    policy.weights = [1 / 3, 1 / 3, 1 / 3]
    policy._queue_at_check = [(8, 0.0)]  # as in `_admit_job0`: the policy's own choice for the 20-GPU job is 8, so it asks the service
    return policy


@pytest.mark.parametrize(("answer", "held"), [(4, True), (32, True), (20, False), (None, False)])
def test_hold_asks_the_recommender_and_holds_a_job_whose_size_would_change(answer: int | None, held: bool) -> None:
    # The service's answer decides: a smaller (4) or a larger (32) size than the 20 GPUs asked holds the job, the same
    # size (20) or no answer (jain-fair-thr-resize would skip the resize) lets it in. The job is never resized.
    calls: list = []
    policy = _hold_policy_with_service(answer, calls)
    assert policy.should_halt(0, 20) is held
    assert len(calls) == 1 and calls[0].orig_gpus == 20
    assert policy.admit(1.0, 0, 20, 100.0, [(8, 0.0)], [12], _anything) == (20, 100.0)
    assert policy.resizes == {}


def test_memoization_same_request_calls_once() -> None:
    from kavier.sdk.cluster.core.admission.recommender import Recommendation as ServiceRecommendation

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
    from kavier.sdk.cluster.core.admission.recommender import Recommendation as ServiceRecommendation

    calls = []

    def mock_recommend(req):
        calls.append(req)
        if req.target_gpus == 8:
            return ServiceRecommendation(gpus=6, nodes=1, duration_s=300.0)
        return ServiceRecommendation(gpus=16, nodes=2, duration_s=150.0)

    policy = JainFairThrResize(categories=SML, cluster_capacity_gpus=64, job_specs=_TRACE_SPECS)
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

    # Second state: pending 24 L GPUs (share 40) -> arriving 10-GPU job grows. The 2x growth limit allows at most
    # 20 GPUs, so the target is 16 (the largest candidate under it).
    policy.weights = [0.5, 0.5, 0.6]
    policy.job_specs = {0: _valid_job_spec("j0", 10, 1, 100.0)}
    res2 = policy.admit(2.0, 0, 10, 100.0, [(24, 0.0)], [9], _anything)
    assert res2 == (16, 150.0)
    assert len(calls) == 2
    assert calls[1].target_gpus == 16 and calls[0].target_gpus == 8


def test_flip_between_up_and_down_triggers_new_request() -> None:
    from kavier.sdk.cluster.core.admission.recommender import Recommendation as ServiceRecommendation

    calls = []

    def mock_recommend(req):
        calls.append(req)
        return ServiceRecommendation(gpus=8, nodes=1, duration_s=100.0)

    policy = JainFairThrResize(categories=SML, cluster_capacity_gpus=64, job_specs=_TRACE_SPECS)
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
    assert proc.returncode == 2 and "jain-fair-thr-resize" in proc.stderr


@pytest.mark.parametrize(
    "admission", ["jain-fair-oom-resize", "jain-fair-oom-resize-count-penalty"])
def test_cli_jain_fair_oom_resize_requires_the_recommender_url(tmp_path: Path, admission: str) -> None:
    jobs = tmp_path / "jobs.csv"
    jobs.write_text("job_id,submit_s,gpus,duration_s,nodes\nj1,0,4,100,1\n")
    proc = _run_cli(["--jobs", str(jobs), *_COMMON, "--admission-policy", admission])
    assert proc.returncode == 2 and f"{admission} needs --admission-recommender-url" in proc.stderr


@pytest.mark.parametrize(
    ("minimum", "expected"),
    [
        (None, {"min_gpus": None, "new_gpus": 8}),  # no answer: the fairest size
        (16, {"min_gpus": 16, "new_gpus": 16}),  # the fairest size at or above the minimum
        (32, {"min_gpus": 32, "skipped": True}),  # above the largest candidate (16, the largest request): kept
    ],
)
def test_cli_jain_fair_oom_resize_with_the_service(tmp_path: Path, minimum: int | None, expected: dict) -> None:
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    paths: list[str] = []

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, *args: object) -> None:
            pass

        def _answer(self, body: dict) -> None:
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps(body).encode("utf-8"))

        def do_GET(self) -> None:  # noqa: N802
            self._answer({"status": "ok"})

        def do_POST(self) -> None:  # noqa: N802
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            paths.append(self.path)
            if self.path == "/predictions/duration":  # 1.5 times the linear duration, so the test tells them apart
                new = req["admission_policy"]
                linear = req["output"]["duration_s"] * req["resources"]["gpus"] / new["new_gpus"]
                self._answer({
                    "job_id": req["job_id"], "recommended": True, "gpus": new["new_gpus"], "nodes": new["new_nodes"],
                    "est_duration_s": 1.5 * linear, "est_duration_linear_s": linear,
                })
                return
            assert req["selection_rule"] == "fairest"  # not the --admission-selection-rule
            kept = [c for c in req["candidates"] if c["gpus"] >= (minimum or 1)]
            best = max(kept, key=lambda c: c["jain_index"], default=None)
            answer = {"job_id": req["job_id"], "recommended": best is not None, "min_gpus": minimum}
            if best is not None:
                answer |= {**best, "nodes": 1, "throughput": None, "throughput_gain": 0.0}
            self._answer(answer)

    server = HTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        jobs = tmp_path / "jobs.csv"
        jobs.write_text(  # at t=100 'm' has waited too long, so 'late' is sized (fairness alone grows it to 8 GPUs)
            "job_id,submit_s,gpus,duration_s,nodes,metadata.model_name,metadata.method,metadata.tokens_per_sample,metadata.batch_size\n"
            "hog,0,16,1000,2,m,f,100,8\n"
            "m,1,6,10,1,m,f,100,8\n"
            "late,100,4,100,1,m,f,100,8\n"
        )
        proc = _run_cli([
            "--jobs", str(jobs), *_COMMON, "--admission-policy", "jain-fair-oom-resize",
            "--admission-base-threshold-s", "10", "--admission-recommender-url", f"http://127.0.0.1:{server.server_address[1]}",
            "--admission-selection-rule", "min_based_most_efficient_among_fairest", "--out", str(tmp_path / "out.csv"),
        ])
        assert proc.returncode == 0, proc.stderr
        (late,) = json.loads((tmp_path / "out-summary-jain-fair-oom-resize-details.json").read_text())
        policy = late["admission_policy"]
        assert late["job_id"] == "late" and policy["min_gpus"] == expected["min_gpus"]
        if expected.get("skipped"):
            assert paths == ["/policies/jain-fair"]  # no size is left, so there is no duration to ask for
            assert policy["skipped"] is True and policy["recommendation_fallback_reason"] == "no-valid-size"
        else:
            assert paths == ["/policies/jain-fair", "/predictions/duration"]
            assert policy["resources"]["new_gpus"] == expected["new_gpus"]
            assert policy["duration"]["new_duration_s"] == 1.5 * 100 * 4 / expected["new_gpus"]  # the service's
    finally:
        server.shutdown()
        server.server_close()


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
            if self.path == "/policies/jain-fair":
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
            elif self.path == "/predictions/duration":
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
            "--jobs", str(jobs), *_COMMON, "--admission-policy", "jain-fair-thr-resize", "--admission-base-threshold-s", "10",
            "--admission-recommender-url", f"http://127.0.0.1:{port}",
            "--out", str(out),
        ])
        assert proc.returncode == 0, proc.stderr
        summary = json.loads(proc.stdout[proc.stdout.index("{") :])
        assert summary["admission"] == "jain-fair-thr-resize"
        assert summary["recommender"] == "service"
        assert summary["recommender_url"] == f"http://127.0.0.1:{port}"
        # POST /policies/jain-fair (size) + POST /predictions/duration (duration)
        assert summary["recommender_requests"] == 2
        assert summary["recommender_answered"] == 2
        assert summary["recommender_no_recommendation"] == 0

        details = json.loads((tmp_path / "out-summary-jain-fair-thr-resize-details.json").read_text())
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
        # the throughput of the chosen size goes on to /predictions/duration
        assert received[0]["new_throughput"] == 12.5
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
            if self.path == "/policies/jain-fair":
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
            "--jobs", str(jobs), *_COMMON, "--admission-policy", "jain-fair-thr-resize", "--admission-base-threshold-s", "10",
            "--admission-recommender-url", url,
            "--admission-selection-rule", "pick_most_efficient_among_fairest",
            "--admission-min-efficiency-ratio", "0.2",
            "--out", str(tmp_path / "out.csv"),
        ])
        assert proc.returncode == 0, proc.stderr
        assert bodies["/policies/jain-fair"]["selection_rule"] == "pick_most_efficient_among_fairest"
        assert bodies["/policies/jain-fair"]["min_efficiency_ratio"] == 0.2
        assert bodies["/policies/jain-fair"]["scheduling_policy"] == "backfill"  # _COMMON uses consolidated-backfill
        assert bodies["/predictions/duration"]["scheduling_policy"] == "backfill"
        assert "selection_rule" not in bodies["/predictions/duration"]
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
            if self.path == "/policies/jain-fair":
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
            "--jobs", str(jobs), *_COMMON, "--admission-policy", "jain-fair-thr-resize", "--admission-base-threshold-s", "10",
            "--admission-recommender-url", url,
            "--admission-recommender-flags", "--max-shrink-slowdown 1.5 --x 'a b'",  # split like a shell command line
            "--out", str(tmp_path / "out.csv"),
        ])
        assert proc.returncode == 0, proc.stderr
        assert bodies["/policies/jain-fair"]["flags"] == ["--max-shrink-slowdown", "1.5", "--x", "a b"]
        assert "flags" not in bodies["/predictions/duration"]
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
        (None, "fallback", "service-error"),  # POST /policies/jain-fair fails (HTTP 500)
        ({"recommended": False}, "fail", "no-valid-size"),  # POST /policies/jain-fair has no valid size for the job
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
            if self.path == "/policies/jain-fair" and recommend_answer is not None:
                req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"job_id": req["job_id"], **recommend_answer}).encode("utf-8"))
            elif self.path in ("/policies/jain-fair", "/predictions/duration"):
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
            "--jobs", str(jobs), *_COMMON, "--admission-policy", "jain-fair-thr-resize", "--admission-base-threshold-s", "10",
            "--admission-recommender-url", f"http://127.0.0.1:{port}",
            "--admission-recommender-on-error", on_error,
            "--out", str(out),
        ])
        assert proc.returncode == 0, proc.stderr
        summary = json.loads(proc.stdout[proc.stdout.index("{") :])
        assert summary["admission"] == "jain-fair-thr-resize"
        assert summary["recommender"] == "service"
        # Only POST /policies/jain-fair: with no size from it, the job keeps its size and /predictions/duration is never
        # asked
        assert summary["recommender_requests"] == 1
        assert summary["recommender_answered"] == 0
        assert summary["recommender_fallbacks"]["service-error"] == (1 if recommend_answer is None else 0)
        assert summary["recommender_no_recommendation"] == (0 if recommend_answer is None else 1)

        assert summary["n_resized"] == 0
        assert _rows(out)["late"]["gpus"] == "4"  # the job runs with the size it asked for

        details = json.loads((tmp_path / "out-summary-jain-fair-thr-resize-details.json").read_text())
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
    res_high = schedule(jobs, admission="jain-fair-thr-resize", admission_trigger_hol_blocked_jobs=5, **kw)
    assert not any(r.resized for r in res_high.jobs)

    # With threshold = 0 blocked jobs: starvation condition triggers -> late12 gets resized
    res_low = schedule(jobs, admission="jain-fair-thr-resize", admission_trigger_hol_blocked_jobs=0, **kw)
    assert any(r.resized for r in res_low.jobs)


def test_continuous_keeps_the_action_on_without_a_starved_category() -> None:
    from kavier.sdk.cluster.core.admission.base import BaseAdmission

    # Two S jobs (threshold 10 * 8 = 80 s). At t=20 they waited 20 s and 10 s, so no category is starved.
    pending = [(4, 0.0), (2, 10.0)]
    policy = BaseAdmission(base_threshold_s=10.0, categories=SML, continuous=True)
    assert policy.policy_action_enabled  # on before the first arrival too
    policy.check_hol_blocking(now=20.0, pending=pending)
    assert policy.policy_action_enabled
    assert policy.dominant_category is None
    policy.check_starvation(now=20.0, pending=pending)
    assert policy.policy_action_enabled

    # The dominant category is still recorded once S is starved (1000 s > 80 s, all of the waiting)
    policy.check_hol_blocking(now=1000.0, pending=pending)
    assert policy.policy_action_enabled
    assert policy.dominant_category == "S"


@pytest.mark.parametrize("policy", POLICIES)
def test_continuous_resizes_every_arrival_below_the_threshold(policy: str) -> None:
    # The threshold is so high that no category is ever starved, so without continuous nothing changes (see
    # test_policy_dormant_below_threshold_changes_nothing). With continuous every arrival is sized, with near-equal
    # weights (wait + 1e9 each). The hog fills the cluster until t=1000, so the other jobs all wait:
    # - hog and xs arrive to an empty queue: every size gives a Jain index of 1, so they keep their size.
    # - m (6 GPUs) queues behind xs (2 GPUs): 2 GPUs gives Jain([2, 2]) = 1, so it shrinks (10 s -> 30 s).
    # - late (3 GPUs) queues behind both 2-GPU jobs: 2 GPUs again (100 s -> 150 s).
    kw = {"policy": policy, "num_nodes": 2, "node_gpus": 8, "admission": "jain-fair-thr-resize", "admission_base_threshold_s": 1e9}
    assert not any(r.resized for r in schedule(_starvation_jobs(), **kw).jobs)
    result = schedule(_starvation_jobs(), admission_policy_action_on="continuous", **kw)
    resized = {r.job_id: (r.orig_gpus, r.gpus, r.runtime_s) for r in result.jobs if r.resized}
    assert resized == {"m": (6, 2, 30.0), "late": (3, 2, 150.0)}


@pytest.mark.parametrize("policy", POLICIES)
def test_max_shrink_factor_reaches_the_policy(policy: str) -> None:
    # The run of test_continuous_resizes_every_arrival_below_the_threshold with a 2x shrink limit. 'm' may not go
    # below 3 GPUs, so it gets 4 instead of 2 (10 s -> 15 s). 'late' then sits between the 2-GPU and the 4-GPU job
    # and keeps its 3 GPUs.
    result = schedule(
        _starvation_jobs(), policy=policy, num_nodes=2, node_gpus=8, admission="jain-fair-thr-resize",
        admission_base_threshold_s=1e9, admission_policy_action_on="continuous", admission_max_shrink_factor=2,
    )
    resized = {r.job_id: (r.orig_gpus, r.gpus, r.runtime_s, r.capped_reason) for r in result.jobs if r.resized}
    assert resized == {"m": (6, 4, 15.0, "shrink_limit")}


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("admission", ["jain-fair-thr-resize", "jain-fair-oom-resize"])
def test_action_on_continuous_resizes_without_queue_contention(admission: str, policy: str) -> None:
    # The threshold is never reached, so only continuous resizes jobs
    def run(**kw: str) -> list[bool]:
        recommend = _FairestClient(1).predict_duration if "oom" in admission else None
        result = schedule(_starvation_jobs(), policy=policy, num_nodes=2, node_gpus=8, admission=admission,
                          admission_base_threshold_s=1e9, admission_recommend=recommend, **kw)
        return [r.resized for r in result.jobs]

    assert not any(run())
    assert any(run(admission_policy_action_on="continuous"))


@pytest.mark.parametrize(
    "admission",
    ["jain-fair-thr-resize-continuous", "jain-fair-oom-resize-continuous", "alpha-fair-thr-resize-continuous"])
def test_the_old_continuous_policy_names_are_refused(admission: str) -> None:
    with pytest.raises(ValueError, match="admission must be one of"):
        schedule(_starvation_jobs(), num_nodes=2, node_gpus=8, admission=admission)


def test_an_unknown_action_on_is_refused() -> None:
    with pytest.raises(ValueError, match="admission_policy_action_on"):
        schedule(
            _starvation_jobs(), num_nodes=2, node_gpus=8, admission="jain-fair-thr-resize",
            admission_policy_action_on="always",
        )


def test_continuous_is_refused_with_the_hold_policy() -> None:
    # Hold releases its held jobs only when the action turns off, which never happens with continuous
    with pytest.raises(ValueError, match="jain-fair-hold"):
        JainFairHold(job_specs=_TRACE_SPECS, continuous=True)
    with pytest.raises(ValueError, match="jain-fair-hold"):
        schedule(
            _starvation_jobs(), num_nodes=2, node_gpus=8, admission="jain-fair-hold",
            admission_policy_action_on="continuous",
        )


class _FairestClient:
    """A recommendation client without HTTP: /policies/jain-fair answers the fairest size at or above ``minimum``
    (None: no minimum), as the service's ``fairest`` rule does, or fails.

    /predictions/duration answers ``duration_s`` (None: no estimate, so the policy rescales linearly), or fails with
    ``duration_fails``."""

    def __init__(
        self, minimum: int | None, fails: bool = False, duration_s: float | None = None, duration_fails: bool = False
    ) -> None:
        self.minimum, self.fails = minimum, fails
        self.duration_s, self.duration_fails = duration_s, duration_fails
        self.requests: list = []  # /policies/jain-fair
        self.duration_requests: list = []
        self.last_fallback_reason: str | None = None
        self.last_min_gpus: int | None = None

    def recommend_jain_fair(self, request):  # noqa: ANN001, ANN201
        from kavier.sdk.cluster.core.admission.recommender import BestCandidate

        assert request.selection_rule == "fairest"
        self.requests.append(request)
        self.last_fallback_reason = self.last_min_gpus = None
        if self.fails:  # what the client does after an error with on_error="fallback"
            self.last_fallback_reason = "unavailable"
            return None
        self.last_min_gpus = self.minimum
        kept = [(gpus, jain) for gpus, jain in request.candidates if gpus >= (self.minimum or 1)]
        if not kept:
            self.last_fallback_reason = "no-valid-size"
            return None
        gpus, jain = min(kept, key=lambda c: (-round(c[1], 12), abs(c[0] - request.orig_gpus), c[0]))
        return BestCandidate(gpus, 1, None, jain, 0.0)

    def predict_duration(self, request):  # noqa: ANN001, ANN201
        from kavier.sdk.cluster.core.admission.recommender import Recommendation as ServiceRecommendation

        self.duration_requests.append(request)
        if self.duration_fails:
            self.last_fallback_reason = "unavailable"
            return None
        return ServiceRecommendation(gpus=request.target_gpus, nodes=1, duration_s=self.duration_s)


def _oom_only_policy(
    client: object | None, job_specs: dict | None = None, cls: type[JainFairThrResize] | None = None
) -> JainFairThrResize:
    from kavier.sdk.cluster.core.admission import JainFairOomResize

    policy = (cls or JainFairOomResize)(
        categories=SML, cluster_capacity_gpus=1 << 20, recommend=getattr(client, "predict_duration", None),
        job_specs=job_specs or {**_TRACE_SPECS, 0: _valid_job_spec("j0"), 1: _valid_job_spec("j1")},
    )
    policy.policy_action_enabled = True
    policy.weights = [1 / 3, 1 / 3, 1 / 3]
    policy.check_starvation = lambda *args, **kwargs: None  # type: ignore[method-assign]
    policy.check_hol_blocking = lambda *args, **kwargs: None  # type: ignore[method-assign]
    return policy


# A 20-GPU job with 8 GPUs pending and equal weights. By fairness alone it gets 8 GPUs (Jain 1.0), then 16 (0.9),
# 20 (0.84) and 32 (0.74). The growth limit (2x) caps it at 40 GPUs.
def test_jain_fair_oom_resize_without_a_minimum_sizes_by_fairness_alone() -> None:
    assert _admit_job0(_oom_only_policy(None)) == (8, 250.0)  # no service
    client = _FairestClient(None)  # the service knows no minimum
    policy = _oom_only_policy(client)
    assert _admit_job0(policy) == (8, 250.0)  # /predictions/duration has no estimate either: rescaled linearly
    assert policy.min_gpus == {0: None} and policy.recommendation_source[0] == "service"
    assert [r.target_gpus for r in client.duration_requests] == [8]


@pytest.mark.parametrize("cls", [JainFairOomResize, JainFairOomResizeCountPenalty])
def test_jain_fair_oom_resize_drops_the_sizes_below_the_minimum_and_takes_the_duration_from_the_service(
    cls: type[JainFairThrResize],
) -> None:
    client = _FairestClient(16, duration_s=150.0)
    policy = _oom_only_policy(client, cls=cls)
    assert _admit_job0(policy) == (16, 150.0)  # the fairest size at or above 16 GPUs
    (sizing,) = client.requests
    assert (sizing.training["model_name"], sizing.orig_gpus) == ("granite-3.1-8b-instruct", 20)
    # all the sizes up to the growth limit: the service drops the ones below the minimum
    assert [gpus for gpus, _ in sizing.candidates] == [1, 2, 4, 8, 16, 20, 32]
    (request,) = client.duration_requests
    # The fairest rule gives no throughputs, so none are sent: /predictions/duration looks them up for both sizes
    assert (request.orig_gpus, request.target_gpus) == (20, 16)
    assert (request.new_throughput, request.orig_throughput) == (None, None)
    assert policy.min_gpus == {0: 16}
    assert policy.capped_reasons[0] == "below_min_gpus"  # fairness alone would give 8 GPUs
    assert policy.recommendation_source[0] == "service" and policy.recommendation_used == {0}


def test_jain_fair_oom_resize_rescales_linearly_when_the_service_has_no_duration() -> None:
    assert _admit_job0(_oom_only_policy(_FairestClient(16))) == (16, 125.0)  # 100 s * 20 / 16


def test_jain_fair_oom_resize_drops_the_jobs_own_size_below_the_minimum() -> None:
    # 20 GPUs is fairer than 32, but below the minimum: the job grows to 32 GPUs
    assert _admit_job0(_oom_only_policy(_FairestClient(32))) == (32, 62.5)


@pytest.mark.parametrize(("client", "reason"), [
    (_FairestClient(64), "no-valid-size"),  # no size between the minimum and the growth limit (40 GPUs)
    (_FairestClient(4, fails=True), "unavailable"),  # the request failed: no size is used without the check
    (_FairestClient(4, duration_fails=True), "unavailable"),  # /predictions/duration failed: as in jain-fair-thr-resize
])
def test_jain_fair_oom_resize_keeps_the_job_when_no_size_is_left_or_the_request_fails(
    client: _FairestClient, reason: str
) -> None:
    policy = _oom_only_policy(client)
    assert _admit_job0(policy) == (20, 100.0)
    assert policy.resizes == {} and policy.resize_skipped == {0}
    assert (policy.recommendation_source[0], policy.recommendation_fallback_reason[0]) == ("fallback", reason)
    # the minimum is kept for the details JSON, also when no size is left
    assert policy.min_gpus == {0: None if client.fails else client.minimum}


def test_jain_fair_oom_resize_does_not_ask_without_the_training_fields() -> None:
    incomplete = _valid_job_spec("j0")
    del incomplete["metadata"]["metadata.batch_size"]
    client = _FairestClient(16)
    client.last_min_gpus = 16  # left by an earlier job
    policy = _oom_only_policy(client, {**_TRACE_SPECS, 0: incomplete})
    assert _admit_job0(policy) == (8, 250.0)
    assert client.requests == [] and policy.min_gpus == {0: None}


@pytest.mark.parametrize(
    "admission", ["jain-fair-oom-resize", "jain-fair-oom-resize-count-penalty"])
def test_jain_fair_oom_resize_needs_the_service(admission: str) -> None:
    with pytest.raises(ValueError, match=f"{admission}.*admission_recommend"):
        schedule([{"submit_s": 0.0, "gpus": 1, "duration_s": 1.0, "nodes": 1, "job_id": "a"}],
                 num_nodes=1, node_gpus=8, admission=admission)


def test_policy_without_the_gpus_of_any_job_is_rejected_at_the_start() -> None:
    with pytest.raises(ValueError, match="job_specs must give the GPUs of at least one job"):
        JainFairThrResize(categories=SML)


def test_candidates_are_powers_of_two_up_to_the_largest_request_in_the_trace() -> None:
    from kavier.sdk.cluster.core.admission import JainFairOomResize

    specs = {0: {"gpus": 2}, 1: {"gpus": 24}}
    for cls in (JainFairThrResize, JainFairOomResize):
        policy = cls(categories=SML, cluster_capacity_gpus=1 << 20, job_specs=specs)
        assert policy._candidate_gpus(0, 4) == [1, 2, 4, 8, 16]  # 32 is above the largest request (24)
        assert policy._candidate_gpus(0, 6) == [1, 2, 4, 6, 8, 16]  # the job's own size is always a candidate


def test_candidates_stop_at_the_largest_request_of_the_job_vc() -> None:
    specs = {0: {"gpus": 4, "vc": "a"}, 1: {"gpus": 32, "vc": "b"}, 2: {"gpus": 2, "vc": "a"}, 3: {"gpus": 8, "vc": ""}}
    policy = JainFairThrResize(categories=SML, cluster_capacity_gpus=1 << 20, job_specs=specs)
    assert policy._candidate_gpus(2, 2) == [1, 2, 4]  # VC a asks for at most 4 GPUs
    assert policy._candidate_gpus(0, 4) == [1, 2, 4]
    assert policy._candidate_gpus(1, 4) == [1, 2, 4, 8, 16, 32]
    assert policy._candidate_gpus(3, 8) == [1, 2, 4, 8]  # the jobs without a VC form one group
    assert policy.max_requested_gpus == 32


def test_candidates_ignore_the_requests_of_jobs_without_training_metadata() -> None:
    """Such a job is never resized (e.g. an external job without an IBM match), so its size must not widen the candidates."""
    from kavier.sdk.cluster.core.admission import JainFairOomResize

    no_training = {"gpus": 928, "metadata": {f"metadata.{field}": "" for field in TRAINING_FIELDS}}
    specs = {0: _valid_job_spec("a", orig_gpus=8), 1: _valid_job_spec("b", orig_gpus=64), 2: no_training}
    for cls in (JainFairThrResize, JainFairOomResize):
        policy = cls(categories=SML, cluster_capacity_gpus=1 << 20, job_specs=specs)
        assert policy.max_requested_gpus == 64
        assert policy._candidate_gpus(0, 8) == [1, 2, 4, 8, 16, 32, 64]

    # No job has training metadata, so none is resized: the largest request of all is kept
    policy = JainFairThrResize(categories=SML, cluster_capacity_gpus=1 << 20, job_specs={0: no_training})
    assert policy.max_requested_gpus == 928


@pytest.mark.parametrize(
    ("cls_name", "power"),
    [
        ("JainFairThrResizeCountPenalty", 1),
        ("JainFairThrResizeCountPenaltySquare", 2),
        ("JainFairOomResizeCountPenalty", 1),  # jain-fair-oom-resize-count-penalty: the count penalty weights
    ],
)
def test_count_penalty_weight_is_wait_share_over_count_share(cls_name: str, power: int) -> None:
    cls = getattr(admission_module, cls_name)
    policy = cls(base_threshold_s=10.0, categories=SML, cluster_capacity_gpus=1 << 20, job_specs=_TRACE_SPECS)
    # 3 S jobs and 1 L job pending, all waiting 100 s: the percentile waits are [100, 0, 100] (M is empty)
    policy.check_starvation(100.0, [(2, 0.0, 0)] * 3 + [(24, 0.0, 0)])
    wait_share = [110 / 230, 10 / 230, 110 / 230]  # (wait_c + eps) / (total_wait + K * eps)
    # M has no pending jobs, so it keeps its wait share
    assert policy.weights == pytest.approx(
        [wait_share[0] / (3 / 4) ** power, wait_share[1], wait_share[2] / (1 / 4) ** power]
    )


def test_cli_jain_fair_thr_resize_count_penalty_square_writes_its_own_details_file(tmp_path: Path) -> None:
    jobs, out = _jobs_file(tmp_path), tmp_path / "square.csv"
    proc = _run_cli(
        ["--jobs", str(jobs), *_COMMON, "--admission-policy", "jain-fair-thr-resize-count-penalty-square",
         "--admission-base-threshold-s", "10", "--out", str(out)]
    )
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout[proc.stdout.index("{") :])["admission"] == "jain-fair-thr-resize-count-penalty-square"
    assert (tmp_path / "square-summary-jain-fair-thr-resize-count-penalty-square-details.json").exists()


# ---------------------------------------------------------------- jobs with empty training metadata


_EMPTY_TRAINING = {
    "metadata.model_name": "",
    "metadata.method": "",
    "metadata.tokens_per_sample": "",
    "metadata.batch_size": "",
}


def _unreachable_service():
    """The bound ``predict_duration`` of a client whose service does not exist: any request to it raises an error."""
    from kavier.sdk.cluster.core.admission.recommender import RecommendationClient

    return RecommendationClient("http://127.0.0.1:1", timeout_s=0.5, on_error="fail").predict_duration


@pytest.mark.parametrize("admission", ["jain-fair-thr-resize", "jain-fair-thr-resize-count-penalty", "jain-fair-thr-resize-count-penalty-square"])
@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("with_service", [True, False])
def test_fair_gpu_lets_jobs_with_empty_training_metadata_pass(admission: str, policy: str, with_service: bool) -> None:
    # Same trace as the hold tests: jain-fair-thr-resize grows both late jobs, unless their training metadata is empty.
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
    result = schedule(jobs, admission="jain-fair-hold", admission_recommend=_unreachable_service(), **kw)
    rec = {r.job_id: r for r in result.jobs}
    assert {j for j, r in rec.items() if r.halted} == {"late_s", "late_xs"}  # as without a service
    assert rec["late_s"].released_at_s >= 1000.0
    assert not any(r.resized for r in result.jobs)


@pytest.mark.parametrize("admission", ["jain-fair-thr-resize", "jain-fair-thr-resize-count-penalty", "jain-fair-thr-resize-count-penalty-square", "jain-fair-hold"])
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


@pytest.mark.parametrize("admission", ["jain-fair-thr-resize", "jain-fair-thr-resize-count-penalty", "jain-fair-thr-resize-count-penalty-square", "jain-fair-hold"])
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
    "admission",
    [
        "jain-fair-thr-resize", "jain-fair-thr-resize-count-penalty", "jain-fair-thr-resize-count-penalty-square", "jain-fair-oom-resize",
        "jain-fair-oom-resize-count-penalty", "jain-fair-hold",
    ],
)
@pytest.mark.parametrize("policy", POLICIES)
def test_zero_second_jobs_with_training_metadata_skip_the_service(admission: str, policy: str) -> None:
    # Only the 0-second job has training metadata here. It asks for 4 GPUs like 'late_s', which jain-fair-thr-resize would grow.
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
        admission="jain-fair-hold",
        admission_base_threshold_s=10.0,
        admission_max_growth_factor=-1,
    )
    assert {r.job_id for r in result.jobs if r.halted} == {"late_s", "late_xs"}  # the other jobs are still held


def test_only_the_jobs_with_empty_training_metadata_skip_the_service() -> None:
    from kavier.sdk.cluster.core.admission.recommender import Recommendation as ServiceRecommendation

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
