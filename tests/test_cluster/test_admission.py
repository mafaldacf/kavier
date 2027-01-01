"""Admission policies in the simulator: the four scheduling policies, one policy per VC, and the CLI / YAML config.

The tests that need no simulator are in internal/admission/tests of the parent repository.

Oracles are hand-derived (see each test), not copied from a run.
"""

from __future__ import annotations

import csv
import json
import random
import subprocess
import sys
import threading
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import pytest
from admission_fakes import (
    _EMPTY_TRAINING,
    _TRACE_SPECS,
    _DurationClient,
    _pin_policy_constants,  # noqa: F401  (autouse fixture)
    _unreachable_recommender,
    _valid_job_spec,
)

from admission_policies import (
    JainFairHold,
    ResizingPolicy,
)
from admission_policies.recommender import Recommendation
from kavier.sdk.cluster import schedule as simulator_schedule
from kavier.sdk.cluster.core import engine
from kavier.sdk.cluster.facade import ClusterSimResult

POLICIES = ["distributed-fcfs", "distributed-backfill", "consolidated-fcfs", "consolidated-backfill"]


def schedule(jobs: list, **options: Any) -> ClusterSimResult:
    """The simulator with a recommender that sizes by fairness alone, unless the test gives its own.

    It gives no duration, so the policy rescales it linearly."""
    if options.get("admission", "none") != "none":
        client = _DurationClient(lambda request: Recommendation(gpus=request.target_gpus))
        options.setdefault("admission_recommender_client", client)
    return simulator_schedule(jobs, **options)


# ---------------------------------------------------------------- kernels


def _starvation_jobs() -> list[dict]:
    """Cluster 2 nodes x 8 = 16 GPUs. A 16-GPU 'hog' (M) runs until t=1000. A 2-GPU (XS) and a 6-GPU (S)
    job queue behind it from t=1. A 3-GPU (S) job arrives at t=100 with a 10 s threshold.

    At t=100 XS and S are starved, so jain-fair-thr-resize resizes the late job. Its candidates are 1, 2, 3, 4, 8 and
    16 GPUs (powers of two up to the largest request, plus its own size). It grows to 4 GPUs, and its 100 s duration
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
        "policy": "consolidated-backfill",
        "num_nodes": 2,
        "node_gpus": 8,
        "admission": admission,
        "admission_base_threshold_s": 10.0,
        "vc_quotas": _VC_QUOTAS if vc_queues else None,
        "vc_queues": vc_queues,
    }
    on = schedule(jobs, **kw)
    off = schedule(jobs, **kw, record_jain_trace=False)
    assert len(on.jain_trace) == len(jobs) and off.jain_trace == []
    assert off.cluster.avg_jain_index == pytest.approx(on.cluster.avg_jain_index)
    assert _key(off) == _key(on)


def test_without_admission_details_the_details_only_records_are_skipped() -> None:
    kw = {
        "policy": "consolidated-backfill",
        "num_nodes": 2,
        "node_gpus": 8,
        "admission": "jain-fair-thr-resize",
        "admission_base_threshold_s": 10.0,
    }
    on = schedule(_starvation_jobs(), **kw)
    off = schedule(_starvation_jobs(), **kw, record_admission_details=False)
    assert _key(off) == _key(on)  # the same schedule and resizes
    late_on = next(r for r in on.jobs if r.job_id == "late")
    late_off = next(r for r in off.jobs if r.job_id == "late")
    assert late_on.resized and late_on.jain_index > 0 and late_on.jain_weights
    assert late_off.resized and (late_off.jain_index_before, late_off.jain_index, late_off.jain_weights) == (
        0.0,
        0.0,
        {},
    )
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
        _starvation_jobs(),
        policy=policy,
        num_nodes=2,
        node_gpus=8,
        admission="jain-fair-thr-resize",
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
    # hog (16 GPUs) runs 0..1000; s1, s2 (6 GPUs) queue behind it from t=1, so at t=100 S is the dominant starved
    # category. At t=100 jain-fair-thr-resize would grow 'late_s' (4 -> 8). It grows 'late_xs' (2 -> 4), or shrinks it
    # (2 -> 1) when every candidate is weighed with the category of the requested size
    # (compute_weights_for_original_sizes).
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
    # Hold evaluates each arrival like jain-fair-thr-resize: both late jobs would change size, so both are held with
    # their original size until the hog ends the starvation (t=1000). The jobs that keep their size (hog, s1, s2:
    # submitted before the starvation) are not held. Nothing is resized.
    kw = {
        "policy": policy,
        "num_nodes": 2,
        "node_gpus": 8,
        "admission_base_threshold_s": 10.0,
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
        jobs,
        policy=policy,
        num_nodes=2,
        node_gpus=8,
        admission="jain-fair-hold",
        admission_base_threshold_s=10.0,
        admission_min_wait_share=0.5,
        admission_max_growth_factor=2,
        admission_trigger_overtaken=0,
    )
    rec = {r.job_id: r for r in result.jobs}
    assert rec["late12"].halted and rec["late3"].halted
    assert (rec["late12"].gpus, rec["late12"].runtime_s) == (12, 100.0)
    assert (rec["late3"].gpus, rec["late3"].runtime_s) == (3, 100.0)
    assert all(r.gpus == r.orig_gpus and not r.resized for r in result.jobs)
    assert (result.cluster.n_resized, result.cluster.n_halted) == (0, 2)


@pytest.mark.parametrize("policy", POLICIES)
def test_fair_gpu_counts_resizes_up_and_down(policy: str) -> None:
    # Same trace as `test_policy_hold_holds_both_a_grow_and_a_shrink`: jain-fair-thr-resize grows 'late3' and shrinks
    # 'late12'.
    jobs = [
        {"submit_s": 0.0, "gpus": 16, "duration_s": 1000.0, "nodes": 2, "job_id": "hog"},
        {"submit_s": 1.0, "gpus": 2, "duration_s": 10.0, "nodes": 1, "job_id": "xs"},
        {"submit_s": 1.0, "gpus": 6, "duration_s": 10.0, "nodes": 1, "job_id": "m"},
        {"submit_s": 100.0, "gpus": 12, "duration_s": 100.0, "nodes": 2, "job_id": "late12"},
        {"submit_s": 100.0, "gpus": 3, "duration_s": 100.0, "nodes": 1, "job_id": "late3"},
    ]
    result = schedule(
        jobs,
        policy=policy,
        num_nodes=2,
        node_gpus=8,
        admission="jain-fair-thr-resize",
        admission_base_threshold_s=10.0,
        admission_min_wait_share=0.5,
        admission_max_growth_factor=2,
        admission_trigger_overtaken=0,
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
        _starvation_jobs(),
        policy=policy,
        num_nodes=2,
        node_gpus=8,
        admission="jain-fair-thr-resize",
        admission_base_threshold_s=10.0,
        admission_categories={"A": 1, "B": 3, "C": 9},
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
        jobs,
        policy=policy,
        num_nodes=2,
        node_gpus=8,
        vc_quotas={"a": 16},
        admission="jain-fair-thr-resize",
        admission_base_threshold_s=10.0,
    )
    assert all(r.gpus <= 16 for r in result.jobs)
    assert not result.dropped


@pytest.mark.parametrize("admission", ["jain-fair-thr-resize", "jain-fair-thr-resize-count-penalty"])
@pytest.mark.parametrize("vc_queues", [False, True])
@pytest.mark.parametrize("policy", POLICIES)
def test_resized_job_stays_within_its_vc_quota(policy: str, vc_queues: bool, admission: str) -> None:
    """Same trace as ``_HOLD_JOBS``, where jain-fair-thr-resize grows 'late_s' from 4 to 8 GPUs, but the S jobs run
    in a VC with a 6-GPU quota. A job above its VC quota can never start, so it was dropped. In a strict VC queue it
    also blocked 'after', the next job of its VC, which was dropped too."""
    jobs = [{**job, "vc": "big" if job["job_id"] == "hog" else "small"} for job in _HOLD_JOBS]
    jobs.append({"submit_s": 200.0, "gpus": 1, "duration_s": 10.0, "nodes": 1, "job_id": "after", "vc": "small"})
    result = schedule(
        jobs,
        policy=policy,
        num_nodes=2,
        node_gpus=8,
        admission=admission,
        admission_base_threshold_s=10.0,
        vc_quotas={"big": 16, "small": 6},
        vc_queues=vc_queues,
    )
    assert not result.dropped
    assert any(r.resized for r in result.jobs)  # the policy still acts, within the quota
    assert all(r.gpus <= 6 for r in result.jobs if r.job_id != "hog")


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
        schedule([(0, 1, 1)], num_nodes=1, node_gpus=1, admission="jain-fair-thr-resize", admission_categories={"S": 4})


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
        jobs,
        policy=policy,
        num_nodes=2,
        node_gpus=8,
        admission="jain-fair-thr-resize",
        admission_base_threshold_s=10.0,
        vc_quotas=_VC_QUOTAS,
        vc_queues=True,
        enable_queue_snapshots=True,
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
        jobs,
        policy=policy,
        num_nodes=2,
        node_gpus=8,
        admission="jain-fair-hold",
        admission_base_threshold_s=10.0,
        vc_quotas=_VC_QUOTAS,
        vc_queues=True,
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
@pytest.mark.parametrize("vc_queues", [False, True])
def test_hold_does_not_hold_a_job_for_a_size_above_its_vc_quota(vc_queues: bool, policy: str) -> None:
    """'late' would grow to 8 GPUs, a candidate because 'big' asks for 16 GPUs in the same VC, but the VC quota is
    lower. jain-fair-thr-resize keeps its 4 GPUs, so jain-fair-hold must not hold it."""
    starved_vc = "vc_a" if vc_queues else "vc_b"  # with VC queues, only the jobs of its own VC starve 'late'
    quotas = {"vc_a": 6} if vc_queues else {"vc_a": 4, "vc_b": 16}
    jobs = [
        {"submit_s": 0.0, "gpus": 16, "duration_s": 1000.0, "nodes": 2, "job_id": "hog", "vc": starved_vc},
        {"submit_s": 1.0, "gpus": 6, "duration_s": 10.0, "nodes": 1, "job_id": "s1", "vc": starved_vc},
        {"submit_s": 1.0, "gpus": 6, "duration_s": 10.0, "nodes": 1, "job_id": "s2", "vc": starved_vc},
        {"submit_s": 100.0, "gpus": 4, "duration_s": 50.0, "nodes": 1, "job_id": "late", "vc": "vc_a"},
        {"submit_s": 200.0, "gpus": 16, "duration_s": 10.0, "nodes": 2, "job_id": "big", "vc": "vc_a"},
    ]
    kw = {"policy": policy, "num_nodes": 2, "node_gpus": 8, "admission_base_threshold_s": 10.0, "vc_queues": vc_queues}

    def late(admission: str, vc_quotas: dict[str, int]) -> Any:
        result = schedule(jobs, admission=admission, vc_quotas=vc_quotas, **kw)
        return next(r for r in result.jobs if r.job_id == "late")

    assert not late("jain-fair-thr-resize", quotas).resized
    assert not late("jain-fair-hold", quotas).halted
    # With a quota that allows 8 GPUs, the same job is resized or held
    assert late("jain-fair-thr-resize", _VC_QUOTAS).gpus == 8
    assert late("jain-fair-hold", _VC_QUOTAS).halted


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
        jobs,
        policy=policy,
        num_nodes=2,
        node_gpus=8,
        admission="jain-fair-hold",
        admission_base_threshold_s=10.0,
        vc_quotas=_VC_QUOTAS,
        vc_queues=True,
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
@pytest.mark.parametrize(
    "admission", ["none", "jain-fair-hold", "jain-fair-thr-resize", "jain-fair-thr-resize-count-penalty"]
)
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_vc_queues_kept_between_ticks_match_a_fresh_split(policy: str, admission: str, seed: int) -> None:
    # The autouse fixture turns on CHECK_KEPT_VC_QUEUES, so every tick compares the kept per-VC queues with a fresh
    # split and raises on any difference. Tight quotas and a starvation threshold of 10 s make jobs wait, get held,
    # get released and get resized.
    result = schedule(
        _random_vc_jobs(seed),
        policy=policy,
        num_nodes=3,
        node_gpus=8,
        admission=admission,
        admission_base_threshold_s=10.0,
        vc_quotas={"vc_a": 12, "vc_b": 16, "vc_c": 24},
        vc_queues=True,
    )
    assert len(result.jobs) == 150


def test_kept_vc_queues_check_catches_a_difference() -> None:
    jobs = {i: engine.Job(i, 0.0, 1, 10.0, 1, vc=vc) for i, vc in enumerate(["vc_a", "vc_b", "vc_a"])}
    queued = [(i, 0.0, 1, 10.0) for i in jobs]
    engine._check_kept_vc_queues({"vc_a": [queued[0], queued[2]], "vc_b": [queued[1]], "vc_c": []}, queued, jobs)
    with pytest.raises(AssertionError, match="kept per-VC queues"):
        engine._check_kept_vc_queues({"vc_a": [queued[2], queued[0]], "vc_b": [queued[1]]}, queued, jobs)


# ---------------------------------------------------------------- CLI + YAML config
_JOBS_CSV = "job_id,submit_s,gpus,duration_s,nodes\nhog,0,16,1000,2\nm,1,6,10,1\nlate,100,4,100,1\n"
_COMMON = [
    "--policy",
    "consolidated-backfill",
    "--num-nodes",
    "2",
    "--node-gpus",
    "8",
    "--admission-trigger-overtaken",
    "0",
]  # tiny scenarios cannot overtake the default 5 jobs


# Every policy except "none". "job-halt" is an alias of jain-fair-hold
_NEED_THE_SERVICE = [
    "jain-fair-thr-resize",
    "jain-fair-thr-resize-count-penalty",
    "jain-fair-thr-resize-count-penalty-square",
    "jain-fair-oom-resize",
    "jain-fair-oom-resize-count-penalty",
    "alpha-fair-thr-resize",
    "min-gpus",
    "prefer-8-gpus",
    "jain-fair-hold",
    "job-halt",
]


def _run_cli(args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, "-m", "kavier.cli", "cluster", *args], capture_output=True, text=True)


class _FairnessService(BaseHTTPRequestHandler):
    """The recommender of ``schedule`` above, over HTTP."""

    def log_message(self, *args: object) -> None:
        pass

    def _answer(self, body: dict) -> None:
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps(body).encode("utf-8"))

    def do_GET(self) -> None:  # noqa: N802
        self._answer({"status": "ok"})

    def do_POST(self) -> None:  # noqa: N802
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        answer = {"job_id": request["job_id"], "recommended": True}
        if self.path == "/predictions/duration":
            new = request["admission_policy"]
            linear = request["output"]["duration_s"] * request["resources"]["gpus"] / new["new_gpus"]
            self._answer({**answer, "gpus": new["new_gpus"], "nodes": new["new_nodes"], "est_duration_s": linear})
            return
        # The fairest size. On a tie, the closest to the request, then the smallest
        best = min(
            request["candidates"],
            key=lambda c: (-round(c["jain_index"], 12), abs(c["gpus"] - request["orig_gpus"]), c["gpus"]),
        )
        self._answer({**answer, **best, "min_gpus": 1, "nodes": 1, "throughput": None, "throughput_gain": 0.0})


@pytest.fixture
def run_cli_with_service() -> Iterator[Callable[[list[str]], subprocess.CompletedProcess[str]]]:
    """``_run_cli`` with a running ``_FairnessService``. It adds the training columns the service needs to the jobs."""
    server = HTTPServer(("127.0.0.1", 0), _FairnessService)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def run(args: list[str]) -> subprocess.CompletedProcess[str]:
        jobs = Path(args[args.index("--jobs") + 1])
        header, *rows = jobs.read_text().splitlines()
        if "metadata." not in header:
            header += ",metadata.model_name,metadata.method,metadata.tokens_per_sample,metadata.batch_size"
            jobs.write_text("\n".join([header, *(f"{row},m,full,100,8" for row in rows)]) + "\n")
        return _run_cli([*args, "--admission-recommender-url", f"http://127.0.0.1:{server.server_port}"])

    yield run
    server.shutdown()
    server.server_close()


def _rows(path: Path) -> dict[str, dict[str, str]]:
    with path.open(newline="") as handle:
        return {row["job_id"]: row for row in csv.DictReader(handle)}


def _jobs_file(tmp_path: Path) -> Path:
    jobs = tmp_path / "jobs.csv"
    jobs.write_text(_JOBS_CSV)
    return jobs


def test_cli_admission_policy_action_on_continuous_resizes_below_the_threshold(
    tmp_path: Path, run_cli_with_service: Callable
) -> None:
    jobs = _jobs_file(tmp_path)
    args = ["--jobs", str(jobs), *_COMMON, "--admission-base-threshold-s", "1e9"]

    def n_resized(proc: subprocess.CompletedProcess[str]) -> tuple[int, int]:
        assert proc.returncode == 0, proc.stderr
        summary = json.loads(proc.stdout[proc.stdout.index("{") :])
        return summary["n_resized"], summary["n_resized_up"]

    # No category is ever starved, so only --admission-policy-action-on continuous resizes 'late' (4 -> 8 GPUs, behind
    # the 6-GPU 'm')
    continuous = ["--admission-policy-action-on", "continuous"]
    assert n_resized(run_cli_with_service([*args, "--admission-policy", "jain-fair-thr-resize"])) == (0, 0)
    assert n_resized(run_cli_with_service([*args, "--admission-policy", "jain-fair-thr-resize", *continuous])) == (1, 1)
    refused = run_cli_with_service([*args, "--admission-policy", "jain-fair-hold", *continuous])
    assert refused.returncode != 0 and "jain-fair-hold" in refused.stderr


def test_cli_admission_max_shrink_factor(tmp_path: Path, run_cli_with_service: Callable) -> None:
    args = ["--jobs", str(_jobs_file(tmp_path)), *_COMMON, "--admission-policy", "jain-fair-thr-resize"]
    assert run_cli_with_service([*args, "--admission-max-shrink-factor", "4"]).returncode == 0
    refused = run_cli_with_service([*args, "--admission-max-shrink-factor", "0"])
    assert refused.returncode != 0 and "max_shrink_factor" in refused.stderr


def test_cli_flag_writes_resize_columns(tmp_path: Path, run_cli_with_service: Callable) -> None:
    jobs, out = _jobs_file(tmp_path), tmp_path / "on.csv"
    proc = run_cli_with_service(
        [
            "--jobs",
            str(jobs),
            *_COMMON,
            "--admission-policy",
            "jain-fair-thr-resize",
            "--admission-base-threshold-s",
            "10",
            "--out",
            str(out),
            "--enable-queue-snapshots",
        ]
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
    assert (detail["duration"]["duration_s"], policy["duration"]["new_duration_s"]) == (
        100.0,
        pytest.approx(400 / 8, abs=0.5),
    )
    assert "submit_s" not in detail and "start_s" not in detail
    weights = policy["jain"]["jain_weights"]  # category -> weight, only categories with weight > 0
    assert weights and all(w > 0 for w in weights.values())
    assert "target_gpu" not in policy and "target_nodes" not in policy and "admission_time_s" not in policy
    assert sum(weights.values()) == pytest.approx(1.0, abs=0.02)  # weights are rounded to 2 decimals
    assert 0.0 < policy["jain"]["jain_index_before"] <= 1.0
    assert (
        policy["jain"]["jain_index"] >= policy["jain"]["jain_index_before"]
    )  # the policy only resizes to the best index
    assert list(policy["jain"]) == ["jain_index_before", "jain_index", "jain_weights"] and list(policy)[-1] == "jain"
    assert "jain_weights" not in detail and "jain_index" not in detail
    queue_gpus = detail["queue_state_before_admission"][
        "job_gpus_wait_overtaken_by"
    ]  # (job_id, GPUs, wait until admission, jobs overtaken) of the queued jobs, without this job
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


def test_cli_writes_queue_snapshots_only_with_the_flag(tmp_path: Path, run_cli_with_service: Callable) -> None:
    # The queue snapshots grow with the queue, so both the CSV and the per-job queue state are opt-in
    jobs = _jobs_file(tmp_path)
    base = [
        "--jobs",
        str(jobs),
        *_COMMON,
        "--admission-policy",
        "jain-fair-thr-resize",
        "--admission-base-threshold-s",
        "10",
    ]

    off = run_cli_with_service([*base, "--out", str(tmp_path / "off.csv")])
    assert off.returncode == 0, off.stderr
    assert not (tmp_path / "off-summary-queue-snapshots.csv").exists()
    (detail,) = json.loads((tmp_path / "off-summary-jain-fair-thr-resize-details.json").read_text())
    assert "queue_state_before_admission" not in detail
    assert list(detail)[-3:-1] == ["duration", "admission_policy"]

    on = run_cli_with_service([*base, "--out", str(tmp_path / "on.csv"), "--enable-queue-snapshots"])
    assert on.returncode == 0, on.stderr
    (detail,) = json.loads((tmp_path / "on-summary-jain-fair-thr-resize-details.json").read_text())
    assert list(detail)[3:5] == ["duration", "queue_state_before_admission"]
    with (tmp_path / "on-summary-queue-snapshots.csv").open(newline="") as handle:
        snapshots = list(csv.DictReader(handle))
    assert len(snapshots) == 3  # one per job submission


def test_cli_skips_the_details_and_jain_index_json_with_the_flags(
    tmp_path: Path, run_cli_with_service: Callable
) -> None:
    # Both files grow with the number of jobs; everything else the run writes stays the same
    jobs = _jobs_file(tmp_path)
    base = [
        "--jobs",
        str(jobs),
        *_COMMON,
        "--admission-policy",
        "jain-fair-thr-resize",
        "--admission-base-threshold-s",
        "10",
    ]
    on = run_cli_with_service([*base, "--out", str(tmp_path / "on.csv")])
    off = run_cli_with_service(
        [*base, "--out", str(tmp_path / "off.csv"), "--no-write-admission-details", "--no-write-jain-index"]
    )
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
    kwargs = {
        "policy": "consolidated-backfill",
        "num_nodes": 2,
        "node_gpus": 8,
        "admission": "jain-fair-thr-resize",
        "admission_base_threshold_s": 10.0,
    }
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


def test_cli_inline_categories_in_yaml_config(tmp_path: Path, run_cli_with_service: Callable) -> None:
    jobs, out, config = _jobs_file(tmp_path), tmp_path / "cfg.csv", tmp_path / "run.yaml"
    config.write_text(
        "admission_policy: jain-fair-thr-resize\n"
        "admission_base_threshold_s: 10\n"
        "admission_categories:\n  A: 1\n  B: 3\n  C: 9\n"
    )
    proc = run_cli_with_service(["--jobs", str(jobs), *_COMMON, "--config", str(config), "--out", str(out)])
    assert proc.returncode == 0, proc.stderr
    late = _rows(out)["late"]
    assert (late["orig_category"], late["new_category"], late["new_gpus"]) == ("B", "B", "8")


def test_cli_categories_from_separate_yaml_file(tmp_path: Path, run_cli_with_service: Callable) -> None:
    jobs, out, cats = _jobs_file(tmp_path), tmp_path / "file.csv", tmp_path / "cats.yaml"
    cats.write_text("A: 1\nB: 3\nC: 9\n")
    proc = run_cli_with_service(
        [
            "--jobs",
            str(jobs),
            *_COMMON,
            "--admission-policy",
            "jain-fair-thr-resize",
            "--admission-base-threshold-s",
            "10",
            "--admission-categories",
            str(cats),
            "--out",
            str(out),
        ]
    )
    assert proc.returncode == 0, proc.stderr
    assert _rows(out)["late"]["new_category"] == "B"


def test_cli_halt_policy(tmp_path: Path, run_cli_with_service: Callable) -> None:
    jobs, out = tmp_path / "jobs.csv", tmp_path / "halt.csv"
    jobs.write_text(
        "job_id,submit_s,gpus,duration_s,nodes\n"
        "hog,0,16,1000,2\n"
        "s1,1,6,10,1\n"
        "s2,1,6,10,1\n"
        "late_s,100,4,50,1\n"
        "late_xs,100,2,50,1\n"
    )
    proc = run_cli_with_service(
        [
            "--jobs",
            str(jobs),
            *_COMMON,
            "--admission-policy",
            "jain-fair-hold",
            "--admission-base-threshold-s",
            "10",
            "--out",
            str(out),
        ]
    )
    assert proc.returncode == 0, proc.stderr
    summary = json.loads(proc.stdout[proc.stdout.index("{") :])
    assert summary["admission"] == "jain-fair-hold"
    assert summary["n_halted"] == 2  # both late jobs would be resized by jain-fair-thr-resize: held, never resized
    rows = _rows(out)
    assert rows["late_xs"]["halted"] == "True"
    assert rows["late_s"]["halted"] == "True"
    assert rows["late_s"]["gpus"] == "4"


def test_cli_rejects_bad_categories_and_policy(tmp_path: Path, run_cli_with_service: Callable) -> None:
    jobs, cats = _jobs_file(tmp_path), tmp_path / "bad.yaml"
    cats.write_text("A: 2\nB: 8\n")  # the first category must start at 1
    base = ["--jobs", str(jobs), *_COMMON, "--admission-policy", "jain-fair-thr-resize"]
    bad = run_cli_with_service([*base, "--admission-categories", str(cats)])
    assert bad.returncode == 2 and "must start at 1" in bad.stderr
    missing = run_cli_with_service([*base, "--admission-categories", str(tmp_path / "nope.yaml")])
    assert missing.returncode == 2 and "not found" in missing.stderr
    assert run_cli_with_service(["--jobs", str(jobs), *_COMMON, "--admission-policy", "bogus"]).returncode == 2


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
        jobs.append(
            {
                "submit_s": t,
                "gpus": rng.choice([1, 2, 4, 8, 16, 16]),
                "duration_s": (rng.lognormvariate(6, 1.2) + rng.random()) * 3000,
                "nodes": 1,
            }
        )
    result = schedule(jobs, policy=policy, num_nodes=4, node_gpus=8)
    assert any(r.queue_len == 0 for r in result.jobs)
    assert all(r.queue_gputime >= 0 for r in result.jobs)
    assert all(r.queue_gputime == 0 for r in result.jobs if r.queue_len == 0)


# ---------------------------------------------------------------- recommendation service integration


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("admission", ["jain-fair-thr-resize", "jain-fair-oom-resize", "jain-fair-hold"])
@pytest.mark.parametrize(("default", "expected"), [(None, "NVIDIA-H100-PCIe"), ("L40S", "L40S")])
def test_the_service_sizes_every_job_for_the_default_or_the_gpu_model_in_the_trace(
    default: str | None, expected: str, admission: str, policy: str
) -> None:
    metadata = {**_valid_job_spec()["metadata"], "resources.gpu_model": "NVIDIA-H100-PCIe"}
    duration_requests: list = []
    client = _DurationClient(duration_requests.append)  # gives no duration, so every job keeps its size
    schedule(
        [{**job, "metadata": metadata} for job in _HOLD_JOBS],
        policy=policy,
        num_nodes=2,
        node_gpus=8,
        admission=admission,
        admission_base_threshold_s=10.0,
        admission_recommender_client=client,
        admission_default_gpu_model=default,
    )
    assert client.requests and duration_requests
    assert {r.gpu_model for r in [*client.requests, *duration_requests]} == {expected}


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("admission", ["jain-fair-thr-resize", "jain-fair-hold"])
def test_the_policy_gets_the_gpu_model_in_the_trace(
    admission: str, policy: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    received: dict = {}
    monkeypatch.setattr(ResizingPolicy, "_record_gpu_model", lambda _self, idx, model: received.update({idx: model}))
    models = ["NVIDIA-H100-PCIe", "L40S", "", None, "NVIDIA-H100-PCIe"]  # None: no such column
    jobs = [
        {**job, "metadata": {} if model is None else {"resources.gpu_model": model}}
        for job, model in zip(_HOLD_JOBS, models, strict=True)
    ]
    schedule(jobs, policy=policy, num_nodes=2, node_gpus=8, admission=admission)
    assert received == {0: "NVIDIA-H100-PCIe", 1: "L40S", 2: None, 3: None, 4: "NVIDIA-H100-PCIe"}


@pytest.mark.parametrize("missing", [None, float("nan"), ""])
def test_a_missing_gpu_model_or_training_field_of_a_flat_row_is_unknown(missing: object) -> None:
    # The rows of a DataFrame have NaN where the CSV is blank
    client = _DurationClient(lambda _: None)
    training = _valid_job_spec()["metadata"]
    jobs = [
        {**_HOLD_JOBS[0], **training, "resources.gpu_model": "L40S"},
        {**_HOLD_JOBS[1], **training, "resources.gpu_model": missing},
        {**_HOLD_JOBS[2], **dict.fromkeys(training, missing), "resources.gpu_model": missing},
    ]
    result = schedule(
        jobs,
        num_nodes=2,
        node_gpus=8,
        admission="jain-fair-thr-resize",
        admission_policy_action_on="continuous",
        admission_recommender_client=client,
    )
    # The third job has no training fields, so it keeps its size and the service is not asked
    assert [r.gpu_model for r in client.requests] == ["L40S", None]
    assert result.jobs[2].gpus == _HOLD_JOBS[2]["gpus"]


def test_cli_recommender_url_requires_a_sizing_policy(tmp_path: Path) -> None:
    jobs = tmp_path / "jobs.csv"
    jobs.write_text("job_id,submit_s,gpus,duration_s,nodes\nj1,0,4,100,1\n")
    proc = _run_cli(
        [
            "--jobs",
            str(jobs),
            *_COMMON,
            "--admission-policy",
            "none",
            "--admission-recommender-url",
            "http://127.0.0.1:8765",
        ]
    )
    assert proc.returncode == 2 and "jain-fair-thr-resize" in proc.stderr


@pytest.mark.parametrize("admission", _NEED_THE_SERVICE)
def test_cli_requires_the_recommender_url(tmp_path: Path, admission: str) -> None:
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
                self._answer(
                    {
                        "job_id": req["job_id"],
                        "recommended": True,
                        "gpus": new["new_gpus"],
                        "nodes": new["new_nodes"],
                        "est_duration_s": 1.5 * linear,
                        "est_duration_linear_s": linear,
                    }
                )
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
            "hog,0,16,1000,2,m,f,100,64\n"
            "m,1,6,10,1,m,f,100,64\n"
            "late,100,4,100,1,m,f,100,64\n"
        )
        proc = _run_cli(
            [
                "--jobs",
                str(jobs),
                *_COMMON,
                "--admission-policy",
                "jain-fair-oom-resize",
                "--admission-base-threshold-s",
                "10",
                "--admission-recommender-url",
                f"http://127.0.0.1:{server.server_address[1]}",
                "--admission-selection-rule",
                "min_based_most_efficient_among_fairest",
                "--out",
                str(tmp_path / "out.csv"),
            ]
        )
        assert proc.returncode == 0, proc.stderr
        (late,) = json.loads((tmp_path / "out-summary-jain-fair-oom-resize-details.json").read_text())
        policy = late["admission_policy"]
        assert late["job_id"] == "late" and policy["min_gpus"] == expected["min_gpus"]
        if expected.get("skipped"):
            assert paths == ["/policies/jain-fair"]  # no size is left, so there is no duration to ask for
            assert policy["skipped"] is True and policy["recommendation_skip_reason"] == "no-valid-size"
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
        def log_message(self, *args):
            pass

        def do_GET(self):
            if self.path == "/health":
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"status": "ok"}')
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self):
            if self.path == "/policies/jain-fair":
                length = int(self.headers.get("Content-Length", 0))
                req = json.loads(self.rfile.read(length))
                candidates.append(req)
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                best = min(req["candidates"], key=lambda c: abs(c["gpus"] - 2))
                resp = {
                    "job_id": req["job_id"],
                    "recommended": True,
                    "min_gpus": None,
                    "gpus": best["gpus"],
                    "nodes": 1,
                    "throughput": 12.5,
                    "jain_index": best["jain_index"],
                    "throughput_gain": 1.0,
                }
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
                self.send_response(404)
                self.end_headers()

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
        proc = _run_cli(
            [
                "--jobs",
                str(jobs),
                *_COMMON,
                "--admission-policy",
                "jain-fair-thr-resize",
                "--admission-base-threshold-s",
                "10",
                "--admission-recommender-url",
                f"http://127.0.0.1:{port}",
                "--out",
                str(out),
            ]
        )
        assert proc.returncode == 0, proc.stderr
        summary = json.loads(proc.stdout[proc.stdout.index("{") :])
        assert summary["admission"] == "jain-fair-thr-resize"
        assert summary["recommender"] == "service"
        assert summary["recommender_url"] == f"http://127.0.0.1:{port}"
        # POST /policies/jain-fair (size) + POST /predictions/duration (duration)
        assert summary["recommender_requests"] == 2
        assert summary["recommender_answered"] == 2
        assert summary["recommender_no_recommendation"] == 0
        assert summary["recommender_asked_jobs"] == 1
        assert (summary["recommender_failed_jobs"], summary["recommender_unknown_min_gpus_jobs"]) == (0, 1)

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
        assert d["duration"] == {
            "train_runtime": 50.0,
            "duration_s": 100.0,
            "training_time_seconds": expected_output_value,
        }
        assert d["estimations_linear"]["est_duration_linear_s"] == 200.0
    finally:
        server.shutdown()
        server.server_close()


def test_cli_sends_selection_rule_fraction_scheduling_policy_and_default_gpu_model(tmp_path: Path) -> None:
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    bodies: dict[str, dict] = {}

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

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
                self._reply(
                    {
                        "job_id": req["job_id"],
                        "recommended": True,
                        "gpus": best["gpus"],
                        "nodes": 1,
                        "throughput": 12.5,
                        "jain_index": best["jain_index"],
                        "throughput_gain": 1.0,
                    }
                )
            else:
                self._reply(
                    {
                        "job_id": req["job_id"],
                        "recommended": True,
                        "gpus": 2,
                        "nodes": 1,
                        "est_duration_s": 350.0,
                        "est_duration_linear_s": 200.0,
                    }
                )

    server = HTTPServer(("127.0.0.1", 0), _Handler)
    url = f"http://127.0.0.1:{server.server_address[1]}"
    threading.Thread(target=server.serve_forever, daemon=True).start()
    jobs = tmp_path / "jobs.csv"
    jobs.write_text(
        "job_id,submit_s,gpus,duration_s,nodes,metadata.model_name,metadata.method,metadata.tokens_per_sample,metadata.batch_size,metadata.train_runtime,resources.gpu_model\n"
        "hog,0,16,1000,2,m,f,100,8,500,NVIDIA-H100-PCIe\n"
        "m,1,6,10,1,m,f,100,8,5,NVIDIA-H100-PCIe\n"
        "late,100,4,100,1,m,f,100,8,50,NVIDIA-H100-PCIe\n"
        "small,5000,2,10,1,m,f,100,8,5,NVIDIA-H100-PCIe\n"  # 2 GPUs: the fewest of any job, so a candidate size
    )
    try:
        proc = _run_cli(
            [
                "--jobs",
                str(jobs),
                *_COMMON,
                "--admission-policy",
                "jain-fair-thr-resize",
                "--admission-base-threshold-s",
                "10",
                "--admission-recommender-url",
                url,
                "--admission-selection-rule",
                "pick_most_efficient_among_fairest",
                "--admission-min-efficiency-ratio",
                "0.2",
                "--admission-default-gpu-model",
                "L40S",
                "--out",
                str(tmp_path / "out.csv"),
            ]
        )
        assert proc.returncode == 0, proc.stderr
        assert bodies["/policies/jain-fair"]["selection_rule"] == "pick_most_efficient_among_fairest"
        assert bodies["/policies/jain-fair"]["min_efficiency_ratio"] == 0.2
        assert bodies["/policies/jain-fair"]["scheduling_policy"] == "backfill"  # _COMMON uses consolidated-backfill
        assert bodies["/predictions/duration"]["scheduling_policy"] == "backfill"
        assert "selection_rule" not in bodies["/predictions/duration"]
        # The option wins over the model in the trace
        assert {path: body["gpu_model"] for path, body in bodies.items()} == {
            "/policies/jain-fair": "L40S",
            "/predictions/duration": "L40S",
        }
    finally:
        server.shutdown()
        server.server_close()


def test_cli_recommender_flags_are_forwarded_as_a_list(tmp_path: Path) -> None:
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    bodies: dict[str, dict] = {}

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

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
                self._reply(
                    {
                        "job_id": req["job_id"],
                        "recommended": True,
                        "gpus": best["gpus"],
                        "nodes": 1,
                        "throughput": 12.5,
                        "jain_index": best["jain_index"],
                        "throughput_gain": 1.0,
                    }
                )
            else:
                self._reply(
                    {
                        "job_id": req["job_id"],
                        "recommended": True,
                        "gpus": 2,
                        "nodes": 1,
                        "est_duration_s": 350.0,
                        "est_duration_linear_s": 200.0,
                    }
                )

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
        proc = _run_cli(
            [
                "--jobs",
                str(jobs),
                *_COMMON,
                "--admission-policy",
                "jain-fair-thr-resize",
                "--admission-base-threshold-s",
                "10",
                "--admission-recommender-url",
                url,
                "--admission-recommender-flags",
                "--max-shrink-slowdown 1.5 --x 'a b'",  # split like a shell command line
                "--out",
                str(tmp_path / "out.csv"),
            ]
        )
        assert proc.returncode == 0, proc.stderr
        for path in ("/policies/jain-fair", "/predictions/duration"):
            assert bodies[path]["flags"] == ["--max-shrink-slowdown", "1.5", "--x", "a b"]
    finally:
        server.shutdown()
        server.server_close()


def test_cli_recommender_flags_need_the_recommender_url(tmp_path: Path) -> None:
    jobs = tmp_path / "jobs.csv"
    jobs.write_text("job_id,submit_s,gpus,duration_s,nodes\na,0,1,10,1\n")
    proc = _run_cli(["--jobs", str(jobs), *_COMMON, "--admission-recommender-flags", "--max-shrink-slowdown 1.5"])
    assert proc.returncode != 0
    assert "need --admission-recommender-url" in proc.stderr


def test_cli_default_gpu_model_needs_the_recommender_url(tmp_path: Path) -> None:
    jobs = tmp_path / "jobs.csv"
    jobs.write_text("job_id,submit_s,gpus,duration_s,nodes\na,0,1,10,1\n")
    proc = _run_cli(["--jobs", str(jobs), *_COMMON, "--admission-default-gpu-model", "L40S"])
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
        (None, "skip", "service-error"),  # POST /policies/jain-fair fails (HTTP 500)
        ({"recommended": False, "min_gpus": 8}, "fail", "no-valid-size"),  # /policies/jain-fair has no valid size
    ],
)
def test_cli_with_recommender_service_skip(
    tmp_path: Path, recommend_answer: dict | None, on_error: str, reason: str
) -> None:
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            if self.path == "/health":
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"status": "ok"}')
            else:
                self.send_response(404)
                self.end_headers()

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
                self.send_response(404)
                self.end_headers()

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
        proc = _run_cli(
            [
                "--jobs",
                str(jobs),
                *_COMMON,
                "--admission-policy",
                "jain-fair-thr-resize",
                "--admission-base-threshold-s",
                "10",
                "--admission-recommender-url",
                f"http://127.0.0.1:{port}",
                "--admission-recommender-on-error",
                on_error,
                "--out",
                str(out),
            ]
        )
        assert proc.returncode == 0, proc.stderr
        summary = json.loads(proc.stdout[proc.stdout.index("{") :])
        assert summary["admission"] == "jain-fair-thr-resize"
        assert summary["recommender"] == "service"
        # Only POST /policies/jain-fair: with no size from it, the job keeps its size and /predictions/duration is never
        # asked
        assert summary["recommender_requests"] == 1
        assert summary["recommender_answered"] == 0
        assert summary["recommender_skips"]["service-error"] == (1 if recommend_answer is None else 0)
        assert summary["recommender_no_recommendation"] == (0 if recommend_answer is None else 1)
        assert summary["recommender_asked_jobs"] == 1
        assert (summary["recommender_failed_jobs"], summary["recommender_unknown_min_gpus_jobs"]) == (1, 0)

        assert summary["n_resized"] == 0
        assert _rows(out)["late"]["gpus"] == "4"  # the job runs with the size it asked for

        details = json.loads((tmp_path / "out-summary-jain-fair-thr-resize-details.json").read_text())
        assert len(details) == 1
        d = details[0]
        assert d["job_id"] == "late" and d["resources"]["gpus"] == 4
        assert "recommendation_used" not in d["admission_policy"]
        assert d["admission_policy"]["recommendation_source"] == "skip"
        assert d["admission_policy"]["recommendation_skip_reason"] == reason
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
        "admission_min_wait_share": 0.5,
    }
    # With threshold = 5 blocked jobs: at late12 arrival, only 0 jobs blocked behind m1 -> no resize
    res_high = schedule(jobs, admission="jain-fair-thr-resize", admission_trigger_hol_blocked_jobs=5, **kw)
    assert not any(r.resized for r in res_high.jobs)

    # With threshold = 0 blocked jobs: starvation condition triggers -> late12 gets resized
    res_low = schedule(jobs, admission="jain-fair-thr-resize", admission_trigger_hol_blocked_jobs=0, **kw)
    assert any(r.resized for r in res_low.jobs)


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("admission", ["none", "jain-fair-thr-resize"])
def test_admission_gets_only_the_trigger_of_the_scheduling_policy(
    policy: str, admission: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from admission_policies import BaseAdmission

    seen = set()
    check = BaseAdmission.check_contention

    def record(self: BaseAdmission, now: float, pending: list) -> None:
        seen.add((self.trigger_overtaken, self.trigger_hol_blocked_jobs))
        check(self, now, pending)

    monkeypatch.setattr(BaseAdmission, "check_contention", record)
    schedule(
        _starvation_jobs(),
        policy=policy,
        num_nodes=2,
        node_gpus=8,
        admission=admission,
        admission_trigger_overtaken=3,
        admission_trigger_hol_blocked_jobs=4,
    )
    assert seen == {(3, None) if policy.endswith("backfill") else (0, 4)}


def test_cli_queue_state_under_fcfs_counts_hol_blocked_jobs(tmp_path: Path, run_cli_with_service: Callable) -> None:
    jobs, out = tmp_path / "jobs.csv", tmp_path / "fcfs.csv"
    rows = ["hog,0,16,1000,2", "a,1,6,10,1", "b,2,2,10,1", "c,3,12,10,2", "late,100,3,100,1"]
    jobs.write_text("\n".join(["job_id,submit_s,gpus,duration_s,nodes", *rows]) + "\n")
    args = ["--jobs", str(jobs), *_COMMON, "--policy", "consolidated-fcfs", "--out", str(out)]
    args += ["--admission-policy", "jain-fair-thr-resize", "--admission-policy-action-on", "continuous"]
    proc = run_cli_with_service([*args, "--enable-queue-snapshots"])
    assert proc.returncode == 0, proc.stderr
    details = json.loads((tmp_path / "fcfs-summary-jain-fair-thr-resize-details.json").read_text())
    queues = [detail["queue_state_before_admission"]["job_gpus_wait_hol_blocked"] for detail in details]
    assert max(map(len, queues)) >= 2
    for queue in queues:
        assert [queued[3] for queued in queue] == list(range(len(queue)))[::-1]  # jobs queued behind each one


@pytest.mark.parametrize("policy", POLICIES)
def test_continuous_resizes_every_arrival_below_the_threshold(policy: str) -> None:
    # The threshold is so high that no category is ever starved, so without continuous nothing changes (see
    # test_policy_dormant_below_threshold_changes_nothing). With continuous every arrival is sized, with near-equal
    # weights (wait + 1e9 each). The hog fills the cluster until t=1000, so the other jobs all wait:
    # - hog and xs arrive to an empty queue: every size gives a Jain index of 1, so they keep their size.
    # - m (6 GPUs) queues behind xs (2 GPUs): 2 GPUs gives Jain([2, 2]) = 1, so it shrinks (10 s -> 30 s).
    # - late (3 GPUs) queues behind both 2-GPU jobs: 2 GPUs again (100 s -> 150 s).
    kw = {
        "policy": policy,
        "num_nodes": 2,
        "node_gpus": 8,
        "admission": "jain-fair-thr-resize",
        "admission_base_threshold_s": 1e9,
    }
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
        _starvation_jobs(),
        policy=policy,
        num_nodes=2,
        node_gpus=8,
        admission="jain-fair-thr-resize",
        admission_base_threshold_s=1e9,
        admission_policy_action_on="continuous",
        admission_max_shrink_factor=2,
    )
    resized = {r.job_id: (r.orig_gpus, r.gpus, r.runtime_s) for r in result.jobs if r.resized}
    assert resized == {"m": (6, 4, 15.0)}


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("admission", ["jain-fair-thr-resize", "jain-fair-oom-resize"])
def test_action_on_continuous_resizes_without_queue_contention(admission: str, policy: str) -> None:
    # The threshold is never reached, so only continuous resizes jobs
    def run(**kw: str) -> list[bool]:
        result = schedule(
            _starvation_jobs(),
            policy=policy,
            num_nodes=2,
            node_gpus=8,
            admission=admission,
            admission_base_threshold_s=1e9,
            **kw,
        )
        return [r.resized for r in result.jobs]

    assert not any(run())
    assert any(run(admission_policy_action_on="continuous"))


@pytest.mark.parametrize(
    "admission",
    ["jain-fair-thr-resize-continuous", "jain-fair-oom-resize-continuous", "alpha-fair-thr-resize-continuous"],
)
def test_the_old_continuous_policy_names_are_refused(admission: str) -> None:
    with pytest.raises(ValueError, match="admission must be one of"):
        schedule(_starvation_jobs(), num_nodes=2, node_gpus=8, admission=admission)


def test_an_unknown_action_on_is_refused() -> None:
    with pytest.raises(ValueError, match="admission_policy_action_on"):
        schedule(
            _starvation_jobs(),
            num_nodes=2,
            node_gpus=8,
            admission="jain-fair-thr-resize",
            admission_policy_action_on="always",
        )


def test_continuous_is_refused_with_the_hold_policy() -> None:
    # Hold releases its held jobs only when the action turns off, which never happens with continuous
    with pytest.raises(ValueError, match="jain-fair-hold"):
        JainFairHold(job_specs=_TRACE_SPECS, continuous=True)
    with pytest.raises(ValueError, match="jain-fair-hold"):
        schedule(
            _starvation_jobs(),
            num_nodes=2,
            node_gpus=8,
            admission="jain-fair-hold",
            admission_policy_action_on="continuous",
        )


@pytest.mark.parametrize("admission", _NEED_THE_SERVICE)
def test_every_policy_needs_the_service(admission: str) -> None:
    with pytest.raises(ValueError, match=f"{admission}.*admission_recommender_client"):
        simulator_schedule(
            [{"submit_s": 0.0, "gpus": 1, "duration_s": 1.0, "nodes": 1, "job_id": "a"}],
            num_nodes=1,
            node_gpus=8,
            admission=admission,
        )


def test_cli_jain_fair_thr_resize_count_penalty_square_writes_its_own_details_file(
    tmp_path: Path, run_cli_with_service: Callable
) -> None:
    jobs, out = _jobs_file(tmp_path), tmp_path / "square.csv"
    proc = run_cli_with_service(
        [
            "--jobs",
            str(jobs),
            *_COMMON,
            "--admission-policy",
            "jain-fair-thr-resize-count-penalty-square",
            "--admission-base-threshold-s",
            "10",
            "--out",
            str(out),
        ]
    )
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout[proc.stdout.index("{") :])["admission"] == "jain-fair-thr-resize-count-penalty-square"
    assert (tmp_path / "square-summary-jain-fair-thr-resize-count-penalty-square-details.json").exists()


# ---------------------------------------------------------------- jobs with empty training metadata


@pytest.mark.parametrize(
    "admission",
    ["jain-fair-thr-resize", "jain-fair-thr-resize-count-penalty", "jain-fair-thr-resize-count-penalty-square"],
)
@pytest.mark.parametrize("policy", POLICIES)
def test_fair_gpu_lets_jobs_with_empty_training_metadata_pass(admission: str, policy: str) -> None:
    # Same trace as the hold tests: jain-fair-thr-resize grows both late jobs, unless their training metadata is empty.
    kw = {"policy": policy, "num_nodes": 2, "node_gpus": 8, "admission_base_threshold_s": 10.0}
    without_columns = schedule(_HOLD_JOBS, admission=admission, **kw)
    assert {r.job_id for r in without_columns.jobs if r.resized} == {"late_s", "late_xs"}

    jobs = [{**job, "metadata": dict(_EMPTY_TRAINING)} for job in _HOLD_JOBS]
    result = schedule(jobs, admission=admission, admission_recommender_client=_unreachable_recommender(), **kw)
    assert not any(r.resized or r.halted for r in result.jobs)
    assert _key(result) == _key(schedule(_HOLD_JOBS, **{k: v for k, v in kw.items() if not k.startswith("admission")}))


@pytest.mark.parametrize("policy", POLICIES)
def test_hold_holds_jobs_with_empty_training_metadata_without_asking_the_service(policy: str) -> None:
    kw = {"policy": policy, "num_nodes": 2, "node_gpus": 8, "admission_base_threshold_s": 10.0}
    jobs = [{**job, "metadata": dict(_EMPTY_TRAINING)} for job in _HOLD_JOBS]
    result = schedule(jobs, admission="jain-fair-hold", admission_recommender_client=_unreachable_recommender(), **kw)
    rec = {r.job_id: r for r in result.jobs}
    assert {j for j, r in rec.items() if r.halted} == {"late_s", "late_xs"}  # as without a service
    assert rec["late_s"].released_at_s >= 1000.0
    assert not any(r.resized for r in result.jobs)


@pytest.mark.parametrize(
    "admission",
    [
        "jain-fair-thr-resize",
        "jain-fair-thr-resize-count-penalty",
        "jain-fair-thr-resize-count-penalty-square",
        "jain-fair-hold",
    ],
)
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
        admission_recommender_client=_unreachable_recommender(),
    )
    rec = {r.job_id: r for r in result.jobs}
    assert rec["cpu"].gpus == 0 and not rec["cpu"].resized and not rec["cpu"].halted


@pytest.mark.parametrize(
    "admission",
    [
        "jain-fair-thr-resize",
        "jain-fair-thr-resize-count-penalty",
        "jain-fair-thr-resize-count-penalty-square",
        "jain-fair-hold",
    ],
)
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
        admission_recommender_client=_unreachable_recommender(),
    )
    rec = {r.job_id: r for r in result.jobs}
    assert rec["cpu"].gpus == 0 and not rec["cpu"].resized and not rec["cpu"].halted
    assert rec["cpu"].end_s - rec["cpu"].start_s == 50.0


@pytest.mark.parametrize(
    "admission",
    [
        "jain-fair-thr-resize",
        "jain-fair-thr-resize-count-penalty",
        "jain-fair-thr-resize-count-penalty-square",
        "jain-fair-oom-resize",
        "jain-fair-oom-resize-count-penalty",
        "min-gpus",
        "prefer-8-gpus",
        "jain-fair-hold",
    ],
)
@pytest.mark.parametrize("policy", POLICIES)
def test_zero_second_jobs_with_training_metadata_skip_the_service(admission: str, policy: str) -> None:
    # Only the 0-second job has training metadata here. It asks for 4 GPUs like 'late_s', which jain-fair-thr-resize
    # would grow.
    failed = {**_valid_job_spec("failed", orig_gpus=4, duration_s=0.0), "submit_s": 100.0}
    jobs = [*({**job, "metadata": dict(_EMPTY_TRAINING)} for job in _HOLD_JOBS), failed]
    result = schedule(
        jobs,
        policy=policy,
        num_nodes=2,
        node_gpus=8,
        admission=admission,
        admission_base_threshold_s=10.0,
        admission_recommender_client=_unreachable_recommender(),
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
