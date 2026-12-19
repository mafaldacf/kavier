"""Queue-contention (M6-M8) and resource-contention (M9) measurements on ``JobRecord``.

All expected values are derived by hand from the schedules described in each test.

- M6 ``queue_len`` / M7 ``queue_gpus``: jobs pending (submitted, not started) at the job's submit_s,
  *including the job itself* (it is always pending at its own submit time).
- M8 ``queue_gpu_growth_rate``: GPUs submitted minus started in ``(submit_s - X, submit_s]`` (the job
  itself counts as submitted), normalised to GPUs per second (divided by the window length in seconds).
- M9 ``gpu_deficit``: ``gpus - idle GPUs`` cluster-wide at the job's head-of-queue time.
"""

from __future__ import annotations

import pytest

from kavier.sdk.cluster import schedule

_ALL_POLICIES = [
    "distributed-fcfs",
    "distributed-backfill",
    "consolidated-fcfs",
    "consolidated-backfill",
]

_BACKFILL_POLICIES = ["distributed-backfill", "consolidated-backfill"]


def _by_id(result: object) -> dict[str, object]:
    return {j.job_id: j for j in result.jobs}  # type: ignore[attr-defined]


# Single 4-GPU node. Every policy produces the same schedule for these jobs:
#   J0 (4 GPUs, t=0)   runs 0..100
#   J1 (2 GPUs, t=10)  runs 100..200   (head from t=10)
#   J2 (3 GPUs, t=20)  runs 200..300   (head from t=100; only 2 GPUs free until J1 ends)
#   J3 (4 GPUs, t=150) runs 300..400   (head from t=200)
_CHAIN = [
    {"job_id": "J0", "submit_s": 0, "gpus": 4, "duration_s": 100, "nodes": 1},
    {"job_id": "J1", "submit_s": 10, "gpus": 2, "duration_s": 100, "nodes": 1},
    {"job_id": "J2", "submit_s": 20, "gpus": 3, "duration_s": 100, "nodes": 1},
    {"job_id": "J3", "submit_s": 150, "gpus": 4, "duration_s": 100, "nodes": 1},
]


@pytest.mark.parametrize("policy", _ALL_POLICIES)
def test_queue_len_and_queue_gpus_at_submit(policy: str) -> None:
    jobs = _by_id(schedule(_CHAIN, policy=policy, num_nodes=1, node_gpus=4))
    # J0 starts the instant it is submitted, so nothing (itself included) is pending.
    assert (jobs["J0"].queue_len, jobs["J0"].queue_gpus) == (0, 0)
    # J1 at t=10: J0 already started; only J1 itself (2 GPUs) is pending.
    assert (jobs["J1"].queue_len, jobs["J1"].queue_gpus) == (1, 2)
    # J2 at t=20: J1 (2 GPUs) and J2 itself (3 GPUs) are pending.
    assert (jobs["J2"].queue_len, jobs["J2"].queue_gpus) == (2, 5)
    # J3 at t=150: J1 started at 100; J2 (3 GPUs) and J3 itself (4 GPUs) are pending.
    assert (jobs["J3"].queue_len, jobs["J3"].queue_gpus) == (2, 7)


@pytest.mark.parametrize("policy", _ALL_POLICIES)
def test_queue_growth_default_window(policy: str) -> None:
    jobs = _by_id(schedule(_CHAIN, policy=policy, num_nodes=1, node_gpus=4))
    # Default X = 60 min = 3600 s covers the whole trace. GPUs submitted (self included) minus GPUs
    # started by submit_s, per second of window:
    w = 3600
    assert jobs["J0"].queue_gpu_growth_rate == pytest.approx((4 - 4) / w)  # J0 submitted and started
    assert jobs["J1"].queue_gpu_growth_rate == pytest.approx(((4 + 2) - 4) / w)  # J0, J1 in; only J0 started
    assert jobs["J2"].queue_gpu_growth_rate == pytest.approx(((4 + 2 + 3) - 4) / w)  # J0, J1, J2 in; only J0 started
    assert jobs["J3"].queue_gpu_growth_rate == pytest.approx(((4 + 2 + 3 + 4) - (4 + 2)) / w)  # J1 started at 100 too


@pytest.mark.parametrize("policy", _ALL_POLICIES)
def test_queue_growth_respects_window(policy: str) -> None:
    jobs = _by_id(schedule(_CHAIN, policy=policy, num_nodes=1, node_gpus=4, queue_growth_window_m=1.6))
    w = 1.6 * 60  # 96 s
    # J3: window (54, 150] holds only J3's own submission (4 GPUs) and J1's start at 100 (2 GPUs).
    assert jobs["J3"].queue_gpu_growth_rate == pytest.approx((4 - 2) / w)
    # J2: window (-76, 20] still contains J0, J1, J2 submissions and J0's start.
    assert jobs["J2"].queue_gpu_growth_rate == pytest.approx(((4 + 2 + 3) - 4) / w)


@pytest.mark.parametrize("policy", _ALL_POLICIES)
def test_gpu_slack_at_head_of_queue(policy: str) -> None:
    jobs = _by_id(schedule(_CHAIN, policy=policy, num_nodes=1, node_gpus=4))
    # J0: head at 0 on an empty cluster -> 4 requested - 4 idle.
    assert jobs["J0"].gpu_deficit == 0
    # J1: head at 10 while J0 holds all 4 GPUs -> 2 - 0 idle.
    assert jobs["J1"].gpu_deficit == 2
    # J2: head at 100; J0 has ended, J1 (2 GPUs) just started -> 3 - 2 idle.
    assert jobs["J2"].gpu_deficit == 1
    # J3: head at 200; J1 has ended, J2 (3 GPUs) just started -> 4 - 1 idle.
    assert jobs["J3"].gpu_deficit == 3


@pytest.mark.parametrize("policy", _ALL_POLICIES)
def test_negative_slack_when_cluster_has_room(policy: str) -> None:
    jobs = [{"job_id": "A", "submit_s": 0, "gpus": 3, "duration_s": 50, "nodes": 1}]
    res = _by_id(schedule(jobs, policy=policy, num_nodes=1, node_gpus=4))
    assert res["A"].gpu_deficit == 3 - 4
    assert res["A"].queue_len == 0 and res["A"].queue_gpus == 0 and res["A"].queue_gpu_growth_rate == 0
    # (submitted 3 GPUs, started 3 GPUs -> net 0)


@pytest.mark.parametrize("policy", _ALL_POLICIES)
def test_same_instant_submissions_count_as_pending(policy: str) -> None:
    jobs = [
        {"job_id": "A", "submit_s": 0, "gpus": 4, "duration_s": 10, "nodes": 1},
        {"job_id": "B", "submit_s": 0, "gpus": 4, "duration_s": 10, "nodes": 1},
    ]
    res = _by_id(schedule(jobs, policy=policy, num_nodes=1, node_gpus=4))
    # A and B are submitted at the same instant; A starts at 0 but B is still pending, so both see
    # exactly B pending (1 job, 4 GPUs) and a net inflow of 8 submitted - 4 started GPUs over 3600 s.
    for job_id in ("A", "B"):
        assert (res[job_id].queue_len, res[job_id].queue_gpus) == (1, 4)
        assert res[job_id].queue_gpu_growth_rate == pytest.approx((8 - 4) / 3600)
    # B is head at 0 while A (started at 0) holds every GPU.
    assert res["A"].gpu_deficit == 0
    assert res["B"].gpu_deficit == 4


@pytest.mark.parametrize("policy", _BACKFILL_POLICIES)
def test_backfilled_job_slack_evaluated_at_start(policy: str) -> None:
    # 4-GPU node. A (3 GPUs) runs 0..100; B (4 GPUs, t=1) is head and blocked until 100;
    # C (1 GPU, t=2) backfills at t=2 without ever reaching the head.
    jobs = [
        {"job_id": "A", "submit_s": 0, "gpus": 3, "duration_s": 100, "nodes": 1},
        {"job_id": "B", "submit_s": 1, "gpus": 4, "duration_s": 100, "nodes": 1},
        {"job_id": "C", "submit_s": 2, "gpus": 1, "duration_s": 10, "nodes": 1},
    ]
    res = _by_id(schedule(jobs, policy=policy, num_nodes=1, node_gpus=4))
    assert res["C"].start_s == 2
    assert res["C"].wait_gpus_s == 0  # never reached the head
    # Evaluated at start_s=2: A holds 3 GPUs, 1 idle -> gpu_deficit = 1 - 1 = 0 (<= 0, it fit).
    assert res["C"].gpu_deficit == 0
    assert res["A"].gpu_deficit == 3 - 4
    # C at t=2: B (4 GPUs) pending, A already started, C itself starts at t=2 (not pending).
    assert (res["C"].queue_len, res["C"].queue_gpus) == (1, 4)
    # Submitted A+B+C = 8 GPUs, started A+C = 4 GPUs, per second of the default 3600 s window.
    assert res["C"].queue_gpu_growth_rate == pytest.approx((3 + 4 + 1 - (3 + 1)) / 3600)


def test_invalid_queue_growth_window_raises() -> None:
    jobs = [{"job_id": "A", "submit_s": 0, "gpus": 1, "duration_s": 1, "nodes": 1}]
    for bad in (0, -5):
        with pytest.raises(ValueError, match="queue_growth_window_m"):
            schedule(jobs, num_nodes=1, node_gpus=1, queue_growth_window_m=bad)


# --------------------------------------------------------------------------------------------------
# Tunable flags: QUEUE_COUNT_SIMULTANEOUS_SUBMISSIONS / QUEUE_COUNT_SELF (kavier.sdk.cluster.core.metrics)
# --------------------------------------------------------------------------------------------------
# 4-GPU node. A, B, C are all submitted at t=0; A starts at once, B at 10, C at 20 (FCFS), so at t=0
# B and C are pending and A is not. D is submitted alone at t=5 and starts at 30 (still pending then).
_SIMULTANEOUS = [
    {"job_id": "A", "submit_s": 0, "gpus": 4, "duration_s": 10, "nodes": 1},
    {"job_id": "B", "submit_s": 0, "gpus": 4, "duration_s": 10, "nodes": 1},
    {"job_id": "C", "submit_s": 0, "gpus": 2, "duration_s": 10, "nodes": 1},
    {"job_id": "D", "submit_s": 5, "gpus": 1, "duration_s": 10, "nodes": 1},
]


def _queue(monkeypatch: pytest.MonkeyPatch, *, same: bool, me: bool) -> dict[str, object]:
    from kavier.sdk.cluster.core import metrics

    monkeypatch.setattr(metrics, "QUEUE_COUNT_SIMULTANEOUS_SUBMISSIONS", same)
    monkeypatch.setattr(metrics, "QUEUE_COUNT_SELF", me)
    return _by_id(schedule(_SIMULTANEOUS, policy="consolidated-fcfs", num_nodes=1, node_gpus=4))


def test_queue_flags_default_to_counting_everything(monkeypatch: pytest.MonkeyPatch) -> None:
    from kavier.sdk.cluster.core import metrics

    assert metrics.QUEUE_COUNT_SIMULTANEOUS_SUBMISSIONS is True and metrics.QUEUE_COUNT_SELF is True


def test_queue_len_counts_simultaneous_and_self(monkeypatch: pytest.MonkeyPatch) -> None:
    res = _queue(monkeypatch, same=True, me=True)
    assert res["A"].queue_len == 2  # B, C pending at t=0 (A started at once)
    assert res["B"].queue_len == 2 and res["C"].queue_len == 2
    assert res["D"].queue_len == 3  # B, C, and D itself at t=5


def test_queue_len_excluding_self(monkeypatch: pytest.MonkeyPatch) -> None:
    res = _queue(monkeypatch, same=True, me=False)
    assert res["A"].queue_len == 2  # A is not pending, so removing it changes nothing
    assert res["B"].queue_len == 1 and res["C"].queue_len == 1  # only the other waiter remains
    assert res["D"].queue_len == 2  # B, C


def test_queue_len_excluding_simultaneous_submissions(monkeypatch: pytest.MonkeyPatch) -> None:
    res = _queue(monkeypatch, same=False, me=True)
    assert res["A"].queue_len == 0  # B, C share its timestamp; A itself started at once
    assert res["B"].queue_len == 1 and res["C"].queue_len == 1  # each only counts itself
    assert res["D"].queue_len == 3  # nobody else shares t=5; B, C, D itself


def test_queue_len_excluding_both(monkeypatch: pytest.MonkeyPatch) -> None:
    res = _queue(monkeypatch, same=False, me=False)
    assert [res[j].queue_len for j in "ABC"] == [0, 0, 0]
    assert res["D"].queue_len == 2  # B, C (earlier submissions, still pending), not D


def test_queue_gpus_and_growth_follow_the_flags(monkeypatch: pytest.MonkeyPatch) -> None:
    w = 3600
    res = _queue(monkeypatch, same=True, me=True)
    assert res["B"].queue_gpus == 4 + 2
    # submitted A+B+C = 10 GPUs, started A = 4 within (t-3600, 0]
    assert res["B"].queue_gpu_growth_rate == pytest.approx((10 - 4) / w)
    res = _queue(monkeypatch, same=False, me=False)
    assert res["B"].queue_gpus == 0
    assert res["B"].queue_gpu_growth_rate == pytest.approx(0.0)  # nothing else in the window
    res = _queue(monkeypatch, same=True, me=False)
    # B excluded: submitted A+C = 6, started A = 4
    assert res["B"].queue_gpus == 2
    assert res["B"].queue_gpu_growth_rate == pytest.approx((6 - 4) / w)


@pytest.mark.parametrize("policy", _ALL_POLICIES)
def test_gpu_fit_ratios_at_head(policy: str, monkeypatch: pytest.MonkeyPatch) -> None:
    from kavier.sdk.cluster.core import metrics

    # Off by default, so gpu_fit_ratio is None. gpu_fit_ratio_spread is still computed.
    jobs = _by_id(schedule(_CHAIN, policy=policy, num_nodes=1, node_gpus=4))
    assert all(job.gpu_fit_ratio is None for job in jobs.values())
    # J3 reaches the head at t=200. Events at exactly t=200 are not counted, so only J1 (2 GPUs) holds the
    # node and 2 of the 4 GPUs J3 asks for are idle.
    assert jobs["J3"].gpu_fit_ratio_spread == 0.5
    # J0 never waits at the head, so it gets the default 1.0.
    assert jobs["J0"].gpu_fit_ratio_spread == 1.0

    monkeypatch.setattr(metrics, "COMPUTE_GPU_FIT_RATIO", True)
    jobs = _by_id(schedule(_CHAIN, policy=policy, num_nodes=1, node_gpus=4))
    assert jobs["J3"].gpu_fit_ratio == 0.0  # its one node has 2 idle GPUs, fewer than the 4 it needs
    assert jobs["J0"].gpu_fit_ratio == 1.0
    assert jobs["J3"].gpu_fit_ratio_spread == 0.5  # the flag does not change the spread ratio
