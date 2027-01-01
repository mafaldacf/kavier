"""Tests for VC quotas that change during a run (``vc_quota_changes``). The expected times are worked out by hand."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import pytest

import admission_policies
from kavier.cli.cluster import _load_vc_quotas
from kavier.sdk.cluster import schedule
from kavier.sdk.cluster.core.vc_quota_schedule import VcQuotaChange, VcQuotaSchedule
from kavier.sdk.cluster.facade import ClusterSimResult

POLICIES = ["consolidated-fcfs", "consolidated-backfill"]


def _run(jobs: list[tuple[float, int, float, str]], **kwargs: Any) -> ClusterSimResult:
    """Simulate ``(submit_s, gpus, duration_s, vc)`` jobs on one 8-GPU node, with a queue per VC."""
    specs = [
        {"submit_s": s, "gpus": g, "duration_s": d, "nodes": 1, "job_id": str(i), "vc": vc}
        for i, (s, g, d, vc) in enumerate(jobs)
    ]
    return schedule(specs, **{"num_nodes": 1, "node_gpus": 8, "vc_queues": True, **kwargs})


def _starts(result: ClusterSimResult) -> dict[str, float]:
    return {record.job_id: record.start_s for record in result.jobs}


@pytest.mark.parametrize("policy", POLICIES)
def test_waiting_job_starts_when_the_quota_grows(policy: str) -> None:
    # Job 1 waits for the quota (4 of 4 GPUs used) until the quota is 8 at t=30
    result = _run(
        [(0, 4, 100, "a"), (0, 4, 100, "a")], policy=policy, vc_quotas={"a": 4}, vc_quota_changes=[(30, "a", 8)]
    )
    assert _starts(result) == {"0": 0, "1": 30}
    assert result.jobs[1].fairshare_delay_s == pytest.approx(30)


@pytest.mark.parametrize("policy", POLICIES)
def test_running_jobs_finish_when_the_quota_shrinks(policy: str) -> None:
    # The quota is 4 from t=10. Job 1 ends at 50, but job 0 still uses the 4 GPUs, so job 2 starts at 100.
    # The jobs of the other VC are not affected.
    result = _run(
        [(0, 4, 100, "a"), (0, 4, 50, "a"), (20, 4, 10, "a"), (60, 4, 10, "b")],
        policy=policy,
        vc_quotas={"a": 8, "b": 8},
        vc_quota_changes=[(10, "a", 4)],
    )
    assert _starts(result) == {"0": 0, "1": 0, "2": 100, "3": 60}


@pytest.mark.parametrize("policy", POLICIES)
def test_waiting_job_larger_than_the_new_quota_is_capped_when_it_starts(policy: str) -> None:
    # Job 1 (8 GPUs) waits for job 0 while the quota shrinks to 2. It starts with 2 GPUs at t=100.
    # Jobs 2 and 3 follow one by one, so job 1 gives back 2 GPUs of the quota, not 8.
    result = _run(
        [(0, 8, 100, "a"), (5, 8, 20, "a"), (6, 2, 10, "a"), (7, 2, 10, "a")],
        policy=policy,
        vc_quotas={"a": 8},
        vc_quota_changes=[(10, "a", 2)],
    )
    assert _starts(result) == {"0": 0, "1": 100, "2": 120, "3": 130}
    assert [record.gpus for record in result.jobs] == [8, 2, 2, 2]


@pytest.mark.parametrize("policy", POLICIES)
def test_capped_job_does_not_use_more_nodes_than_gpus(policy: str) -> None:
    jobs = [
        {"submit_s": submit_s, "gpus": 8, "duration_s": 10, "nodes": 4, "job_id": str(i), "vc": "a"}
        for i, submit_s in enumerate((0, 1))
    ]
    result = schedule(
        jobs,
        policy=policy,
        num_nodes=4,
        node_gpus=2,
        vc_quotas={"a": 8},
        vc_quota_changes=[(5, "a", 2)],
        vc_queues=True,
    )
    assert [record.gpus for record in result.jobs] == [8, 2]
    assert [len(record.nodes) for record in result.jobs] == [4, 2]


@pytest.mark.parametrize("policy", POLICIES)
def test_new_job_is_capped_to_the_quota_of_its_submission(policy: str) -> None:
    result = _run(
        [(0, 8, 5, "a"), (20, 8, 5, "a"), (40, 8, 5, "a")],
        policy=policy,
        vc_quotas={"a": 8},
        vc_quota_changes=[(10, "a", 4), (30, "a", 6)],
    )
    assert [record.gpus for record in result.jobs] == [8, 4, 6]
    assert _starts(result) == {"0": 0, "1": 20, "2": 40}


@pytest.mark.parametrize("policy", POLICIES)
def test_jobs_wait_until_their_vc_opens(policy: str) -> None:
    result = _run([(0, 8, 10, "a")], policy=policy, vc_quotas={"a": 0}, vc_quota_changes=[(40, "a", 4)])
    assert _starts(result) == {"0": 40}
    assert result.jobs[0].gpus == 4


@pytest.mark.parametrize("policy", POLICIES)
def test_job_of_a_vc_that_closes_for_good_is_dropped(policy: str) -> None:
    # Job 1 is waiting when the VC closes, job 2 arrives later
    result = _run(
        [(0, 4, 100, "a"), (5, 4, 10, "a"), (20, 4, 10, "a")],
        policy=policy,
        vc_quotas={"a": 4},
        vc_quota_changes=[(10, "a", 0)],
    )
    assert _starts(result) == {"0": 0}
    assert result.dropped == ["1", "2"]
    assert result.drop_reasons["1"] == "vc quota: requests 4 GPUs but VC 'a' quota is 0"


@pytest.mark.parametrize("policy", POLICIES)
def test_changes_to_the_same_quota_change_nothing(policy: str) -> None:
    rng = random.Random(3)
    jobs = [(10.0 * i, rng.choice([1, 2, 4, 8]), float(rng.choice([20, 90])), rng.choice("abc")) for i in range(200)]
    quotas = {"a": 4, "b": 6}  # c has no quota
    changes = [(7.0 * i, vc, gpus) for i in range(300) for vc, gpus in quotas.items()]
    # The fair-share delay is charged from event to event. The 0-GPU jobs give both runs the same events.
    jobs += [(7.0 * i, 0, 0.0, "cpu") for i in range(300)]
    with pytest.warns(UserWarning, match="have no row in the VC quotas"):
        static = _run(jobs, policy=policy, vc_quotas=quotas)
        changing = _run(jobs, policy=policy, vc_quotas=quotas, vc_quota_changes=changes)
    assert sum(record.fairshare_delay_s for record in static.jobs) > 0
    assert changing.jobs == static.jobs


@pytest.mark.parametrize("policy", POLICIES)
def test_running_gpus_never_grow_above_the_quota_of_the_time(policy: str) -> None:
    rng = random.Random(5)
    jobs = [(5.0 * i, rng.choice([1, 2, 4, 8]), float(rng.choice([20, 90])), rng.choice("ab")) for i in range(200)]
    changes = [(50.0 * i, vc, rng.choice([2, 4, 8])) for i in range(1, 60) for vc in "ab"]
    result = _run(jobs, policy=policy, vc_quotas={"a": 4, "b": 4}, vc_quota_changes=changes, num_nodes=2)
    assert not result.dropped
    vc_of = {str(i): job[3] for i, job in enumerate(jobs)}
    for job in result.jobs:
        vc = vc_of[job.job_id]
        quota = ([4] + [gpus for time_s, changed, gpus in changes if changed == vc and time_s <= job.start_s])[-1]
        running = [r for r in result.jobs if vc_of[r.job_id] == vc and r.start_s <= job.start_s < r.end_s]
        assert sum(r.gpus for r in running) <= quota


@pytest.mark.parametrize("policy", POLICIES)
def test_admission_policy_gets_the_quota_at_each_arrival(policy: str, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[tuple[float, int | None, bool]] = []
    original = admission_policies.Observe.admit

    def admit(self: Any, now: float, idx: int, gpus: int, duration_s: float, pending: Any, running: Any, *rest: Any):
        fits, quota_gpus = rest[0], rest[1]
        seen.append((now, quota_gpus, fits(6)))
        return original(self, now, idx, gpus, duration_s, pending, running, *rest)

    monkeypatch.setattr(admission_policies.Observe, "admit", admit)
    _run(
        [(0, 1, 5, "a"), (10, 1, 5, "a"), (20, 1, 5, "a")],
        policy=policy,
        vc_quotas={"a": 4},
        vc_quota_changes=[(10, "a", 8), (15, "a", 2)],
    )
    assert seen == [(0, 4, False), (10, 8, True), (20, 2, False)]


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"policy": "distributed-backfill"}, "consolidated policy"),
        ({"vc_queues": False}, "vc_queues=True"),
        ({"oversized": "drop"}, "oversized='cap'"),
        ({"vc_quota_changes": [(5, "b", 4)]}, "no quota at the start"),
        ({"vc_quota_changes": [(5, "a", -1)]}, ">= 0 GPUs"),
    ],
)
def test_unsupported_changes_are_rejected(kwargs: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _run([(0, 1, 5, "a")], **{"vc_quotas": {"a": 4}, "vc_quota_changes": [(5, "a", 8)], **kwargs})


def test_schedule_applies_changes_in_time_order() -> None:
    quotas = VcQuotaSchedule(
        {"a": 0, "b": 1}, [VcQuotaChange(20, "a", 0), VcQuotaChange(10, "a", 4), VcQuotaChange(30, "a", 6)]
    )
    assert (quotas.now, quotas.next_change_s) == ({"a": 0, "b": 1}, 10)
    quotas.advance(10)
    assert (quotas.now, quotas.next_change_s) == ({"a": 4, "b": 1}, 20)
    quotas.advance(99)
    assert (quotas.now, quotas.next_change_s) == ({"a": 6, "b": 1}, None)
    # Closed until 10 and from 20 to 30
    assert [quotas.first_open_quota("a", time_s) for time_s in (0, 10, 19, 20, 30)] == [4, 4, 4, 6, 6]
    assert quotas.first_open_quota("b", 50) == 1


def test_quotas_csv_with_start_s(tmp_path: Path) -> None:
    path = tmp_path / "quotas.csv"
    path.write_text("start_s,vc,quota_gpus\n100,a,8\n-50,a,4.0\n20,b,2\n200,a,6\n")
    # The first row of a VC also covers the time before it
    assert _load_vc_quotas(path) == ({"a": 4, "b": 2}, [(100, "a", 8), (200, "a", 6)])


def test_quotas_csv_without_start_s_has_no_changes(tmp_path: Path) -> None:
    path = tmp_path / "quotas.csv"
    path.write_text("vc,quota_gpus\na,8\nb,2\n")
    assert _load_vc_quotas(path) == ({"a": 8, "b": 2}, [])


def test_quotas_csv_with_two_rows_for_the_same_time_is_an_error(tmp_path: Path) -> None:
    path = tmp_path / "quotas.csv"
    path.write_text("start_s,vc,quota_gpus\n0,a,8\n0,a,4\n")
    with pytest.raises(ValueError, match="two rows for VC 'a' at start_s 0"):
        _load_vc_quotas(path)
