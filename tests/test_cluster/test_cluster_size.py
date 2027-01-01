"""Tests for a cluster that grows and shrinks (``cluster_size_changes``). The expected values are worked out by hand."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import pytest

import admission_policies
from kavier.cli.cluster import _load_cluster_size
from kavier.sdk.cluster import schedule
from kavier.sdk.cluster.facade import ClusterSimResult

POLICIES = ["consolidated-fcfs", "consolidated-backfill"]


def _run(jobs: list[tuple[float, int, float]], num_nodes: int, **kwargs: Any) -> ClusterSimResult:
    """Simulate ``(submit_s, gpus, duration_s)`` jobs of one VC on nodes of 8 GPUs."""
    specs = [
        {"submit_s": s, "gpus": g, "duration_s": d, "nodes": max(1, g // 8), "job_id": str(i), "vc": "a"}
        for i, (s, g, d) in enumerate(jobs)
    ]
    kwargs = {"vc_quotas": {"a": 1000}, "vc_queues": True, **kwargs}
    return schedule(specs, num_nodes=num_nodes, node_gpus=8, **kwargs)


def _starts(result: ClusterSimResult) -> list[float]:
    return [record.start_s for record in result.jobs]


@pytest.mark.parametrize("policy", POLICIES)
def test_waiting_job_starts_when_the_cluster_grows(policy: str) -> None:
    result = _run([(0, 8, 100), (0, 8, 100)], 1, policy=policy, cluster_size_changes=[(30, 2)])
    assert _starts(result) == [0, 30]
    # 8 GPUs for 30 s and 16 GPUs for 100 s are 1840 GPU-seconds, and the jobs use 1600
    assert result.cluster.capacity_gpus == pytest.approx(1840 / 130)
    assert result.cluster.utilization == pytest.approx(1600 / 1840)
    assert result.timeline.capacity_steps == [(0, 8), (30, 16)]
    # Node 1 is in the cluster for its last 100 s, and always busy
    assert [node.utilization for node in result.nodes] == pytest.approx([100 / 130, 1])
    assert [node.idle_s for node in result.nodes] == pytest.approx([30, 0])


@pytest.mark.parametrize("policy", POLICIES)
def test_removed_node_leaves_when_its_job_ends(policy: str) -> None:
    # Both nodes are full at t=10. Node 1 takes no new jobs and leaves at t=50, so jobs 2 and 3 run on node 0.
    jobs = [(0, 8, 100), (0, 8, 50), (20, 8, 10), (20, 8, 10)]
    result = _run(jobs, 2, policy=policy, cluster_size_changes=[(10, 1)])
    assert [record.end_s for record in result.jobs[:2]] == [100, 50]
    assert _starts(result) == [0, 0, 100, 110]
    assert [record.nodes for record in result.jobs] == [((0, 8),), ((1, 8),), ((0, 8),), ((0, 8),)]
    assert result.timeline.capacity_steps == [(0, 16), (50, 8)]
    assert result.cluster.utilization == pytest.approx(1)
    assert [(node.utilization, node.idle_s) for node in result.nodes] == [(1, 0), (1, 0)]


@pytest.mark.parametrize("policy", POLICIES)
def test_idle_nodes_are_removed_first(policy: str) -> None:
    result = _run([(0, 8, 100), (20, 8, 10)], 3, policy=policy, cluster_size_changes=[(10, 1)])
    assert _starts(result) == [0, 100]
    assert result.timeline.capacity_steps == [(0, 24), (10, 8)]
    # Job 1 reaches the head at t=20. The removed nodes are empty, but their GPUs are not idle GPUs.
    assert result.jobs[1].gpu_deficit == 8
    assert result.jobs[1].gpu_fit_ratio_spread == 0


@pytest.mark.parametrize("policy", POLICIES)
def test_node_that_still_runs_a_job_comes_back_first(policy: str) -> None:
    # Node 1 (4 GPUs in use) is removed at t=10 and comes back at t=20 with its 4 free GPUs
    jobs = [(0, 8, 100), (0, 4, 100), (15, 4, 100), (15, 8, 10)]
    result = _run(jobs, 2, policy=policy, cluster_size_changes=[(10, 1), (20, 2)])
    assert _starts(result) == [0, 0, 20, 100]
    assert result.jobs[2].nodes == ((1, 4),)
    assert result.jobs[2].gpu_deficit == 4  # no idle GPUs at t=15
    assert result.timeline.capacity_steps == [(0, 16)]  # node 1 never left
    assert result.cluster.capacity_gpus == 16


@pytest.mark.parametrize("policy", POLICIES)
def test_jobs_are_limited_to_the_smallest_size(policy: str) -> None:
    result = _run([(0, 24, 10), (60, 24, 10)], 3, policy=policy, cluster_size_changes=[(50, 2), (100, 4)])
    assert [record.gpus for record in result.jobs] == [16, 16]
    assert not result.dropped


@pytest.mark.parametrize("policy", POLICIES)
def test_policies_only_get_sizes_that_fit_the_smallest_cluster(policy: str, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[list[int]] = []
    original = admission_policies.Observe.admit

    def admit(self: Any, now: float, idx: int, gpus: int, duration_s: float, pending: Any, running: Any, *rest: Any):
        seen.append([size for size in (8, 16, 24, 32) if rest[0](size)])
        return original(self, now, idx, gpus, duration_s, pending, running, *rest)

    monkeypatch.setattr(admission_policies.Observe, "admit", admit)
    _run([(0, 8, 10), (60, 8, 10)], 3, policy=policy, cluster_size_changes=[(50, 2), (55, 4)])
    assert seen == [[8, 16], [8, 16]]


@pytest.mark.parametrize("policy", POLICIES)
def test_changes_to_the_same_size_change_nothing(policy: str) -> None:
    rng = random.Random(3)
    jobs = [(10.0 * i, rng.choice([1, 2, 4, 8, 16]), float(rng.choice([20, 90]))) for i in range(200)]
    jobs += [(7.0 * i, 0, 0.0) for i in range(300)]  # the fair-share delay is charged from event to event
    fixed = _run(jobs, 3, policy=policy, vc_quotas={"a": 20})
    changing = _run(
        jobs, 3, policy=policy, vc_quotas={"a": 20}, cluster_size_changes=[(7.0 * i, 3) for i in range(300)]
    )
    assert changing.jobs == fixed.jobs
    assert changing.cluster == fixed.cluster
    assert changing.nodes == fixed.nodes
    assert changing.timeline == fixed.timeline


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("placement", ["pack", "spread"])
def test_jobs_only_start_on_the_nodes_of_the_time(policy: str, placement: str) -> None:
    rng = random.Random(11)
    jobs = [(5.0 * i, rng.choice([1, 2, 4, 8, 16]), float(rng.choice([20, 90, 200]))) for i in range(300)]
    changes = [(40.0 * i, rng.choice([2, 3, 4, 6])) for i in range(1, 80)]
    result = _run(jobs, 4, policy=policy, placement=placement, cluster_size_changes=changes)
    assert not result.dropped
    assert 0 < result.cluster.utilization <= 1
    assert all(0 <= node.utilization <= 1 + 1e-9 for node in result.nodes)
    busy_gpu_s = sum(record.gpus * record.runtime_s for record in result.jobs)
    assert sum(node.busy_gpu_s for node in result.nodes) == pytest.approx(busy_gpu_s)
    for job in result.jobs:
        since_s, size = ([(0.0, 4)] + [change for change in changes if change[0] <= job.start_s])[-1]
        running = [r for r in result.jobs if r.start_s <= job.start_s < r.end_s]
        started_since = {node_id for r in running if r.start_s >= since_s for node_id, _ in r.nodes}
        assert len(started_since) <= size
        for node_id, _ in job.nodes:
            assert sum(gpus for r in running for n, gpus in r.nodes if n == node_id) <= 8


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"policy": "distributed-backfill"}, "consolidated policy"),
        ({"vc_queues": False}, "vc_queues=True"),
        ({"cluster_size_changes": [(5, 0)]}, "at least 1 node"),
    ],
)
def test_unsupported_changes_are_rejected(kwargs: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _run([(0, 1, 5)], 2, **{"cluster_size_changes": [(5, 1)], **kwargs})


def test_changes_need_nodes_of_the_same_size() -> None:
    job = {"submit_s": 0, "gpus": 1, "duration_s": 5, "nodes": 1, "job_id": "0", "vc": "a"}
    with pytest.raises(ValueError, match="heterogeneous"):
        schedule([job], node_capacities=[8, 4], vc_quotas={"a": 4}, vc_queues=True, cluster_size_changes=[(5, 1)])


def test_cluster_size_csv(tmp_path: Path) -> None:
    path = tmp_path / "size.csv"
    path.write_text("start_s,date,gpus\n90,x,24\n-10,x,16\n50,x,8.0\n")
    assert _load_cluster_size(path, 2, 8) == [(50, 1), (90, 3)]


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("start_s\n0\n", "missing required column.*gpus"),
        ("start_s,gpus\n", "no rows"),
        ("start_s,gpus\n0,16\n0,8\n", "two rows at start_s 0"),
        ("start_s,gpus\n0,16\n5,12\n", "not a whole number of 8-GPU nodes"),
        ("start_s,gpus\n0,24\n", "starts with 24 GPUs, but --num-nodes x --node-gpus is 16"),
    ],
)
def test_wrong_cluster_size_csv_is_an_error(tmp_path: Path, text: str, message: str) -> None:
    path = tmp_path / "size.csv"
    path.write_text(text)
    with pytest.raises(ValueError, match=message):
        _load_cluster_size(path, 2, 8)


def test_plot_of_a_cluster_that_grows(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    from kavier.sdk.cluster.plot import plot_timeline

    result = _run([(0, 8, 100), (0, 8, 100)], 1, cluster_size_changes=[(30, 2)])
    info = plot_timeline(result, str(tmp_path / "timeline.png"))
    assert info["cluster_gpus"] == 16  # the largest size
    assert (tmp_path / "timeline.png").stat().st_size > 0
