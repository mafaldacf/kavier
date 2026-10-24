"""Heterogeneous clusters: ``schedule(node_capacities=...)`` and ``kavier cluster --node-capacities``.

Oracles are hand-derived. The cluster ``{2: 2, 8: 1}`` is nodes [2, 2, 8] (12 GPUs). Pack placement
fills the least-free node first (id breaks ties), largest replica first.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from kavier.cli.cluster import parse_node_capacities
from kavier.sdk.cluster import schedule

_CAPS = {2: 2, 8: 1}  # nodes 0,1 -> 2 GPUs; node 2 -> 8 GPUs


def _job(job_id: str, gpus: int, nodes: int = 1, submit_s: float = 0, duration_s: float = 10) -> dict:
    return {"job_id": job_id, "submit_s": submit_s, "gpus": gpus, "duration_s": duration_s, "nodes": nodes}


def test_mapping_and_list_specs_are_equivalent_and_report_capacity() -> None:
    jobs = [_job("a", 2)]
    by_map = schedule(jobs, node_capacities=_CAPS)
    by_list = schedule(jobs, node_capacities=[2, 2, 8])
    assert by_map.cluster.capacity_gpus == by_list.cluster.capacity_gpus == 12
    assert [n.gpus for n in by_map.nodes] == [2, 2, 8]


def test_user_example_cluster_has_552_nodes_and_2490_gpus() -> None:
    res = schedule([_job("a", 8)], node_capacities={2: 321, 8: 231})
    assert len(res.nodes) == 552
    assert res.cluster.capacity_gpus == 2490


def test_gpus_is_split_evenly_over_nodes_with_remainder_first() -> None:
    # 5 GPUs over 2 nodes -> [3, 2]: only node 2 (8) fits the 3; pack puts the 2 on node 0.
    res = schedule([_job("a", 5, nodes=2)], node_capacities=_CAPS)
    assert res.jobs[0].nodes == ((0, 2), (2, 3))


def test_even_split_uses_gpus_over_nodes_per_node() -> None:
    res = schedule([_job("a", 4, nodes=2)], node_capacities=_CAPS)
    assert res.jobs[0].nodes == ((0, 2), (1, 2))


def test_replica_never_exceeds_its_nodes_capacity() -> None:
    # Two 8-GPU replicas need two 8-GPU nodes but only one exists -> infeasible; drop skips it.
    res = schedule([_job("a", 16, nodes=2)], node_capacities=_CAPS, oversized="drop")
    assert res.dropped == ["a"]


def test_cap_lowers_gpus_to_the_largest_that_fits() -> None:
    # Nodes [2, 2, 8]: 12 GPUs fits no width ([12], [6, 6], [4, 4, 4]), so the job is lowered to the
    # largest value that fits: 8 GPUs on the single 8-GPU node (7 spread over 3 nodes would be smaller).
    res = schedule([_job("a", 12, nodes=1)], node_capacities=_CAPS)
    assert res.jobs[0].gpus == 8
    assert res.jobs[0].nodes == ((2, 8),)


def test_cap_keeps_gpus_when_widening_is_enough() -> None:
    res = schedule([_job("a", 4, nodes=1), _job("b", 12, nodes=1)], node_capacities={4: 3})
    assert [j.gpus for j in res.jobs] == [4, 12]
    assert res.jobs[1].nodes == ((0, 4), (1, 4), (2, 4))


def test_cap_lowers_gpus_when_no_width_fits() -> None:
    # Nodes [8, 1]: 9 GPUs never splits evenly onto them, so the job drops to 8 GPUs on the 8-GPU node.
    res = schedule([_job("a", 9, nodes=1)], node_capacities=[8, 1])
    assert res.jobs[0].gpus == 8
    assert res.jobs[0].nodes == ((0, 8),)


def test_cap_clamps_to_total_capacity() -> None:
    res = schedule([_job("a", 99, nodes=2)], node_capacities=_CAPS)
    assert res.jobs[0].gpus <= 12


def test_cap_never_raises_for_infeasible_jobs() -> None:
    res = schedule([_job("a", 16, nodes=2), _job("b", 13, nodes=1)], node_capacities=_CAPS, oversized="cap")
    assert res.dropped == []
    assert len(res.jobs) == 2


def test_strict_still_rejects_gpus_above_total_capacity() -> None:
    with pytest.raises(ValueError, match="cluster capacity"):
        schedule([_job("a", 16, nodes=2)], node_capacities=_CAPS, oversized="strict")


def test_job_waits_for_a_node_big_enough() -> None:
    # First job holds the only 8-GPU node for 10s; the second needs it too -> starts at 10.
    res = schedule(
        [_job("a", 8, duration_s=10), _job("b", 8, submit_s=1)],
        node_capacities=_CAPS,
        policy="consolidated-fcfs",
    )
    assert {j.job_id: j.start_s for j in res.jobs} == {"a": 0, "b": 10}


def test_backfill_small_job_runs_past_blocked_big_job() -> None:
    res = schedule(
        [_job("a", 8, duration_s=10), _job("b", 8, submit_s=1), _job("c", 2, submit_s=2)],
        node_capacities=_CAPS,
        policy="consolidated-backfill",
    )
    starts = {j.job_id: j.start_s for j in res.jobs}
    assert starts["c"] == 2  # backfills onto a 2-GPU node while b waits for the 8-GPU node
    assert starts["b"] == 10


def test_node_utilization_uses_each_nodes_own_capacity() -> None:
    # One 2-GPU replica on node 0 for 10s over a 10s makespan: node 0 util = 2*10 / (2*10) = 1.0.
    res = schedule([_job("a", 2)], node_capacities=_CAPS)
    assert res.nodes[0].utilization == pytest.approx(1.0)
    assert res.nodes[2].utilization == pytest.approx(0.0)


@pytest.mark.parametrize("policy", ["distributed-fcfs", "distributed-backfill"])
def test_distributed_policies_are_rejected(policy: str) -> None:
    with pytest.raises(ValueError, match="not supported with heterogeneous"):
        schedule([_job("a", 2)], node_capacities=_CAPS, policy=policy)


def test_cannot_combine_with_homogeneous_args() -> None:
    with pytest.raises(ValueError, match="not both"):
        schedule([_job("a", 2)], node_capacities=_CAPS, num_nodes=3, node_gpus=8)


def test_jobs_must_state_nodes() -> None:
    with pytest.raises(ValueError, match="'nodes' is required"):
        schedule([{"submit_s": 0, "gpus": 2, "duration_s": 1}], node_capacities=_CAPS)


def test_dataframe_input() -> None:
    pd = pytest.importorskip("pandas")
    df = pd.DataFrame(
        [
            {"submit_s": 0, "gpus": 4, "duration_s": 1, "nodes": 2},
            {"submit_s": 0, "gpus": 2, "duration_s": 1, "nodes": 1},
        ]
    )
    assert schedule(df, node_capacities=_CAPS).jobs[0].nodes == ((0, 2), (1, 2))


def test_homogeneous_behaviour_is_unchanged() -> None:
    res = schedule([{"submit_s": 0, "gpus": 12, "duration_s": 1, "nodes": 2}], num_nodes=2, node_gpus=8)
    assert res.jobs[0].nodes == ((0, 6), (1, 6))


def test_parse_node_capacities() -> None:
    assert parse_node_capacities("2x321,8x231") == {2: 321, 8: 231}
    for bad in ("8", "8x", "x4", "0x4", "8x0", "8x2,8x3", "ax2"):
        with pytest.raises(ValueError):
            parse_node_capacities(bad)


def _cli(args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, "-m", "kavier.cli", "cluster", *args], capture_output=True, text=True)


def test_cli_node_capacities_end_to_end(tmp_path: Path) -> None:
    jobs = tmp_path / "jobs.csv"
    jobs.write_text('submit_s,gpus,duration_s,nodes\n0,4,10,2\n')
    proc = _cli(["--jobs", str(jobs), "--node-capacities", "2x2,8x1"])
    assert proc.returncode == 0, proc.stderr
    assert '"capacity_gpus": 12' in proc.stdout


def test_cli_rejects_distributed_policy_with_node_capacities(tmp_path: Path) -> None:
    jobs = tmp_path / "jobs.csv"
    jobs.write_text('submit_s,gpus,duration_s,nodes\n0,2,10,1\n')
    proc = _cli(["--jobs", str(jobs), "--policy", "distributed-fcfs", "--node-capacities", "2x2,8x1"])
    assert proc.returncode != 0
    assert "not supported with heterogeneous" in proc.stderr
