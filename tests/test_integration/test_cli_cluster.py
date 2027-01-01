"""End-to-end contract for ``kavier cluster`` (shells out to the real CLI).

Oracles are hand-derived from the schedule, never copied from a run: two 4-GPU jobs on a 4-GPU pool
serialize to [0,10] and [10,20] s, so makespan = 20 s and average wait = (0+10)/2 = 5 s.
"""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest

# The cluster simulator does not load without the policies
pytest.importorskip("admission_policies")


def _run(args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, "-m", "kavier.cli", "cluster", *args], capture_output=True, text=True)


def _write_jobs(tmp_path: Path) -> Path:
    jobs = tmp_path / "jobs.csv"
    jobs.write_text("submit_s,gpus,duration_s\n0,4,10\n0,4,10\n")
    return jobs


def test_cluster_cli_prints_cluster_summary(tmp_path: Path) -> None:
    jobs = _write_jobs(tmp_path)
    proc = _run(["--jobs", str(jobs), "--policy", "distributed-fcfs", "--num-nodes", "1", "--node-gpus", "4"])
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout[proc.stdout.index("{") :])
    assert payload["n_jobs"] == 2
    assert payload["makespan_s"] == pytest.approx(20.0)
    assert payload["avg_wait_s"] == pytest.approx(5.0)
    assert payload["cpu_only_jobs_count"] == 0
    assert payload["cpu_only_jobs_pct"] == 0.0


def test_cluster_cli_summary_counts_cpu_only_jobs(tmp_path: Path) -> None:
    # 1 of the 4 jobs asks for 0 GPUs, so it is 25% of the jobs.
    jobs = tmp_path / "jobs.csv"
    jobs.write_text("submit_s,gpus,duration_s\n0,4,10\n0,0,5\n0,2,10\n0,4,10\n")
    proc = _run(["--jobs", str(jobs), "--num-nodes", "1", "--node-gpus", "4"])
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout[proc.stdout.index("{") :])
    assert payload["n_jobs"] == 4
    assert payload["cpu_only_jobs_count"] == 1
    assert payload["cpu_only_jobs_pct"] == pytest.approx(25.0)


def test_cluster_cli_writes_per_job_csv(tmp_path: Path) -> None:
    jobs = _write_jobs(tmp_path)
    out = tmp_path / "per_job.csv"
    proc = _run(["--jobs", str(jobs), "--num-nodes", "1", "--node-gpus", "4", "--out", str(out)])
    assert proc.returncode == 0, proc.stderr
    lines = out.read_text().strip().splitlines()
    assert len(lines) == 3  # header + one row per scheduled job


def test_cluster_cli_missing_jobs_file_errors(tmp_path: Path) -> None:
    proc = _run(["--jobs", str(tmp_path / "nope.csv"), "--num-nodes", "1", "--node-gpus", "4"])
    assert proc.returncode != 0
    assert "nope.csv" in (proc.stderr + proc.stdout)


def test_cluster_cli_renders_timeline_plot(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    jobs = _write_jobs(tmp_path)
    out = tmp_path / "timeline.pdf"
    proc = _run(["--jobs", str(jobs), "--num-nodes", "1", "--node-gpus", "4", "--plot", str(out)])
    assert proc.returncode == 0, proc.stderr
    assert out.exists() and out.stat().st_size > 0  # the figure was rendered by the CLI


def test_backfill_with_node_topology_runs(tmp_path: Path) -> None:
    jobs = _write_jobs(tmp_path)  # reuse the file-writing helper already in this module
    proc = _run(["--jobs", str(jobs), "--policy", "distributed-backfill", "--num-nodes", "2", "--node-gpus", "8"])
    assert proc.returncode == 0
    summary = json.loads(proc.stdout)
    assert summary["policy"] == "distributed-backfill"
    assert summary["capacity_gpus"] == 16


def test_per_job_csv_has_nodes_column(tmp_path: Path) -> None:
    jobs = _write_jobs(tmp_path)
    out = tmp_path / "per_jobs.csv"
    proc = _run(["--jobs", str(jobs), "--num-nodes", "2", "--node-gpus", "8", "--out", str(out)])
    assert proc.returncode == 0
    header = out.read_text().splitlines()[0]
    assert "node:gpus" in header.split(",")
    assert "placement" in header.split(",")
    # The placement column spells the assignment out in words, e.g. "2 GPUs on node 0".
    assert "GPU" in out.read_text().splitlines()[1]


def test_per_job_csv_has_contention_columns_and_window_flag(tmp_path: Path) -> None:
    jobs = _write_jobs(tmp_path)  # two 4-GPU jobs at t=0 on a 4-GPU node
    out = tmp_path / "per_jobs.csv"
    args = ["--jobs", str(jobs), "--num-nodes", "1", "--node-gpus", "4"]
    proc = _run([*args, "--queue-growth-window-m", "1800", "--out", str(out)])
    assert proc.returncode == 0, proc.stderr
    rows = list(csv.DictReader(out.read_text().splitlines()))
    for col in ("queue_len", "queue_gpus", "queue_gpu_growth_rate", "gpu_deficit"):
        assert col in rows[0]
    # Second job: head at t=0 while the first holds all 4 GPUs -> gpu_deficit 4.
    assert rows[1]["gpu_deficit"] == "4"


def test_per_node_csv_is_written(tmp_path: Path) -> None:
    jobs = _write_jobs(tmp_path)
    out_nodes = tmp_path / "per_nodes.csv"
    proc = _run(["--jobs", str(jobs), "--num-nodes", "2", "--node-gpus", "8", "--out-nodes", str(out_nodes)])
    assert proc.returncode == 0
    lines = out_nodes.read_text().splitlines()
    assert lines[0].split(",") == [
        "node_id",
        "gpus",
        "jobs_hosted",
        "busy_gpu_s",
        "utilization",
        "peak_gpus_used",
        "idle_s",
        "energy_kwh",
    ]
    assert len(lines) == 1 + 2  # header + 2 node rows


def test_missing_topology_errors_friendly(tmp_path: Path) -> None:
    jobs = _write_jobs(tmp_path)
    proc = _run(["--jobs", str(jobs)])  # no --num-nodes/--node-gpus
    assert proc.returncode == 2
    assert "num_nodes" in proc.stderr


def _write_vc_jobs(tmp_path: Path) -> Path:
    jobs = tmp_path / "vc_jobs.csv"
    jobs.write_text("submit_s,gpus,duration_s,vc\n0,4,10,vc_a\n0,4,5,vc_a\n")
    return jobs


def test_cluster_cli_vc_quotas_delay_and_fairshare_column(tmp_path: Path) -> None:
    """--vc-quotas holds the second vc_a job until the first ends; the quota wait shows up as fairshare_delay_s."""
    jobs = _write_vc_jobs(tmp_path)
    quotas = tmp_path / "quotas.csv"
    quotas.write_text("vc,quota_gpus\nvc_a,4\n")
    out = tmp_path / "per_job.csv"
    args = ["--jobs", str(jobs), "--num-nodes", "1", "--node-gpus", "8", "--out", str(out)]
    proc = _run([*args, "--vc-quotas", str(quotas)])
    assert proc.returncode == 0, proc.stderr
    rows = list(csv.DictReader(out.read_text().splitlines()))
    assert float(rows[1]["start_s"]) == pytest.approx(10.0)
    assert float(rows[1]["fairshare_delay_s"]) == pytest.approx(10.0)
    assert float(rows[1]["fairshare_head_s"]) == pytest.approx(10.0)
    assert float(rows[1]["fairshare_behind_s"]) == pytest.approx(0.0)
    assert float(rows[1]["wait_gpus_s"]) == pytest.approx(10.0)  # the quota wait is part of the bucket


def test_cluster_cli_without_vc_quotas_ignores_vc_column(tmp_path: Path) -> None:
    jobs = _write_vc_jobs(tmp_path)
    out = tmp_path / "per_job.csv"
    proc = _run(["--jobs", str(jobs), "--num-nodes", "1", "--node-gpus", "8", "--out", str(out)])
    assert proc.returncode == 0, proc.stderr
    rows = list(csv.DictReader(out.read_text().splitlines()))
    assert float(rows[1]["start_s"]) == pytest.approx(0.0)
    assert float(rows[1]["fairshare_delay_s"]) == pytest.approx(0.0)
    assert float(rows[1]["fairshare_behind_s"]) == pytest.approx(0.0)
    assert float(rows[1]["fairshare_head_s"]) == pytest.approx(0.0)


def test_cluster_cli_vc_quotas_missing_column_errors(tmp_path: Path) -> None:
    jobs = _write_vc_jobs(tmp_path)
    quotas = tmp_path / "bad_quotas.csv"
    quotas.write_text("vc,gpus\nvc_a,4\n")
    proc = _run(["--jobs", str(jobs), "--num-nodes", "1", "--node-gpus", "8", "--vc-quotas", str(quotas)])
    assert proc.returncode != 0
    assert "quota_gpus" in proc.stderr


def test_cluster_cli_per_job_csv_has_vc_column_when_jobs_carry_a_vc(tmp_path: Path) -> None:
    """The per-job CSV gets a ``vc`` column (right after job_id) when the jobs CSV has VC labels."""
    jobs = _write_vc_jobs(tmp_path)
    out = tmp_path / "per_job.csv"
    proc = _run(["--jobs", str(jobs), "--num-nodes", "1", "--node-gpus", "8", "--out", str(out)])  # no quotas
    assert proc.returncode == 0, proc.stderr
    reader = csv.DictReader(out.read_text().splitlines())
    assert (reader.fieldnames or [])[:2] == ["job_id", "vc"]
    assert [r["vc"] for r in reader] == ["vc_a", "vc_a"]


def test_cluster_cli_per_job_csv_has_no_vc_column_without_vc_labels(tmp_path: Path) -> None:
    jobs = _write_jobs(tmp_path)  # no vc column
    out = tmp_path / "per_job.csv"
    proc = _run(["--jobs", str(jobs), "--num-nodes", "1", "--node-gpus", "4", "--out", str(out)])
    assert proc.returncode == 0, proc.stderr
    assert "vc" not in out.read_text().splitlines()[0].split(",")


def test_cluster_cli_dropped_job_row_keeps_its_vc(tmp_path: Path) -> None:
    jobs = tmp_path / "jobs.csv"
    jobs.write_text("job_id,submit_s,gpus,duration_s,vc\nj0,0,2,10,a\nj1,0,6,5,a\n")
    quotas = tmp_path / "quotas.csv"
    quotas.write_text("vc,quota_gpus\na,4\n")
    out = tmp_path / "per_job.csv"
    proc = _run(
        [
            "--jobs",
            str(jobs),
            "--num-nodes",
            "1",
            "--node-gpus",
            "8",
            "--vc-quotas",
            str(quotas),
            "--oversized",
            "drop",
            "--out",
            str(out),
        ]
    )
    assert proc.returncode == 0, proc.stderr
    rows = {r["job_id"]: r for r in csv.DictReader(out.read_text().splitlines())}
    assert rows["j0"]["vc"] == "a"
    assert rows["j1"]["vc"] == "a"  # dropped, but the VC is still known from the input


def _write_vc_queue_inputs(tmp_path: Path) -> tuple[Path, Path]:
    """Two vc_a jobs of 8 GPUs (quota 8: the second must wait for the first) and a small vc_b job.

    On 2 nodes x 8 GPUs: a0 runs [0,10]; a1 (submit 1) is held by vc_a's quota until t=10; b0 (submit 2)
    fits the free GPUs at once, but with one global FCFS queue it waits behind a1.
    """
    jobs = tmp_path / "vc_queue_jobs.csv"
    jobs.write_text("job_id,submit_s,gpus,duration_s,vc\na0,0,8,10,vc_a\na1,1,8,5,vc_a\nb0,2,2,5,vc_b\n")
    quotas = tmp_path / "vc_queue_quotas.csv"
    quotas.write_text("vc,quota_gpus\nvc_a,8\nvc_b,8\n")
    return jobs, quotas


def _run_vc_queue_cli(tmp_path: Path, *extra: str) -> dict[str, dict[str, str]]:
    jobs, quotas = _write_vc_queue_inputs(tmp_path)
    out = tmp_path / "per_job.csv"
    proc = _run(
        [
            "--jobs",
            str(jobs),
            "--policy",
            "distributed-fcfs",
            "--num-nodes",
            "2",
            "--node-gpus",
            "8",
            "--vc-quotas",
            str(quotas),
            "--out",
            str(out),
            *extra,
        ]
    )
    assert proc.returncode == 0, proc.stderr
    return {r["job_id"]: r for r in csv.DictReader(out.read_text().splitlines())}


def test_cluster_cli_vc_quotas_without_vc_queues_keeps_one_global_queue(tmp_path: Path) -> None:
    """Default: quotas cap each VC, but FCFS stays one global queue, so vc_b's job waits behind vc_a's blocked job."""
    rows = _run_vc_queue_cli(tmp_path)
    assert float(rows["a1"]["start_s"]) == pytest.approx(10.0)
    assert float(rows["b0"]["start_s"]) == pytest.approx(10.0)  # head-of-line blocked by a1
    assert float(rows["b0"]["wait_behind_jobs_s"]) == pytest.approx(8.0)  # submit 2 -> head at t=10
    assert float(rows["b0"]["queue_len"]) == 2  # a1 and itself, from the one global queue


def test_cluster_cli_vc_queues_gives_each_vc_its_own_queue(tmp_path: Path) -> None:
    """--vc-queues: vc_b's job is not held behind vc_a's quota-blocked job, and its queue metrics are per VC."""
    rows = _run_vc_queue_cli(tmp_path, "--vc-queues")
    assert float(rows["a1"]["start_s"]) == pytest.approx(10.0)  # still held by vc_a's quota, in order
    assert float(rows["a1"]["fairshare_delay_s"]) == pytest.approx(9.0)  # quota full on [1,10]
    assert float(rows["b0"]["start_s"]) == pytest.approx(2.0)  # starts at once
    assert float(rows["b0"]["wait_behind_jobs_s"]) == pytest.approx(0.0)
    assert float(rows["b0"]["queue_len"]) == 0  # vc_b's own queue is empty (a1 is in vc_a's queue)


def test_cluster_cli_vc_queues_without_vc_quotas_errors(tmp_path: Path) -> None:
    jobs, _ = _write_vc_queue_inputs(tmp_path)
    proc = _run(["--jobs", str(jobs), "--num-nodes", "2", "--node-gpus", "8", "--vc-queues"])
    assert proc.returncode == 2
    assert "vc_quotas" in proc.stderr


def test_cluster_cli_vc_quotas_that_change_during_the_run(tmp_path: Path) -> None:
    """A quotas CSV with ``start_s``. The second job waits for the quota of 8 GPUs at t=6, not for the first job."""
    jobs = _write_vc_jobs(tmp_path)
    quotas = tmp_path / "quotas.csv"
    quotas.write_text("start_s,vc,quota_gpus\n0,vc_a,4\n6,vc_a,8\n")
    out = tmp_path / "per_job.csv"
    args = ["--jobs", str(jobs), "--num-nodes", "1", "--node-gpus", "8", "--vc-quotas", str(quotas), "--out", str(out)]
    proc = _run([*args, "--vc-queues"])
    assert proc.returncode == 0, proc.stderr
    rows = list(csv.DictReader(out.read_text().splitlines()))
    assert [float(row["start_s"]) for row in rows] == [0, 6]
    proc = _run(args)
    assert proc.returncode == 2
    assert "vc_queues" in proc.stderr


def test_cluster_cli_cluster_size_that_changes_during_the_run(tmp_path: Path) -> None:
    """``--cluster-size``. The second job (4 GPUs) waits for the second 4-GPU node at t=6."""
    jobs = _write_vc_jobs(tmp_path)
    quotas = tmp_path / "quotas.csv"
    quotas.write_text("vc,quota_gpus\nvc_a,8\n")
    size = tmp_path / "size.csv"
    size.write_text("start_s,gpus\n0,4\n6,8\n")
    out = tmp_path / "per_job.csv"
    args = ["--jobs", str(jobs), "--node-gpus", "4", "--vc-quotas", str(quotas), "--vc-queues", "--out", str(out)]
    proc = _run([*args, "--num-nodes", "1", "--cluster-size", str(size)])
    assert proc.returncode == 0, proc.stderr
    assert [float(row["start_s"]) for row in csv.DictReader(out.read_text().splitlines())] == [0, 6]
    # 4 GPUs for 6 s and 8 GPUs for 5 s, over 11 s
    assert json.loads(proc.stdout)["capacity_gpus"] == pytest.approx(64 / 11)
    proc = _run([*args, "--num-nodes", "2", "--cluster-size", str(size)])
    assert proc.returncode == 2
    assert "starts with 4 GPUs" in proc.stderr


def test_cluster_cli_reports_drop_reason_in_summary_and_csv(tmp_path: Path) -> None:
    """With ``--oversized drop`` a job bigger than its VC quota is dropped; the reason is in the JSON and the CSV."""
    jobs = tmp_path / "jobs.csv"
    jobs.write_text("job_id,submit_s,gpus,duration_s,vc\nj0,0,2,10,a\nj1,0,6,5,a\n")
    quotas = tmp_path / "quotas.csv"
    quotas.write_text("vc,quota_gpus\na,4\n")
    out = tmp_path / "per_job.csv"
    proc = _run(
        [
            "--jobs",
            str(jobs),
            "--policy",
            "distributed-backfill",
            "--num-nodes",
            "1",
            "--node-gpus",
            "8",
            "--vc-quotas",
            str(quotas),
            "--oversized",
            "drop",
            "--out",
            str(out),
        ]
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout[proc.stdout.index("{") :])
    assert payload["dropped"] == ["j1"]
    assert payload["drop_reasons"]["j1"].startswith("vc quota")
    rows = {r["job_id"]: r for r in csv.DictReader(out.read_text().splitlines())}
    assert rows["j0"]["drop_reason"] == ""
    assert rows["j1"]["drop_reason"].startswith("vc quota")
    assert rows["j1"]["start_s"] == ""  # a dropped job never started
