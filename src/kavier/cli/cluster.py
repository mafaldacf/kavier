"""``kavier cluster`` subcommand: simulate a fixed GPU cluster running jobs of known duration.

Reads a jobs CSV (``submit_s,gpus,duration_s[,nodes,power_w_per_gpu,job_id]``), runs the FIFO/backfill
cluster simulator, prints the per-cluster summary as JSON to stdout, and optionally writes the per-job
schedule to a CSV. All modelling lives in :mod:`kavier.sdk.cluster`; this module is CLI glue only.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from kavier.cli._shared import FriendlyParser, apply_config
from kavier.sdk.cluster import schedule
from kavier.sdk.cluster.facade import ClusterSimResult
from kavier.sdk.cluster.vocab import Oversized, PlacementStrategy, Policy

_EXAMPLE_CMD = "kavier cluster --jobs jobs.csv --policy consolidated-fcfs --num-nodes 4 --node-gpus 8"

_PER_JOB_FIELDS = (
    "job_id",
    "vc",
    "gpus",
    "submit_s",
    "start_s",
    "end_s",
    "wait_s",
    "wait_behind_jobs_s",
    "wait_gpus_s",
    "fairshare_delay_s",
    "fairshare_behind_s",
    "fairshare_head_s",
    "runtime_s",
    "turnaround_s",
    "energy_kwh",
    "node:gpus",
    "placement",
    "dependencies",
    "priority",
    "queue_len",
    "queue_gpus",
    "queue_gpu_growth_rate",
    "queue_gputime",
    "queue_gputime_growth_rate",
    "queue_len_growth_rate",
    "gpu_deficit",
    "gpu_fit_ratio",
    "gpu_fit_ratio_spread",
    "drop_reason",
)

_PER_NODE_FIELDS = (
    "node_id",
    "gpus",
    "jobs_hosted",
    "busy_gpu_s",
    "utilization",
    "peak_gpus_used",
    "idle_s",
    "energy_kwh",
)


def parse_node_capacities(spec: str) -> dict[int, int]:
    """Parse ``"2x321,8x231"`` (``<gpus-per-node>x<node-count>``, comma-separated) into ``{2: 321, 8: 231}``."""
    out: dict[int, int] = {}
    for part in spec.split(","):
        gpus_s, sep, count_s = part.strip().lower().partition("x")
        if not sep or not gpus_s.strip().isdigit() or not count_s.strip().isdigit():
            raise ValueError(f"invalid --node-capacities entry {part.strip()!r}; expected <gpus>x<count>, e.g. 8x231")
        gpus, count = int(gpus_s), int(count_s)
        if gpus < 1 or count < 1:
            raise ValueError(f"invalid --node-capacities entry {part.strip()!r}: gpus and count must be >= 1")
        if gpus in out:
            raise ValueError(f"--node-capacities lists {gpus}-GPU nodes more than once")
        out[gpus] = count
    return out


def add_cluster_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Add the ``kavier cluster`` flags to ``parser``."""
    parser.add_argument(
        "--jobs",
        required=True,
        help="Jobs CSV: submit_s,gpus,duration_s[,nodes,power_w_per_gpu,job_id]; gpus is the job's total "
        "GPU count, split evenly over nodes",
    )
    parser.add_argument(
        "--policy",
        choices=[p.value for p in Policy],
        default=Policy.CONSOLIDATED_FCFS,
        help="Scheduling policy: distributed-fcfs/distributed-backfill tight-pack (ignore the nodes "
        "column); the consolidated-* variants honour per-job nodes (gang placement) "
        "(default: consolidated-fcfs)",
    )
    parser.add_argument("--num-nodes", type=int, default=None, help="Number of nodes in the datacenter")
    parser.add_argument("--node-gpus", type=int, default=None, help="GPUs per node")
    parser.add_argument(
        "--node-capacities",
        default=None,
        help="Heterogeneous cluster as <gpus>x<count>[,...], e.g. 2x321,8x231 (552 nodes, 2490 GPUs). "
        "Replaces --num-nodes/--node-gpus, requires a consolidated-* policy, and requires every job to "
        "give 'nodes' in the jobs CSV (gpus / nodes GPUs per node)",
    )
    parser.add_argument(
        "--oversized",
        choices=[o.value for o in Oversized],
        default=Oversized.CAP,
        help="How to handle a job requesting more GPUs than the cluster: clamp it (cap), skip it "
        "(drop), or reject with an error before simulation starts (strict) (default: cap)",
    )
    parser.add_argument(
        "--placement",
        choices=[s.value for s in PlacementStrategy],
        default=PlacementStrategy.PACK,
        help="Node-selection strategy for consolidated-* policies: pack fills the least-free node "
        "first (bin-packing, default); spread prefers the most-free node, mirroring the Kubernetes "
        "LeastAllocated scorer to distribute jobs evenly across nodes (default: pack)",
    )
    parser.add_argument(
        "--watts-per-gpu", type=float, default=None, help="Fallback per-GPU power (W) for the energy estimate"
    )
    parser.add_argument(
        "--enable-priorities",
        action="store_true",
        default=False,
        help="Enable priority-based scheduling (backfill policies only). Requires a 'priority' column in "
        "the jobs CSV. Higher numeric values are scheduled first; ties are broken by submit_s (FIFO).",
    )
    parser.add_argument(
        "--queue-growth-window-m",
        type=float,
        default=3600.0,
        help="Look-back window X (seconds) for the queue-growth measurement (queue_gpu_growth_rate): GPUs "
        "submitted minus GPUs started over the last X seconds (default: 3600)",
    )
    parser.add_argument("--out", default=None, help="Optional path to write the per-job schedule CSV")
    parser.add_argument("--out-nodes", default=None, help="Optional path to write the per-node CSV")
    parser.add_argument(
        "--plot",
        default=None,
        help="Optional path to render the cluster-timeline figure (.pdf/.png; needs the [plot] extra)",
    )
    parser.add_argument(
        "--vc-quotas",
        default=None,
        help="Optional path to a VC quotas CSV (columns: vc, quota_gpus). When provided, each VC's "
        "in-flight GPU count is capped to its quota; jobs that would exceed the cap are held until "
        "enough VC GPUs free up. Jobs with no matching VC entry are uncapped.",
    )
    parser.add_argument(
        "--vc-queues",
        action="store_true",
        default=False,
        help="Give each VC its own queue (own order, own head of queue, per-VC queue metrics) instead of "
        "one global queue. Requires --vc-quotas. The VC queues share the cluster's GPUs.",
    )
    parser.add_argument("--config", default=None, help="Optional YAML config supplying flag defaults")
    return parser


def _load_jobs(path: Path) -> list[dict[str, Any]]:
    """Parse the jobs CSV into canonical job dicts for :func:`kavier.sdk.cluster.schedule`."""
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames or []
        missing = {"submit_s", "gpus", "duration_s"} - set(fieldnames)
        if missing:
            raise ValueError(f"jobs CSV missing required column(s): {', '.join(sorted(missing))}")
        metadata_cols = [f for f in fieldnames if f.startswith("metadata.")]
        jobs: list[dict[str, Any]] = []
        for row in reader:
            job: dict[str, Any] = {
                "submit_s": float(row["submit_s"]),
                "gpus": int(row["gpus"]),
                "duration_s": float(row["duration_s"]),
            }
            if row.get("nodes"):
                job["nodes"] = int(row["nodes"])
            if row.get("power_w_per_gpu"):
                job["power_w_per_gpu"] = float(row["power_w_per_gpu"])
            if row.get("job_id"):
                job["job_id"] = row["job_id"]
            if row.get("dependencies"):
                job["dependencies"] = row["dependencies"]
            if row.get("priority") not in (None, ""):
                job["priority"] = int(row["priority"])
            if row.get("vc") not in (None, ""):  # optional per-job VC label, matched against --vc-quotas
                job["vc"] = row["vc"]
            if metadata_cols:
                job["metadata"] = {col: row[col] for col in metadata_cols}
            jobs.append(job)
    return jobs


def _load_vc_quotas(path: Path) -> dict[str, int]:
    """Load a VC quotas CSV (columns: ``vc``, ``quota_gpus``) into ``{vc: gpus}``."""
    quotas: dict[str, int] = {}
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames or []
        # fail fast with a clear message (main() turns ValueError into a parser error)
        missing = {"vc", "quota_gpus"} - set(fieldnames)
        if missing:
            raise ValueError(f"VC quotas CSV missing required column(s): {', '.join(sorted(missing))}")
        for row in reader:
            vc = row["vc"].strip()
            quota = float(row["quota_gpus"])  # parse via float so "8.0" is accepted, then truncate to int
            if vc:  # skip rows with a blank VC name
                quotas[vc] = int(quota)
    return quotas


def _summary(result: ClusterSimResult) -> dict[str, Any]:
    """Per-cluster summary for stdout (JSON-serialisable)."""
    cluster = result.cluster
    return {
        "policy": result.policy,
        "n_jobs": cluster.n_jobs,
        "capacity_gpus": cluster.capacity_gpus,
        "makespan_s": cluster.makespan_s,
        "makespan_h": cluster.makespan_h,
        "utilization": cluster.utilization,
        "avg_wait_s": cluster.avg_wait_s,
        "avg_run_s": cluster.avg_run_s,
        "avg_turnaround_s": cluster.avg_turnaround_s,
        "goodput_jobs_per_s": cluster.goodput_jobs_per_s,
        "total_energy_kwh": cluster.total_energy_kwh,
        "peak_gpus": cluster.peak_gpus,
        "peak_queue": cluster.peak_queue,
        "dropped": result.dropped,
        "drop_reasons": {str(job_id): reason for job_id, reason in result.drop_reasons.items()},
    }


def _format_nodes(nodes: tuple[tuple[int, int], ...]) -> str:
    """Render a node assignment as ``"0:8;1:2"`` (node_id:gpus, semicolon-separated)."""
    return ";".join(f"{node_id}:{gpus}" for node_id, gpus in nodes)


def _describe_nodes(nodes: tuple[tuple[int, int], ...]) -> str:
    """Human-readable placement, e.g. ``"8 GPUs on node 1 + 1 GPU on node 2"``."""
    return " + ".join(f"{gpus} GPU{'s' if gpus != 1 else ''} on node {node_id}" for node_id, gpus in nodes)


_COMPUTED_JOB_FIELDS = ("node:gpus", "placement", "dependencies", "priority", "drop_reason")
_OPTIONAL_JOB_FIELDS = ("vc",)  # written only when the data has them (see ``_write_per_job``)


def _write_per_job(
    result: ClusterSimResult,
    path: Path,
    job_metadata: dict[Any, dict[str, str]],
    input_jobs: Sequence[dict[str, Any]] = (),
) -> None:
    # Collect the sorted union of all metadata column names so the header is stable.
    meta_cols: list[str] = sorted({col for meta in job_metadata.values() for col in meta})
    # The ``vc`` column is written only when some job carries a VC label (jobs CSV has a filled ``vc``).
    has_vc = any(job.vc for job in result.jobs) or any(spec.get("vc") for spec in input_jobs)
    per_job_fields = [f for f in _PER_JOB_FIELDS if has_vc or f not in _OPTIONAL_JOB_FIELDS]
    fieldnames = per_job_fields + meta_cols
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for job in result.jobs:
            row = {field: getattr(job, field) for field in per_job_fields if field not in _COMPUTED_JOB_FIELDS}
            row["node:gpus"] = _format_nodes(job.nodes)
            row["placement"] = _describe_nodes(job.nodes)
            row["dependencies"] = json.dumps(list(job.dependencies)) if job.dependencies else ""
            row["priority"] = job.priority
            row["drop_reason"] = ""  # scheduled jobs have no drop reason
            meta = job_metadata.get(job.job_id, {})
            for col in meta_cols:
                row[col] = meta.get(col, "")
            writer.writerow(row)
        # Dropped jobs never ran, so they are not in ``result.jobs``: add a row with only what is
        # known from the input (id, size, submit time) plus the reason; every other column stays blank.
        inputs = {job.get("job_id", index): job for index, job in enumerate(input_jobs)}
        for job_id in result.dropped:
            spec = inputs.get(job_id, {})
            row = {"job_id": job_id, "gpus": spec.get("gpus", ""), "submit_s": spec.get("submit_s", "")}
            if has_vc:
                row["vc"] = spec.get("vc", "")
            row["drop_reason"] = result.drop_reasons.get(job_id, "dropped")
            for col, value in job_metadata.get(job_id, {}).items():
                row[col] = value
            writer.writerow(row)


def _write_per_node(result: ClusterSimResult, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(_PER_NODE_FIELDS))
        writer.writeheader()
        for node in result.nodes:
            writer.writerow({field: getattr(node, field) for field in _PER_NODE_FIELDS})


def main(argv: Sequence[str] | None = None) -> None:
    """Run the cluster simulator over a jobs CSV and print the summary (JSON) to stdout."""
    parser = add_cluster_args(FriendlyParser(prog="kavier cluster", example=_EXAMPLE_CMD))
    apply_config(parser, argv)
    args = parser.parse_args(argv)

    jobs_path = Path(args.jobs).expanduser()
    if not jobs_path.exists():
        parser.error(f"jobs file not found: {jobs_path}")

    try:
        jobs = _load_jobs(jobs_path)
        job_metadata: dict[Any, dict[str, str]] = {
            job["job_id"]: job.pop("metadata")
            for job in jobs
            if "metadata" in job and "job_id" in job
        }
        node_capacities = parse_node_capacities(args.node_capacities) if args.node_capacities else None
        vc_quotas = _load_vc_quotas(Path(args.vc_quotas).expanduser()) if args.vc_quotas else None
        result = schedule(
            jobs,
            policy=args.policy,
            num_nodes=args.num_nodes,
            node_gpus=args.node_gpus,
            node_capacities=node_capacities,
            oversized=args.oversized,
            placement=args.placement,
            default_watts_per_gpu=args.watts_per_gpu,
            enable_priorities=args.enable_priorities,
            queue_growth_window_m=args.queue_growth_window_m,
            vc_quotas=vc_quotas,
            vc_queues=args.vc_queues,
        )
    except (ValueError, KeyError) as exc:
        parser.error(str(exc))

    print(json.dumps(_summary(result), indent=2))
    if args.out:
        out_path = Path(args.out).expanduser()
        _write_per_job(result, out_path, job_metadata, jobs)
        print(f"Per-job schedule → {out_path}", file=sys.stderr)
    if args.out_nodes:
        out_nodes_path = Path(args.out_nodes).expanduser()
        _write_per_node(result, out_nodes_path)
        print(f"Per-node schedule → {out_nodes_path}", file=sys.stderr)
    if args.plot:
        from kavier.sdk.cluster import plot_timeline

        plot_path = Path(args.plot).expanduser()
        plot_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            plot_timeline(result, str(plot_path))
        except ImportError as exc:
            parser.error(str(exc))
        print(f"Cluster timeline → {plot_path}", file=sys.stderr)


if __name__ == "__main__":
    main()
