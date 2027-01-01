"""``kavier cluster`` subcommand: simulate a fixed GPU cluster running jobs of known duration.

Reads a jobs CSV (``submit_s,gpus,duration_s[,nodes,power_w_per_gpu,job_id]``), runs the FIFO/backfill
cluster simulator, prints the per-cluster summary as JSON to stdout, and optionally writes the per-job
schedule to a CSV. All modelling lives in :mod:`kavier.sdk.cluster`; this module is CLI glue only.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shlex
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from admission_policies import (
    ACTION_ON,
    CEILING_SET_BY,
    DEFAULT_BASE_THRESHOLD_S,
    DEFAULT_CATEGORIES,
    DEFAULT_MAX_GROWTH_FACTOR,
    DEFAULT_MAX_SHRINK_FACTOR,
    DEFAULT_MIN_WAIT_SHARE,
    DEFAULT_PERCENTILE,
)
from kavier.cli._shared import FriendlyParser, apply_config
from kavier.sdk.cluster import schedule
from kavier.sdk.cluster.facade import ClusterSimResult
from kavier.sdk.cluster.vocab import Admission, Oversized, PlacementStrategy, Policy

_EXAMPLE_CMD = "kavier cluster --jobs jobs.csv --policy consolidated-fcfs --num-nodes 4 --node-gpus 8"

# Policies that resize jobs (not hold them): they report the recommender and write one resized-job details file
_RESIZING_ADMISSIONS = (
    Admission.JAIN_FAIR_THR_RESIZE,
    Admission.JAIN_FAIR_THR_RESIZE_COUNT_PENALTY,
    Admission.JAIN_FAIR_THR_RESIZE_COUNT_PENALTY_SQUARE,
    Admission.JAIN_FAIR_OOM_RESIZE,
    Admission.JAIN_FAIR_OOM_RESIZE_COUNT_PENALTY,
    Admission.ALPHA_FAIR_THR_RESIZE,
    Admission.MIN_GPUS,
    Admission.PREFER_8_GPUS,
)
# Alpha-fair policies, which get each size from the recommendation service
_ALPHA_ADMISSIONS = (Admission.ALPHA_FAIR_THR_RESIZE,)
# Policies that keep the minimum GPUs of each job they size, for the details file
_MIN_GPUS_ADMISSIONS = (
    Admission.JAIN_FAIR_OOM_RESIZE,
    Admission.JAIN_FAIR_OOM_RESIZE_COUNT_PENALTY,
    Admission.MIN_GPUS,
    Admission.PREFER_8_GPUS,
)

_PER_JOB_FIELDS = (
    "job_id",
    "vc",
    "gpus",
    "submit_s",
    "start_s",
    "end_s",
    "wait_s",
    "queue_time_s",
    "total_wait_s",
    "admission_time_s",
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
        "--admission-policy",
        choices=[a.value for a in Admission],
        default=Admission.NONE,
        help="Admission policy applied to every newly-submitted job: none leaves jobs as submitted; "
        "jain-fair-thr-resize re-sizes a job's GPU count to balance per-job queue fairness "
        "and throughput gain, weighting each category by its share of the queue time (so categories whose jobs "
        "waited longest are favored); jain-fair-hold (alias job-halt) sizes jobs like jain-fair-thr-resize "
        "but never resizes "
        "them: a job whose size would change (grow or shrink) is held back, with its original size, until the "
        "starvation ends (starvation = the queue time percentile (--admission-percentile) of a category passes "
        "--admission-base-threshold-s); jain-fair-thr-resize-count-penalty is jain-fair-thr-resize whose category "
        "weights also penalize categories with many pending jobs (divided by their share of the pending jobs); "
        "jain-fair-thr-resize-count-penalty-square divides by the squared share instead; jain-fair-oom-resize is "
        "jain-fair-thr-resize where the recommendation service ignores the throughputs and "
        "--admission-selection-rule: it picks the fairest size at or above the fewest GPUs the job "
        "needs to avoid OOM; jain-fair-oom-resize-count-penalty is the same "
        "with the weights of jain-fair-thr-resize-count-penalty; "
        "alpha-fair-thr-resize, with the same trigger, gives each "
        "arriving job the "
        "prediction-aware α-fair size of the recommendation service, set with --admission-recommender-flags such as "
        "--alpha-threshold; min-gpus gives each arriving job the fewest GPUs that avoid OOM; prefer-8-gpus gives it "
        "8 GPUs, or the closest size it can run with (see --admission-prefer-8-gpus-allow-shrink); these two always "
        "act on every arriving job. Every policy except none needs --admission-recommender-url. "
        "--admission-policy-action-on continuous skips the trigger (default: none)",
    )
    parser.add_argument(
        "--admission-categories",
        default=None,
        help="Path to a YAML mapping of job category -> min GPUs, in ascending order, the first one 1 "
        "(a category ends before the next one's min; the last is unbounded), e.g. {XS: 1, S: 3, L: 9}. "
        "In the --config YAML the same mapping can be given "
        "inline under the key admission_categories. Default: "
        + ", ".join(f"{name}: {low}" for name, low in DEFAULT_CATEGORIES.items()),
    )
    parser.add_argument(
        "--admission-recommender-url",
        default=None,
        help="Base URL of the recommendation service (e.g. http://127.0.0.1:8765). Every --admission-policy except "
        "none needs it",
    )
    parser.add_argument(
        "--admission-recommender-timeout-s",
        type=float,
        default=120.0,
        help="Timeout in seconds for one recommendation request to the service (default: 120)",
    )
    parser.add_argument(
        "--admission-recommender-on-error",
        choices=["fail", "skip"],
        default="fail",
        help="Error handling mode for recoverable recommendation service errors: fail (default) or skip "
        "(the job keeps its size)",
    )
    parser.add_argument(
        "--admission-selection-rule",
        default=None,
        help="Selection rule the recommendation service applies (sent in POST /policies/jain-fair), e.g. "
        "pick_most_efficient_among_fairest; the service validates it. Only with --admission-recommender-url "
        "(default: the service's own rule)",
    )
    parser.add_argument(
        "--admission-min-efficiency-ratio",
        type=float,
        default=None,
        help="[0, 1] efficiency floor of the service's pick_most_efficient_among_fairest rule: a size above the job's "
        "original must keep at least this fraction of the original's throughput per GPU (0.5 = 4x the GPUs must run "
        "at least 2x faster, 0 = no floor); sent in POST /policies/jain-fair. Only with --admission-recommender-url "
        "(default: the service's own value)",
    )
    parser.add_argument(
        "--admission-recommender-flags",
        default=None,
        help="Extra flags for the recommendation service, e.g. '--max-shrink-slowdown 1.5'. Split like a shell command "
        "line and sent as-is, as a list of strings, with every size and duration request; kavier does not look at them, "
        "the service parses and validates them. Only with --admission-recommender-url (default: none)",
    )
    parser.add_argument(
        "--admission-default-gpu-model",
        default=None,
        help="GPU model the recommendation service sizes every job for, e.g. NVIDIA-A100-80GB-PCIe, even when the "
        "trace gives another one (resources.gpu_model); the service validates it. Only with "
        "--admission-recommender-url (default: the model of each job, or the service's own default for a job without "
        "one)",
    )
    parser.add_argument(
        "--admission-base-threshold-s",
        type=float,
        default=DEFAULT_BASE_THRESHOLD_S,
        help="base threshold (seconds) for the percentile (--admission-percentile) pending queue time that switches "
        "the admission policy on; a category's threshold is this times its upper GPU bound, so it grows with the job "
        "size "
        f"(default: {DEFAULT_BASE_THRESHOLD_S:g})",
    )
    parser.add_argument(
        "--admission-percentile",
        type=float,
        default=None,
        help="percentile (0-100] of the pending queue time per category used by the admission policy "
        f"(default: {DEFAULT_PERCENTILE:g})",
    )
    parser.add_argument(
        "--admission-min-wait-share",
        type=float,
        default=None,
        help="share (0-1] of the summed percentile queue time a category must hold to count as the dominant starved "
        f"one (default: {DEFAULT_MIN_WAIT_SHARE:g})",
    )
    parser.add_argument(
        "--admission-max-growth-factor",
        type=int,
        default=None,
        help="fair-gpu: a job may grow to at most this multiple of its GPUs; -1 = no limit, bounded only by "
        f"the cluster (default: {DEFAULT_MAX_GROWTH_FACTOR})",
    )
    parser.add_argument(
        "--admission-allow-shrink",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="fair-gpu: a job may be given fewer GPUs than it asked for; --no-admission-allow-shrink only keeps "
        "or grows jobs (default: allowed)",
    )
    parser.add_argument(
        "--admission-max-shrink-factor",
        type=int,
        default=None,
        help="fair-gpu: a job may shrink to at most 1/this of its GPUs, rounded up (4: a 32-GPU job keeps at least 8); "
        f"-1 = down to 1 GPU. Only with --admission-allow-shrink (default: {DEFAULT_MAX_SHRINK_FACTOR})",
    )
    parser.add_argument(
        "--admission-compute-weights-for-original-sizes",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="fair-gpu: score every candidate size of a job with the weight of its requested size's category, so the "
        "weight does not jump at category borders; without it each candidate uses the weight of its own category "
        "(default: off)",
    )
    parser.add_argument(
        "--admission-trigger-overtaken",
        type=int,
        default=0,
        help="fair-gpu: starvation threshold for number of newer jobs started ahead (backfill only) (default: 0)",
    )
    parser.add_argument(
        "--admission-trigger-hol-blocked-jobs",
        type=int,
        default=None,
        help="fair-gpu: starvation threshold for number of jobs queued behind head of line (FCFS only) (default: None)",
    )
    parser.add_argument(
        "--admission-policy-action-on",
        choices=ACTION_ON,
        default="trigger",
        help="when the policy acts. trigger: once a category is starved (the queue contention trigger). continuous: on "
        "every arriving job; not with the jain-fair-hold policy, whose held jobs would never be released. min-gpus and "
        "prefer-8-gpus are always continuous (default: %(default)s)",
    )
    parser.add_argument(
        "--admission-alpha-ceiling-set-by",
        choices=CEILING_SET_BY,
        default="pending_and_running_jobs_all",
        help="alpha-fair: the jobs whose largest gain a new job must exceed to grow. pending_jobs_all: every queued "
        "job with a known gain (the service is asked once for each job the policy did not size). pending_jobs_resized: "
        "the queued jobs the policy sized. pending_and_running_jobs_all: every queued and running job with a known "
        "gain. pending_and_running_jobs_resized: the queued and running jobs the policy sized (default: %(default)s)",
    )
    parser.add_argument(
        "--admission-prefer-8-gpus-allow-shrink",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="prefer-8-gpus: a job that asks for more than 8 GPUs may get fewer; "
        "--no-admission-prefer-8-gpus-allow-shrink keeps its request (default: allowed)",
    )
    parser.add_argument(
        "--enable-priorities",
        action="store_true",
        default=False,
        help="Enable priority-based scheduling (backfill policies only). Requires a 'priority' column in "
        "the jobs CSV. Higher numeric values are scheduled first; ties are broken by submit_s (FIFO).",
    )
    parser.add_argument(
        "--enable-queue-snapshots",
        action="store_true",
        default=False,
        help="Snapshot the queue at every job submission and write them to <out>-summary-queue-snapshots.csv, "
        "and add each resized job's queue state (queue_state_before_admission) to the details JSON (needs --out). "
        "Off by default since both grow with the queue length",
    )
    parser.add_argument(
        "--write-admission-details",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Write the admission policy details JSON (<out>-summary-<policy>-details.json for the resizing policies, "
        "<out>-summary-jain-fair-hold-details.json or <out>-summary-job-halt-details.json for the others; "
        "needs --out). "
        "--no-write-admission-details skips it, and the per-job data only it reads is not recorded, to save "
        "disk space and memory (default: on)",
    )
    parser.add_argument(
        "--write-jain-index",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Write the Jain index at every job admission to <out>-summary-jain-index.json (needs --out). "
        "--no-write-jain-index skips it and keeps no per-job trace, to save disk space and memory; the summary "
        "keeps avg_jain_index (default: on)",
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
        "enough VC GPUs free up. A warning is emitted for VCs with GPU jobs but no matching entry "
        "(their jobs are uncapped). With a start_s column the quotas change during the run. Each row is the quota "
        "of a VC from start_s on, in the time of submit_s. The first row of a VC also covers the time before it. "
        "Changing quotas need --vc-queues, a consolidated policy and --oversized cap.",
    )
    parser.add_argument(
        "--cluster-size",
        default=None,
        help="Optional path to a CSV with the GPUs of the cluster over time (columns: start_s, gpus), for a cluster "
        "that grows and shrinks. Each row is the size from start_s on, in the time of submit_s. The first row also "
        "covers the time before it, and must be --num-nodes x --node-gpus. Running jobs always finish. A removed node "
        "takes no new jobs and leaves when its last job ends. Needs --vc-queues and a consolidated policy.",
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
        metadata_cols = [f for f in fieldnames if f.startswith(("metadata.", "resources."))]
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


def _load_admission_categories(value: Any) -> dict[str, int] | None:
    """Resolve ``--admission-categories``: ``None``, an inline mapping (from ``--config``) or a YAML file path."""
    if value is None or isinstance(value, dict):
        return value
    from kavier.sdk.io.config import load_config  # yaml is only needed here

    path = Path(str(value)).expanduser()
    if not path.exists():
        raise ValueError(f"admission categories file not found: {path}")
    return load_config(str(path))


def _optional_int(value: str | None) -> int | None:
    """``int(float(value))``, or ``None`` for a missing/blank cell."""
    return None if value is None or value == "" else int(float(value))


def _load_vc_quotas(path: Path) -> tuple[dict[str, int], list[tuple[float, str, int]]]:
    """Load a VC quotas CSV (columns: ``vc``, ``quota_gpus`` and optionally ``start_s``).

    Returns the quotas at the start, ``{vc: gpus}``, and their changes, ``[(start_s, vc, gpus)]`` in time order. Without
    ``start_s`` the quotas never change. With it, the first row of a VC also covers the time before it.
    """
    quotas: dict[str, int] = {}
    rows: dict[tuple[float, str], int] = {}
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
            if not vc:  # skip rows with a blank VC name
                continue
            if "start_s" not in fieldnames:
                quotas[vc] = int(quota)
                continue
            start_s = float(row["start_s"])
            if (start_s, vc) in rows:
                raise ValueError(f"VC quotas CSV has two rows for VC {vc!r} at start_s {start_s:g}")
            rows[start_s, vc] = int(quota)
    changes: list[tuple[float, str, int]] = []
    for start_s, vc in sorted(rows):
        gpus = rows[start_s, vc]
        if vc in quotas:
            changes.append((start_s, vc, gpus))
        else:
            quotas[vc] = gpus
    return quotas, changes


def _load_cluster_size(path: Path, num_nodes: int | None, node_gpus: int | None) -> list[tuple[float, int]]:
    """Load a cluster size CSV (columns: ``start_s``, ``gpus``) into its changes, ``[(start_s, nodes)]``.

    The first row is not a change. It is the size at the start, which ``num_nodes`` must match.
    """
    if num_nodes is None or not node_gpus:
        raise ValueError("--cluster-size needs --num-nodes and --node-gpus")
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        missing = {"start_s", "gpus"} - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"cluster size CSV missing required column(s): {', '.join(sorted(missing))}")
        sizes = sorted((float(row["start_s"]), int(float(row["gpus"]))) for row in reader)
    if not sizes:
        raise ValueError("cluster size CSV has no rows")
    for (start_s, gpus), (next_start_s, _) in zip(sizes, [*sizes[1:], (math.inf, 0)]):
        if start_s == next_start_s:
            raise ValueError(f"cluster size CSV has two rows at start_s {start_s:g}")
        if gpus % node_gpus:
            raise ValueError(f"cluster size CSV has {gpus} GPUs, which is not a whole number of {node_gpus}-GPU nodes")
    if sizes[0][1] != num_nodes * node_gpus:
        raise ValueError(
            f"cluster size CSV starts with {sizes[0][1]} GPUs, but --num-nodes x --node-gpus is {num_nodes * node_gpus}"
        )
    return [(start_s, gpus // node_gpus) for start_s, gpus in sizes[1:]]


def _summary(
    result: ClusterSimResult,
    recommender_kind: str = "none",
    client: Any | None = None,
) -> dict[str, Any]:
    """Per-cluster summary for stdout (JSON-serialisable)."""
    cluster = result.cluster
    # Jobs that ask for 0 GPUs (CPU only). Count the GPUs before admission so every policy gives the same count.
    cpu_only_jobs = sum(1 for job in result.jobs if job.orig_gpus == 0)
    summary_dict: dict[str, Any] = {
        "policy": result.policy,
        "n_jobs": cluster.n_jobs,
        "cpu_only_jobs_count": cpu_only_jobs,
        "cpu_only_jobs_pct": round(100 * cpu_only_jobs / cluster.n_jobs, 2) if cluster.n_jobs else 0.0,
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
    if result.admission != Admission.NONE:
        summary_dict["admission"] = result.admission
        summary_dict["n_resized"] = cluster.n_resized
        summary_dict["n_resized_up"] = cluster.n_resized_up
        summary_dict["n_resized_down"] = cluster.n_resized_down
        summary_dict["n_halted"] = cluster.n_halted
        if result.admission in _RESIZING_ADMISSIONS:
            summary_dict["recommender"] = recommender_kind
            if recommender_kind == "service" and client is not None:
                summary_dict["recommender_url"] = client.url
                summary_dict["recommender_requests"] = client.requests_count
                summary_dict["recommender_answered"] = client.answered_count
                summary_dict["recommender_no_recommendation"] = client.no_recommendation_count
                summary_dict["recommender_skips"] = dict(client.skips)
                # Jobs, not requests, because the service can be asked about the same job more than once
                summary_dict["recommender_asked_jobs"] = cluster.n_recommender_asked
                summary_dict["recommender_failed_jobs"] = cluster.n_resize_skipped
                summary_dict["recommender_unknown_min_gpus_jobs"] = cluster.n_unknown_min_gpus
    summary_dict["avg_jain_index"] = cluster.avg_jain_index  # also without an admission policy (recorded passively)
    return summary_dict


def _round_floats(value: Any, ndigits: int = 2) -> Any:
    """``value`` with every float (also inside dicts, lists and tuples) rounded to ``ndigits`` decimals.

    Other types are unchanged.
    """
    if isinstance(value, float):
        return round(value, ndigits)
    if isinstance(value, dict):
        return {key: _round_floats(item, ndigits) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_round_floats(item, ndigits) for item in value]
    return value


_INLINE_DICT_KEYS = ("jain_weights",)  # dicts under these keys are written on one line
_INLINE_ITEM_KEYS = ("candidates",)  # lists under these keys are written one item per line


def _dumps_compact(value: Any, indent: int = 2, level: int = 0) -> str:
    """``json.dumps(value, indent=indent)``, but a list of scalars (e.g. a ``[gpus, wait]`` pair) and the
    dicts under :data:`_INLINE_DICT_KEYS` stay on one line, and the lists under :data:`_INLINE_ITEM_KEYS` get one
    line per item."""
    pad, inner = " " * (indent * level), " " * (indent * (level + 1))
    if isinstance(value, dict) and value:

        def dump(key: str, item: Any) -> str:
            if key in _INLINE_DICT_KEYS:
                return json.dumps(item)
            if key in _INLINE_ITEM_KEYS and isinstance(item, list) and item:
                item_pad = " " * (indent * (level + 2))
                return "[\n" + ",\n".join(f"{item_pad}{json.dumps(x)}" for x in item) + "\n" + inner + "]"
            return _dumps_compact(item, indent, level + 1)

        items = [f"{inner}{json.dumps(key)}: {dump(key, item)}" for key, item in value.items()]
        return "{\n" + ",\n".join(items) + "\n" + pad + "}"
    if isinstance(value, list) and any(isinstance(item, (dict, list)) for item in value):
        items = [f"{inner}{_dumps_compact(item, indent, level + 1)}" for item in value]
        return "[\n" + ",\n".join(items) + "\n" + pad + "]"
    return json.dumps(value)


def _meta(meta: dict[str, str], column: str, cast: Any = str) -> Any:
    """Optional CSV column of a job (e.g. ``metadata.method``) converted with ``cast``; ``None`` if absent/blank."""
    value = meta.get(column)
    return None if value in (None, "") else cast(value)


def _to_finite_float(value: str) -> float | None:
    """``value`` as a float, or ``None`` if it is NaN or infinite."""
    parsed = float(value)
    return parsed if math.isfinite(parsed) else None


def _to_int(value: str) -> int:
    return int(float(value))


def _training_params(meta: dict[str, str]) -> dict[str, int | None]:
    """Optional ``metadata.batch_size`` / ``metadata.tokens_per_sample`` of a job, as ints (``None`` if blank)."""
    return {
        key: _meta(meta, f"metadata.{key}", _to_int)
        for key in ("batch_size", "tokens_per_sample", "per_device_batch_size")
    }


def _selection_details(best: Any) -> dict[str, Any]:
    """The service's selection of a job (a ``BestCandidate``): its rule and the candidates left after each filter."""
    return {
        "rule": best.selection_rule,
        "steps": [{"step": step.step, "candidates": [dict(c) for c in step.candidates]} for step in best.steps],
    }


def _resized_details(
    result: ClusterSimResult,
    job_metadata: dict[Any, dict[str, str]] | None = None,
    selections: dict[str, Any] | None = None,
    queue_state: bool = False,
) -> list[dict[str, Any]]:
    """One entry per job the admission policy resized or skipped: the change (or skip reason), and how long it waited.

    Floats (durations, waits, Jain indexes and weights) are rounded to 2 decimals for display.
    Skipped jobs (``resize_skipped=True``) have ``admission_policy.skipped=True`` and no ``new_*`` fields.
    ``selections`` (job_id -> ``BestCandidate``, see ``RecommendationClient.selections``) adds
    ``admission_policy.selection`` to the jobs the recommendation service chose a size for.
    ``queue_state`` adds ``queue_state_before_admission`` (recorded only with ``--enable-queue-snapshots``).
    """
    job_metadata = job_metadata or {}
    selections = selections or {}
    is_backfill = str(result.policy).endswith("backfill")
    queue_key = "job_gpus_wait_overtaken_by" if is_backfill else "job_gpus_wait_hol_blocked"
    out: list[dict[str, Any]] = []
    for job in result.jobs:
        if not job.resized and not job.resize_skipped:
            continue
        train_runtime = _meta(job_metadata.get(job.job_id, {}), "metadata.train_runtime", float)
        training_time = _meta(job_metadata.get(job.job_id, {}), "metadata.training_time_seconds", _to_finite_float)

        admission_policy_dict: dict[str, Any] = {}
        admission_policy_dict["recommendation_source"] = job.recommendation_source
        if job.recommendation_skip_reason:
            admission_policy_dict["recommendation_skip_reason"] = job.recommendation_skip_reason

        if result.admission in _MIN_GPUS_ADMISSIONS:
            admission_policy_dict["min_gpus"] = job.min_gpus  # fewest GPUs to avoid OOM (null: no answer)
        if job.alpha:
            # the /policies/alpha-fair answer: free GPUs, largest gain, fair size, prediction
            admission_policy_dict["alpha"] = job.alpha
        if job.resize_skipped:
            admission_policy_dict["skipped"] = True
        else:
            # Both scale like the duration: orig value * new_duration_s / orig_duration_s.
            new_train_runtime = (
                train_runtime * job.runtime_s / job.orig_duration_s
                if train_runtime is not None and job.orig_duration_s > 0
                else None
            )
            new_training_time = (
                training_time * job.runtime_s / job.orig_duration_s
                if training_time is not None and job.orig_duration_s > 0
                else None
            )
            new_resources: dict[str, Any] = {
                "new_category": job.category,
                "new_gpus": job.gpus,
                "new_nodes": len(job.nodes),
            }
            if job.new_throughput is not None:
                new_resources["new_throughput"] = job.new_throughput
            if job.recommendation_used:
                admission_policy_dict["recommendation_used"] = True
            admission_policy_dict.update(
                {
                    "resize": "up" if job.gpus > job.orig_gpus else "down",  # up: more GPUs, down: fewer
                    "resources": new_resources,
                    "duration": {
                        "new_train_runtime": new_train_runtime,
                        "new_training_time_seconds": new_training_time,
                        "new_duration_s": job.runtime_s,
                    },
                }
            )

        entry: dict[str, Any] = {
            "job_id": job.job_id,
            "training": {
                **_training_params(job_metadata.get(job.job_id, {})),
                "model_name": _meta(job_metadata.get(job.job_id, {}), "metadata.model_name"),
                "method": _meta(job_metadata.get(job.job_id, {}), "metadata.method"),
            },
            "resources": {  # as submitted (before the policy)
                "gpu_model": _meta(job_metadata.get(job.job_id, {}), "resources.gpu_model"),
                "gpus": job.orig_gpus,
                "nodes": job.orig_nodes,
                "category": job.orig_category,
            },
            "duration": {
                "train_runtime": train_runtime,
                "duration_s": job.orig_duration_s,
                "training_time_seconds": training_time,
            },
        }
        if queue_state:
            queue: list[tuple[str, int, float, int]] = job.queue_job_gpus
            if not is_backfill:  # FCFS never overtakes: count the jobs blocked behind each queued job instead
                queue = [(*queued[:3], len(queue) - 1 - pos) for pos, queued in enumerate(queue)]
            entry["queue_state_before_admission"] = {
                "length": len(queue),
                # (job_id, GPUs, seconds waited until this job's admission, jobs overtaken | jobs HOL-blocked behind it
                # under FCFS) of the queued jobs, in queue order, without this job
                queue_key: queue,
            }
        entry["admission_policy"] = admission_policy_dict
        if not job.resize_skipped and job.recommendation_linear_estimate is not None:
            entry["estimations_linear"] = {
                "est_duration_linear_s": job.recommendation_linear_estimate,
            }
        admission_policy_dict["jain"] = {
            "jain_index_before": job.jain_index_before,  # weighted Jain index with the original GPU count
            "jain_index": job.jain_index,  # weighted Jain index with the new GPU count
            "jain_weights": job.jain_weights,  # category -> weight at that moment
        }
        best = selections.get(str(job.job_id))
        if best is not None and best.steps:
            admission_policy_dict["selection"] = _selection_details(best)
        entry.update(
            {
                "job_performance": {
                    "wait_s": job.wait_s,
                    "queue_time_s": job.queue_time_s,
                    "total_wait_s": job.total_wait_s,
                    "queue_wait_behind_jobs_s": job.wait_behind_jobs_s,
                    "queue_wait_gpus_s": job.wait_gpus_s,
                },
            }
        )
        out.append(_round_floats(entry))
    return out


def _halted_details(
    result: ClusterSimResult, job_metadata: dict[Any, dict[str, str]] | None = None
) -> list[dict[str, Any]]:
    """One entry per job the admission policy halted: when it was held back and released, and how long it waited.

    Floats (times, waits) are rounded to 2 decimals for display.
    """
    job_metadata = job_metadata or {}
    return [
        _round_floats(
            {
                "job_id": job.job_id,
                "training": {
                    **_training_params(job_metadata.get(job.job_id, {})),
                    "model_name": _meta(job_metadata.get(job.job_id, {}), "metadata.model_name"),
                    "method": _meta(job_metadata.get(job.job_id, {}), "metadata.method"),
                },
                "resources": {  # a halted job keeps its size
                    "gpu_model": _meta(job_metadata.get(job.job_id, {}), "resources.gpu_model"),
                    "gpus": job.gpus,
                    "nodes": len(job.nodes),
                    "category": job.category,
                },
                "output": {
                    "train_runtime": _meta(job_metadata.get(job.job_id, {}), "metadata.train_runtime", float),
                    "duration_s": job.runtime_s,
                    "training_time_seconds": _meta(
                        job_metadata.get(job.job_id, {}), "metadata.training_time_seconds", _to_finite_float
                    ),
                },
                "admission_policy": {
                    "halted_by_category": job.halted_by,  # dominant starved category when the job was halted
                    "halted_at_s": job.halted_at_s,
                    "released_at_s": job.released_at_s,
                    "halted_duration_s": job.released_at_s - job.halted_at_s,
                    "admission_time_s": job.admission_time_s,
                },
                "submit_s": job.submit_s,
                "start_s": job.start_s,
                "wait_s": job.wait_s,
                "queue_time_s": job.queue_time_s,
                "total_wait_s": job.total_wait_s,
                "queue_wait_behind_jobs_s": job.wait_behind_jobs_s,
                "queue_wait_gpus_s": job.wait_gpus_s,
                "queue_len_at_submit": job.queue_len,
            }
        )
        for job in result.jobs
        if job.halted
    ]


def _format_nodes(nodes: tuple[tuple[int, int], ...]) -> str:
    """Render a node assignment as ``"0:8;1:2"`` (node_id:gpus, semicolon-separated)."""
    return ";".join(f"{node_id}:{gpus}" for node_id, gpus in nodes)


def _describe_nodes(nodes: tuple[tuple[int, int], ...]) -> str:
    """Human-readable placement, e.g. ``"8 GPUs on node 1 + 1 GPU on node 2"``."""
    return " + ".join(f"{gpus} GPU{'s' if gpus != 1 else ''} on node {node_id}" for node_id, gpus in nodes)


# Written only when an admission policy ran (``gpus`` / ``runtime_s`` hold the config actually run, i.e. the
# new one; these columns add the config before admission and a resized flag).
_ADMISSION_JOB_FIELDS = (
    "resized",
    "halted",
    "orig_category",
    "orig_gpus",
    "orig_duration_s",
    "new_category",
    "new_gpus",
    "new_duration_s",
)
_COMPUTED_JOB_FIELDS = ("node:gpus", "placement", "dependencies", "priority", "drop_reason", *_ADMISSION_JOB_FIELDS)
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
    if result.admission != Admission.NONE:
        per_job_fields += _ADMISSION_JOB_FIELDS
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
            if result.admission != Admission.NONE:
                row["resized"] = job.resized
                row["halted"] = job.halted
                row["orig_category"] = job.orig_category
                row["orig_gpus"] = job.orig_gpus
                row["orig_duration_s"] = job.orig_duration_s
                row["new_category"] = job.category
                row["new_gpus"] = job.gpus
                row["new_duration_s"] = job.runtime_s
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


def _write_queue_snapshots(result: ClusterSimResult, path: Path) -> None:
    """One row per job submission: the queue and the job before/after admission.

    The queue is newest first, ``category:gpus`` joined by ``|``.
    """
    fields = (
        "time_s",
        "job_idx",
        "queue",
        "orig_category",
        "orig_gpus",
        "orig_jain",
        "new_category",
        "new_gpus",
        "new_jain",
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for snap in result.queue_snapshots:
            writer.writerow({**snap, "queue": "|".join(f"{cat}:{gpus}" for cat, gpus in snap["queue"])})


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
            job["job_id"]: job.get("metadata", {}) for job in jobs if "metadata" in job and "job_id" in job
        }
        node_capacities = parse_node_capacities(args.node_capacities) if args.node_capacities else None
        vc_quotas, vc_quota_changes = (
            _load_vc_quotas(Path(args.vc_quotas).expanduser()) if args.vc_quotas else (None, None)
        )
        cluster_size_changes = (
            _load_cluster_size(Path(args.cluster_size).expanduser(), args.num_nodes, args.node_gpus)
            if args.cluster_size
            else None
        )
        admission_categories = _load_admission_categories(args.admission_categories)
        _fair_gpu_policies = (
            Admission.JAIN_FAIR_THR_RESIZE,
            Admission.JAIN_FAIR_THR_RESIZE_COUNT_PENALTY,
            Admission.JAIN_FAIR_THR_RESIZE_COUNT_PENALTY_SQUARE,
            Admission.JAIN_FAIR_OOM_RESIZE,
            Admission.JAIN_FAIR_OOM_RESIZE_COUNT_PENALTY,
            *_ALPHA_ADMISSIONS,
            Admission.MIN_GPUS,
            Admission.PREFER_8_GPUS,
            Admission.JAIN_FAIR_HOLD,
            Admission.POLICY_JOB_HALT,
            Admission.POLICY_HALT,
            "jain-fair-hold",
            "job-halt",
            "halt",
        )
        if args.admission_recommender_url and args.admission_policy not in _fair_gpu_policies:
            parser.error(
                "--admission-recommender-url needs --admission-policy jain-fair-thr-resize (or "
                "jain-fair-thr-resize-count-penalty, "
                "jain-fair-thr-resize-count-penalty-square, jain-fair-oom-resize, jain-fair-oom-resize-count-penalty, "
                "alpha-fair-thr-resize, min-gpus, prefer-8-gpus, jain-fair-hold)"
            )
        if args.admission_policy in _fair_gpu_policies and not args.admission_recommender_url:
            # without the service the policy cannot check OOM, so it would size jobs by fairness alone
            parser.error(f"--admission-policy {args.admission_policy} needs --admission-recommender-url")
        if not args.admission_recommender_url and (
            args.admission_selection_rule is not None
            or args.admission_min_efficiency_ratio is not None
            or args.admission_recommender_flags is not None
            or args.admission_default_gpu_model is not None
        ):
            parser.error(
                "--admission-selection-rule / --admission-min-efficiency-ratio / --admission-recommender-flags / "
                "--admission-default-gpu-model need --admission-recommender-url"
            )

        recommender_client = None
        recommender_kind = "none"
        if args.admission_recommender_url:
            from admission_policies.recommender import RecommendationClient

            required_meta = {
                "metadata.model_name",
                "metadata.method",
                "metadata.tokens_per_sample",
                "metadata.batch_size",
            }
            has_any_required_meta = any(any(col in meta for col in required_meta) for meta in job_metadata.values())
            if not has_any_required_meta and jobs:
                raise ValueError(
                    "admission recommender enabled but trace has no required metadata columns "
                    "(metadata.model_name, metadata.method, metadata.tokens_per_sample, metadata.batch_size)"
                )

            recommender_client = RecommendationClient(
                url=args.admission_recommender_url,
                timeout_s=args.admission_recommender_timeout_s,
                on_error=args.admission_recommender_on_error,
                selection_rule=args.admission_selection_rule,
                min_efficiency_ratio=args.admission_min_efficiency_ratio,
                flags=shlex.split(args.admission_recommender_flags) if args.admission_recommender_flags else None,
                scheduling_policy="backfill" if str(args.policy).endswith("backfill") else "fcfs",
                record_selections=args.write_admission_details,
            )
            recommender_client.check_recommender()
            recommender_kind = "service"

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
            vc_quota_changes=vc_quota_changes,
            cluster_size_changes=cluster_size_changes,
            vc_queues=args.vc_queues,
            admission=args.admission_policy,
            admission_base_threshold_s=args.admission_base_threshold_s,
            admission_categories=admission_categories,
            admission_recommender_client=recommender_client,
            admission_min_wait_share=args.admission_min_wait_share,
            admission_percentile=args.admission_percentile,
            admission_max_growth_factor=args.admission_max_growth_factor,
            admission_allow_shrink=args.admission_allow_shrink,
            admission_max_shrink_factor=args.admission_max_shrink_factor,
            admission_compute_weights_for_original_sizes=args.admission_compute_weights_for_original_sizes,
            admission_trigger_overtaken=args.admission_trigger_overtaken,
            admission_trigger_hol_blocked_jobs=args.admission_trigger_hol_blocked_jobs,
            admission_policy_action_on=args.admission_policy_action_on,
            admission_alpha_ceiling_set_by=args.admission_alpha_ceiling_set_by,
            admission_prefer_8_gpus_allow_shrink=args.admission_prefer_8_gpus_allow_shrink,
            admission_default_gpu_model=args.admission_default_gpu_model,
            enable_queue_snapshots=args.enable_queue_snapshots,
            record_jain_trace=args.write_jain_index,
            record_admission_details=args.write_admission_details,
        )
    except (ValueError, KeyError, RuntimeError) as exc:
        parser.error(str(exc))

    print(json.dumps(_summary(result, recommender_kind=recommender_kind, client=recommender_client), indent=2))
    selections = recommender_client.selections if recommender_client else None
    if args.out:
        out_path = Path(args.out).expanduser()
        _write_per_job(result, out_path, job_metadata, jobs)
        print(f"Per-job schedule → {out_path}", file=sys.stderr)
        # The details files grow with the number of jobs, so they can be skipped to save disk space
        details_on = args.write_admission_details
        if details_on and result.admission in _RESIZING_ADMISSIONS:
            # e.g. <out>-summary-jain-fair-thr-resize-count-penalty-square-details.json
            details_path = out_path.with_name(
                f"{out_path.stem}-summary-{Admission(result.admission).value}-details.json"
            )
            details = _resized_details(result, job_metadata, selections, queue_state=args.enable_queue_snapshots)
            details_path.write_text(_dumps_compact(details) + "\n", encoding="utf-8")
            print(f"Resized-job details → {details_path}", file=sys.stderr)
        elif details_on and result.admission in (
            Admission.JAIN_FAIR_HOLD,
            Admission.POLICY_JOB_HALT,
            Admission.POLICY_HALT,
            "jain-fair-hold",
            "job-halt",
            "halt",
        ):
            details_name = (
                f"{out_path.stem}-summary-jain-fair-hold-details.json"
                if result.admission in (Admission.JAIN_FAIR_HOLD, "jain-fair-hold", "halt")
                else f"{out_path.stem}-summary-job-halt-details.json"
            )
            details_path = out_path.with_name(details_name)
            details_path.write_text(
                json.dumps(_halted_details(result, job_metadata), indent=2) + "\n", encoding="utf-8"
            )
            print(f"Halted-job details → {details_path}", file=sys.stderr)
    if args.out and args.write_jain_index and result.jain_trace:
        jain_path = Path(args.out).expanduser().with_name(f"{Path(args.out).expanduser().stem}-summary-jain-index.json")
        jain_points = [
            {"time_s": time_s, "job_idx": idx, "queue_len": queue_len, "jain_index": jain}
            for time_s, idx, queue_len, jain in result.jain_trace
        ]
        jain_path.write_text(json.dumps(jain_points, indent=2) + "\n", encoding="utf-8")
        print(f"Jain index over time → {jain_path}", file=sys.stderr)
    if args.out and args.enable_queue_snapshots:
        out_path = Path(args.out).expanduser()
        snapshots_path = out_path.with_name(f"{out_path.stem}-summary-queue-snapshots.csv")
        _write_queue_snapshots(result, snapshots_path)
        print(f"Queue snapshots → {snapshots_path}", file=sys.stderr)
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
