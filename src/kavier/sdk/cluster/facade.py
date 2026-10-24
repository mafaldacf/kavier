"""Public ``kavier.sdk.cluster`` verb: ``schedule(jobs, ...) -> ClusterSimResult``.

Simulates a fixed-size GPU cluster running jobs of known duration under a scheduling policy
(``"distributed-fcfs"``, ``"distributed-backfill"``, ``"consolidated-fcfs"``, or
``"consolidated-backfill"``) and returns per-job metrics (wait, start/end, runtime, energy),
per-cluster metrics (makespan, utilisation, goodput, peaks), and a GPUs-in-use / queue-depth timeline.
The ``consolidated-*`` policies honour each job's ``nodes`` request (gang placement: exactly ``nodes``
distinct co-located nodes); the ``distributed-*`` policies ignore it (tight-pack).

The scheduling kernels live in :mod:`kavier.sdk.cluster.core.engine`; this facade adds input
normalisation, energy, and metrics. ``pandas`` is imported lazily (only for a DataFrame input) so a
bare import stays light.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

from kavier.sdk.cluster.core import engine
from kavier.sdk.cluster.core import metrics as _metrics
from kavier.sdk.cluster.vocab import Oversized, PlacementStrategy, Policy
from kavier.sdk.units import SECONDS_PER_HOUR, WS_PER_KWH

# Valid string values, derived from the enums (single home) -- used for the membership guards and their
# error messages, which render these tuples verbatim (e.g. ``('cap', 'drop')``).
_POLICIES = tuple(p.value for p in Policy)
_OVERSIZED = tuple(o.value for o in Oversized)
_PLACEMENTS = tuple(s.value for s in PlacementStrategy)


@dataclass(frozen=True)
class JobRecord:
    """Per-job simulation outcome. Canonical unit is seconds; ``*_h`` helpers give hours.

    Wait-time decomposition
    -----------------------
    ``wait_s`` (total queueing time) is split into two complementary parts:

    ``wait_behind_jobs_s`` (M4)
        Time from when the job became ready (``ready_s = max(submit_s, last_dep_end_s)``) until
        it first reached the **head of the queue** -- i.e. no other pending job was ranked ahead
        of it under the policy's ordering.

        - *FCFS policies*: the head is the oldest pending job.  A job reaches the head the
          moment all earlier-submitted jobs have themselves been started (FCFS head-of-line
          serialisation).
        - *Backfill policies*: the first tick the job is ranked position 0 in the sorted
          pending queue (by ``(-priority, submit_s)`` when priorities are enabled, by
          ``submit_s`` otherwise).  If the job starts via backfill while other jobs are still
          ranked ahead of it, it **never** reached the head -- its entire wait is charged here.

    ``wait_gpus_s`` (M5)
        Time from reaching the head of the queue until actually starting: ``start_s -
        head_of_queue_s``.  This reflects waiting for enough free GPUs / node slots.

        For a backfill job that started without ever reaching the head, this is 0.

    Invariant: ``wait_behind_jobs_s + wait_gpus_s == wait_s`` (up to floating-point rounding).
    A job that starts the moment it becomes ready has both values at 0.

    Contention measurements
    -----------------------
    Queue contention, measured at the job's ``submit_s`` and excluding the job itself:

    ``queue_len`` (M6)
        Number of other pending jobs (submitted, not yet started).
    ``queue_gpus`` (M7)
        GPUs requested across those pending jobs.
    ``queue_gpu_growth_rate`` (M8)
        GPUs of other jobs submitted minus GPUs of other jobs started over the last
        ``queue_growth_window_m`` minutes; positive means the queue is growing.

    Resource contention, measured when the job reaches the head of the queue:

    ``gpu_deficit`` (M9)
        ``gpus - idle GPUs`` cluster-wide at that instant; positive means resource contention. A
        backfilled job that never reached the head is evaluated at ``start_s`` (so gpu_deficit <= 0).
    
    ``gpu_fit_ratio`` (M10)
        ``count(nodes where gpu_slack_per_node >= 0) / job_nodes``
        where ``gpu_slack_per_node = node_idle_gpus - job_gpus_per_node``
    """

    job_id: Any
    gpus: int  # GPUs actually placed (after any oversized cap)
    submit_s: float
    start_s: float
    end_s: float
    wait_s: float  # start - ready_s (time queued after becoming ready)
    # --------------------------------------
    # >> Wait Decomposition
    # --------------------------------------
    wait_behind_jobs_s: float  # M4: ready_s -> head_of_queue_s (waiting behind other pending jobs)
    wait_gpus_s: float  # M5: head_of_queue_s -> start_s (waiting for free GPU/node resources)
    # --------------------------------------
    # << Wait Decomposition
    # --------------------------------------
    runtime_s: float  # end - start (equals the job's duration)
    turnaround_s: float  # end - ready_s (wait + runtime; ready_s = max(submit_s, max dep end_s))
    energy_kwh: float | None  # None when no per-GPU power is known
    nodes: tuple[tuple[int, int], ...]  # ((node_id, gpus_on_node), ...) the job was placed on
    dependencies: tuple[str, ...]  # job_id strings this job depends on (empty when none)
    priority: int = 0  # scheduling priority; higher value = higher priority
    # --------------------------------------
    # >> Contention Metrics
    # --------------------------------------
    queue_len: int = 0  # M6: other pending jobs at submit_s
    queue_gpus: int = 0  # M7: GPUs requested by those pending jobs
    queue_gpu_growth_rate: int = 0  # M8: GPUs submitted - GPUs started in the last window (>0 = growing)
    gpu_deficit: int = 0  # M9: job gpus - idle GPUs at head_of_queue_s (>0 = resource contention)
    gpu_fit_ratio: float = 0.0  # M10: count(nodes where gpu_slack_per_node >= 0) / req_nodes (pack view, all cluster nodes)
    gpu_fit_ratio_spread: float = 0.0  # M11: fit count among top-req_nodes most-free nodes / req_nodes (spread/LeastAllocated view)
    queue_gputime: float = 0.0  # M12: GPU-time (gpus * duration_s) of other pending jobs at submit_s
    queue_gputime_growth_rate: float = 0.0  # M13: GPU-time submitted - GPU-time started in the last window (>0 = growing)
    queue_len_growth_rate: float = 0.0  # jobs submitted - jobs started in the last window, normalised by window_s (jobs/s)
    # --------------------------------------
    # << Contention Metrics
    # --------------------------------------

    @property
    def submit_h(self) -> float:
        return self.submit_s / SECONDS_PER_HOUR

    @property
    def start_h(self) -> float:
        return self.start_s / SECONDS_PER_HOUR

    @property
    def end_h(self) -> float:
        return self.end_s / SECONDS_PER_HOUR

    @property
    def wait_h(self) -> float:
        return self.wait_s / SECONDS_PER_HOUR

    @property
    def runtime_h(self) -> float:
        return self.runtime_s / SECONDS_PER_HOUR

    @property
    def turnaround_h(self) -> float:
        return self.turnaround_s / SECONDS_PER_HOUR


@dataclass(frozen=True)
class ClusterMetrics:
    """Per-cluster aggregate metrics over the scheduled jobs."""

    n_jobs: int
    capacity_gpus: int
    makespan_s: float
    avg_wait_s: float
    avg_run_s: float
    avg_turnaround_s: float
    utilization: float  # GPU.s used / (capacity x makespan)
    goodput_jobs_per_s: float
    total_energy_kwh: float | None
    peak_gpus: int
    peak_queue: int

    @property
    def makespan_h(self) -> float:
        return self.makespan_s / SECONDS_PER_HOUR

    @property
    def avg_wait_h(self) -> float:
        return self.avg_wait_s / SECONDS_PER_HOUR

    @property
    def avg_run_h(self) -> float:
        return self.avg_run_s / SECONDS_PER_HOUR

    @property
    def avg_turnaround_h(self) -> float:
        return self.avg_turnaround_s / SECONDS_PER_HOUR


@dataclass(frozen=True)
class NodeRecord:
    """Per-node aggregate over the scheduled jobs. Canonical time unit is seconds."""

    node_id: int
    gpus: int  # GPUs on this node (its capacity; uniform = node_gpus, per-node on a heterogeneous cluster)
    jobs_hosted: int  # jobs that placed >=1 GPU on this node
    busy_gpu_s: float  # sum( (gpus-on-node x runtime_s) over hosted jobs
    utilization: float  # busy_gpu_s / (gpus x makespan_s)
    peak_gpus_used: int  # max concurrent GPUs in use on this node
    idle_s: float  # wall-seconds with zero GPUs in use over the makespan window
    energy_kwh: float | None  # apportioned per-job energy; None when no hosted job had power


@dataclass(frozen=True)
class Timeline:
    """Aligned step-series over one shared time axis (seconds); ``*_h`` gives hours."""

    times_s: list[float]
    gpus_in_use: list[float]
    queue_depth: list[float]

    @property
    def times_h(self) -> list[float]:
        return [t / SECONDS_PER_HOUR for t in self.times_s]


@dataclass(frozen=True)
class ClusterSimResult:
    """Result of :func:`schedule`: scheduled jobs, cluster metrics, timeline, node metrics, drops."""

    policy: str
    jobs: list[JobRecord]
    cluster: ClusterMetrics
    timeline: Timeline
    dropped: list[Any]
    nodes: list[NodeRecord]


def _expand_capacities(node_capacities: Mapping[int, int] | Sequence[int]) -> list[int]:
    """Expand a heterogeneous cluster spec into one GPU capacity per node.

    ``{2: 321, 8: 231}`` (GPUs-per-node -> node count) and ``[8, 8, 2, ...]`` (one entry per node)
    are both accepted; the node order is the mapping's insertion order / the sequence order.
    """
    if isinstance(node_capacities, Mapping):
        caps: list[int] = []
        for gpus, count in node_capacities.items():
            if int(count) < 1:
                raise ValueError(f"node count for {gpus}-GPU nodes must be >= 1, got {count}")
            caps.extend([int(gpus)] * int(count))
    else:
        caps = [int(c) for c in node_capacities]
    if not caps or min(caps) < 1:
        raise ValueError("node_capacities must be non-empty and every node must have >= 1 GPU")
    return caps


def _normalise(jobs: Any) -> list[dict[str, Any]]:
    """Coerce ``list[dict] | list[tuple] | pandas.DataFrame`` into canonical job dicts.

    Canonical keys: ``submit_s``, ``gpus``, ``duration_s`` (required); ``nodes`` (default 1),
    ``power_w_per_gpu`` (default None), ``job_id`` (default the row index),
    ``nodes_given`` (whether the input set ``nodes``).
    """
    if hasattr(jobs, "to_dict") and hasattr(jobs, "columns"):  # duck-typed pandas DataFrame
        rows: list[Mapping[str, Any]] = jobs.to_dict(orient="records")
    else:
        rows = list(jobs)

    out: list[dict[str, Any]] = []
    for index, row in enumerate(rows):
        if isinstance(row, Mapping):
            submit_s = row.get("submit_s", row.get("submit"))
            gpus = row.get("gpus")
            duration_s = row.get("duration_s", row.get("duration"))
            nodes_raw = row.get("nodes")
            nodes = 1 if nodes_raw is None or (isinstance(nodes_raw, float) and math.isnan(nodes_raw)) else nodes_raw
            nodes_given = nodes_raw is not None and not (isinstance(nodes_raw, float) and math.isnan(nodes_raw))
            power = row.get("power_w_per_gpu")
            job_id = row.get("job_id", index)
            deps_raw = row.get("dependencies")
        elif isinstance(row, (Sequence, tuple)) and not isinstance(row, (str, bytes)):
            submit_s, gpus, duration_s = row[0], row[1], row[2]
            nodes = row[3] if len(row) > 3 else 1
            nodes_given = len(row) > 3
            power = None
            job_id = index
            deps_raw = None
        else:
            raise TypeError(f"job {index} must be a mapping or a (submit_s, gpus, duration_s[, nodes]) tuple")
        if deps_raw and isinstance(deps_raw, str):
            dependencies: list[str] = json.loads(deps_raw)
        elif isinstance(deps_raw, list):
            dependencies = [str(d) for d in deps_raw]
        else:
            dependencies = []
        if submit_s is None or gpus is None or duration_s is None:
            raise ValueError(f"job {index} needs submit_s, gpus and duration_s")
        submit_f = float(submit_s)
        duration_f = float(duration_s)
        if math.isnan(submit_f) or math.isnan(duration_f):
            raise ValueError(f"job {index}: submit_s and duration_s must be finite numbers")
        # A blank/NaN power means "unknown" (energy stays None), not a NaN poisoning the total.
        power_f = None if power is None else float(power)
        if power_f is not None and math.isnan(power_f):
            power_f = None
        if isinstance(row, Mapping):
            priority_raw = row.get("priority")
        else:
            priority_raw = None
        out.append(
            {
                "index": index,
                "job_id": job_id,
                "submit_s": submit_f,
                "gpus": int(gpus),
                "duration_s": duration_f,
                "nodes": int(nodes) if nodes else 1,
                "nodes_given": nodes_given,
                "power_w_per_gpu": power_f,
                "dependencies": dependencies,
                "priority_raw": priority_raw,
            }
        )
    return out


def _validate_dependencies(jobs: list[dict]) -> None:
    """Raise ``ValueError`` when any dependency is unknown or not strictly before the depending job.

    A dependency ``dep_id`` is invalid when:
    - its string form does not match any ``str(job_id)`` in the dataset, OR
    - the dependency's ``submit_s`` >= the depending job's ``submit_s`` (must be strictly earlier).
    """
    id_to_submit: dict[str, float] = {str(j["job_id"]): j["submit_s"] for j in jobs}
    for j in jobs:
        for dep in j["dependencies"]:
            dep = str(dep)

            if dep not in id_to_submit:
                raise ValueError(
                    f"job {j['job_id']!r} depends on {dep!r}, which is not a known job_id"
                )
            if id_to_submit[dep] >= j["submit_s"]:
                raise ValueError(
                    f"job {j['job_id']} (submit_s={j['submit_s']}) depends on {dep} "
                    f"(submit_s={id_to_submit[dep]}), but a dependency must have a strictly "
                    f"earlier submit_s"
                )


def schedule(
    jobs: Any,
    *,
    policy: str = Policy.CONSOLIDATED_FCFS,
    num_nodes: int | None = None,
    node_gpus: int | None = None,
    node_capacities: Mapping[int, int] | Sequence[int] | None = None,
    oversized: str = Oversized.CAP,
    placement: str = PlacementStrategy.PACK,
    default_watts_per_gpu: float | None = None,
    enable_priorities: bool = False,
    queue_growth_window_m: float = 60.0,
) -> ClusterSimResult:
    """Simulate ``jobs`` on a homogeneous ``num_nodes x node_gpus`` datacenter and return per-job,
    per-cluster, and per-node metrics.

    ``jobs`` is a ``list[dict]`` / ``list[tuple]`` / ``pandas.DataFrame`` of
    ``submit_s, gpus, duration_s[, nodes, power_w_per_gpu, job_id]``. ``policy="distributed-fcfs"`` is
    strict FCFS timing and ``policy="distributed-backfill"`` is FIFO+backfill, both tight-pack (the
    ``nodes`` column is ignored); ``policy="consolidated-fcfs"`` / ``"consolidated-backfill"`` add
    consolidated (gang) placement that honours ``nodes`` -- a ``gpus``/``nodes`` job lands on exactly
    ``nodes`` distinct co-located nodes, never scattered wider. ``oversized`` is ``"cap"`` (clamp a
    too-big job to the cluster), ``"drop"`` (skip it; for the consolidated policies a job whose
    per-node share exceeds ``node_gpus`` is the too-big case), or ``"strict"`` (raise
    :class:`ValueError` before simulation if any job's ``gpus`` exceeds the cluster capacity).
    ``placement`` controls node-selection for the ``consolidated-*`` policies: ``"pack"`` (default)
    fills the least-free node first (bin-packing); ``"spread"`` prefers the most-free node, mirroring
    the Kubernetes ``LeastAllocated`` scorer. Ignored by the ``distributed-*`` policies. Energy per
    job is ``(power_w_per_gpu or default_watts_per_gpu) x gpus x runtime_s / 3.6e6`` kWh (``None``
    if no power). ``queue_growth_window_m`` is the look-back window X (seconds, > 0) for the
    queue-growth measurement ``JobRecord.queue_gpu_growth_rate`` (M8).

    **Heterogeneous clusters.** Pass ``node_capacities`` instead of ``num_nodes``/``node_gpus`` to
    give nodes different GPU counts: either ``{gpus_per_node: node_count}`` (e.g. ``{2: 321, 8: 231}``
    -> 552 nodes, 2490 GPUs) or one capacity per node (``[8, 8, 2, ...]``). Nodes are numbered in that
    order. On such a cluster only the ``consolidated-*`` policies are supported (``distributed-*``
    raises :class:`ValueError`), and every job must state ``nodes`` (replica count). ``gpus`` is the
    job's total, split evenly over ``nodes`` (``gpus / nodes`` per node, remainder to the first
    nodes). Each replica lands on a distinct node with enough free GPUs. ``oversized="cap"`` shrinks a
    job that cannot fit: ``gpus`` is clamped to ``sum(capacities)``, ``nodes`` is widened until the
    even split fits, and if no width fits ``gpus`` is lowered to the largest value that does
    (``JobRecord.gpus`` is what was actually placed).
    """
    if policy not in _POLICIES:
        raise ValueError(f"policy must be one of {_POLICIES}, got {policy!r}")
    if oversized not in _OVERSIZED:
        raise ValueError(f"oversized must be one of {_OVERSIZED}, got {oversized!r}")
    if placement not in _PLACEMENTS:
        raise ValueError(f"placement must be one of {_PLACEMENTS}, got {placement!r}")
    heterogeneous = node_capacities is not None
    capacities: list[int] = []
    if heterogeneous:
        if num_nodes is not None or node_gpus is not None:
            raise ValueError("pass either node_capacities or num_nodes/node_gpus, not both")
        if policy in (Policy.DISTRIBUTED_FCFS, Policy.DISTRIBUTED_BACKFILL):
            raise ValueError(
                f"{policy!r} is not supported with heterogeneous node_capacities; "
                "use consolidated-fcfs or consolidated-backfill"
            )
        capacities = _expand_capacities(node_capacities)
        num_nodes = len(capacities)
        node_gpus = max(capacities)  # largest node: bounds a single replica's share
    elif num_nodes is None or node_gpus is None:
        raise ValueError(
            "cluster needs num_nodes and node_gpus (e.g. num_nodes=4, node_gpus=8) or node_capacities"
        )
    _FCFS_POLICIES = (Policy.DISTRIBUTED_FCFS, Policy.CONSOLIDATED_FCFS)
    if enable_priorities and policy in _FCFS_POLICIES:
        raise ValueError(
            f"enable_priorities is not supported with FCFS policies ({policy!r}); "
            "use distributed-backfill or consolidated-backfill"
        )
    # --------------------------------------
    # >> Contention Metrics
    # --------------------------------------
    if queue_growth_window_m <= 0:
        raise ValueError(f"queue_growth_window_m must be > 0, got {queue_growth_window_m}")
    # --------------------------------------
    # << Contention Metrics
    # --------------------------------------
    num_nodes = int(num_nodes)
    node_gpus = int(node_gpus)
    if num_nodes < 1 or node_gpus < 1:
        raise ValueError(f"num_nodes and node_gpus must be >= 1, got {num_nodes} and {node_gpus}")
    capacity = sum(capacities) if heterogeneous else num_nodes * node_gpus

    norm = _normalise(jobs)
    _validate_dependencies(norm)
    if heterogeneous:
        _validate_heterogeneous_jobs(norm)
    if enable_priorities:
        missing = [j["job_id"] for j in norm if j["priority_raw"] is None]
        if missing:
            raise ValueError(
                f"enable_priorities=True but the following jobs have no 'priority' value: {missing}"
            )
    # Resolve final priority value: explicit int when present, 0 otherwise.
    for j in norm:
        j["priority"] = int(j["priority_raw"]) if j["priority_raw"] is not None else 0
    if oversized == Oversized.STRICT:
        for j in norm:
            if j["gpus"] > capacity:
                raise ValueError(
                    f"job {j['job_id']!r} requests {j['gpus']} GPUs but the cluster capacity is "
                    f"{capacity} (num_nodes={num_nodes}, node_gpus={node_gpus}); "
                    f"use oversized='cap' or 'drop' to allow oversized jobs"
                )
    # Resolve dependency job_id strings -> integer indices
    id_to_index: dict[str, int] = {str(j["job_id"]): j["index"] for j in norm}
    for j in norm:
        j["dep_indices"] = [id_to_index[d] for d in j["dependencies"]]
    ejobs = [
        engine.Job(
            j["index"], j["submit_s"], j["gpus"], j["duration_s"], j["nodes"],
            tuple(j["dep_indices"]), j["priority"],
        )
        for j in norm
    ]

    spread = placement == PlacementStrategy.SPREAD
    if policy == Policy.DISTRIBUTED_FCFS:
        placements = engine.run_fcfs(ejobs, num_nodes, node_gpus, oversized)
    elif policy == Policy.DISTRIBUTED_BACKFILL:
        placements = engine.run_backfill(ejobs, node_gpus, num_nodes, oversized, priorities=enable_priorities)
    elif policy == Policy.CONSOLIDATED_FCFS:
        placements = engine.run_fcfs_consolidated(
            ejobs, num_nodes, node_gpus, oversized, spread=spread,
            heterogeneous=heterogeneous, capacities=capacities,
        )
    else:  # consolidated-backfill
        placements = engine.run_backfill_consolidated(
            ejobs, node_gpus, num_nodes, oversized, spread=spread, priorities=enable_priorities,
            heterogeneous=heterogeneous, capacities=capacities,
        )

    placed = {p.idx: p for p in placements}
    # end_s keyed by job index -- used to compute dependency-aware ready_s below.
    idx_to_end_s: dict[int, float] = {
        job["index"]: placed[job["index"]].start_s + job["duration_s"]
        for job in norm
        if job["index"] in placed
    }
    records: list[JobRecord] = []
    head_times: list[float] = []  # clamped head_of_queue_s, aligned with ``records``
    requested_nodes: list[int] = []  # job's requested node count (from input spec), aligned with ``records``
    for job in norm:
        placement = placed.get(job["index"])
        if placement is None:
            continue
        start_s = placement.start_s
        gpus = placement.gpus
        runtime_s = job["duration_s"]
        end_s = start_s + runtime_s
        # ready_s: the moment the job became schedulable -- submit time, or whenever its last
        # dependency finished, whichever is later.
        dep_ends = [idx_to_end_s[d] for d in job["dep_indices"] if d in idx_to_end_s]
        ready_s = max(job["submit_s"], *dep_ends) if dep_ends else job["submit_s"]
        power = job["power_w_per_gpu"] if job["power_w_per_gpu"] is not None else default_watts_per_gpu
        energy_kwh = None if power is None else power * gpus * runtime_s / WS_PER_KWH
        # --------------------------------------
        # >> Wait Decomposition
        # --------------------------------------
        # M4: wait_behind_jobs_s    (computed from head_of_queue_s, captured in engine.py)
        # M5: wait_gpus_s           (computed from head_of_queue_s, captured in engine.py)
        # --------------------------------------
        # head_of_queue_s: the engine records when this job first reached the head of the queue.
        # Clamp to [ready_s, start_s] so that jobs that arrive after last_start in FCFS are
        # not credited with negative wait_behind_jobs_s.
        head_of_queue_s = max(ready_s, min(placement.head_of_queue_s, start_s))
        wait_s = start_s - ready_s
        wait_behind_jobs_s = head_of_queue_s - ready_s
        wait_gpus_s = start_s - head_of_queue_s
        head_times.append(head_of_queue_s)
        requested_nodes.append(job["nodes"])
        # --------------------------------------
        # << Wait Decomposition
        # --------------------------------------
        records.append(
            JobRecord(
                job_id=job["job_id"],
                gpus=gpus,
                submit_s=job["submit_s"],
                start_s=start_s,
                end_s=end_s,
                wait_s=wait_s,
                # --------------------------------------
                # >> Wait Decomposition
                # --------------------------------------
                wait_behind_jobs_s=wait_behind_jobs_s,
                wait_gpus_s=wait_gpus_s,
                # --------------------------------------
                # << Wait Decomposition
                # --------------------------------------
                runtime_s=runtime_s,
                turnaround_s=end_s - ready_s,
                energy_kwh=energy_kwh,
                nodes=placement.nodes,
                dependencies=tuple(job["dependencies"]),
                priority=job["priority"],
            )
        )

    # --------------------------------------
    # >> Contention Metrics
    # --------------------------------------
    # M6: queue_len         (at job submit_s)
    # M7: queue_gpus        (at job submit_s)
    # M8: queue_gpu_growth_rate (at job submit_s)
    # M9: gpu_deficit          (at job head_of_queue_s, captured in engine.py)
    # M10: gpu_fit_ratio
    # --------------------------------------
    # These measurements need every job's start/end/gpus/head-of-queue time (e.g. M6 for one job
    # depends on when other jobs start), so they can only be computed after all records exist.
    # Hence the records are rebuilt here with the contention fields filled in (JobRecord is frozen).
    contention = _metrics.contention_metrics(
        [(r.submit_s, r.start_s, r.end_s, r.gpus, h, r.nodes, rn)
         for r, h, rn in zip(records, head_times, requested_nodes)],
        capacity,
        queue_growth_window_m,
        capacities if heterogeneous else node_gpus,
    )
    records = [
        replace(r, queue_len=queue_len, queue_gpus=queue_gpus, queue_gpu_growth_rate=queue_gpu_growth_rate, gpu_deficit=gpu_deficit, gpu_fit_ratio=gpu_fit_ratio, gpu_fit_ratio_spread=gpu_fit_ratio_spread, queue_gputime=queue_gputime, queue_gputime_growth_rate=queue_gputime_growth_rate, queue_len_growth_rate=queue_len_growth_rate)
        for r, (queue_len, queue_gpus, queue_gpu_growth_rate, gpu_deficit, gpu_fit_ratio, gpu_fit_ratio_spread, queue_gputime, queue_gputime_growth_rate, queue_len_growth_rate) in zip(records, contention)
    ]
    # --------------------------------------
    # << Contention Metrics
    # --------------------------------------
    dropped = [job["job_id"] for job in norm if job["index"] not in placed]
    cluster, timeline = _summarise(records, capacity)
    nodes = _node_records(records, capacities if heterogeneous else [node_gpus] * num_nodes)
    return ClusterSimResult(
        policy=policy, jobs=records, cluster=cluster, timeline=timeline, dropped=dropped, nodes=nodes
    )


def _validate_heterogeneous_jobs(jobs: list[dict[str, Any]]) -> None:
    """Every job on a heterogeneous cluster must state ``nodes``."""
    for j in jobs:
        if not j["nodes_given"]:
            raise ValueError(f"job {j['job_id']!r}: 'nodes' is required on a heterogeneous cluster")


def _node_records(records: list[JobRecord], capacities: Sequence[int]) -> list[NodeRecord]:
    """Per-node aggregates over the makespan window ``[min start, max end]``.

    Node energy is the per-job energy apportioned by GPU fraction (``energy_kwh x gpus_on_node /
    gpus``), so per-node energies sum to the cluster total and a job with unknown power contributes
    nothing (never a poisoned NaN). ``capacities[n]`` is node ``n``'s GPU count.
    """
    num_nodes = len(capacities)
    if not records:
        return [
            NodeRecord(
                node_id=n,
                gpus=capacities[n],
                jobs_hosted=0,
                busy_gpu_s=0.0,
                utilization=0.0,
                peak_gpus_used=0,
                idle_s=0.0,
                energy_kwh=None,
            )
            for n in range(num_nodes)
        ]
    t0 = min(r.start_s for r in records)
    t_end = max(r.end_s for r in records)
    makespan_s = t_end - t0
    intervals: dict[int, list[tuple[float, float, int]]] = {n: [] for n in range(num_nodes)}
    jobs_hosted = {n: 0 for n in range(num_nodes)}
    busy_gpu_s = {n: 0.0 for n in range(num_nodes)}
    energy = {n: 0.0 for n in range(num_nodes)}
    energy_known = {n: False for n in range(num_nodes)}
    for r in records:
        for node_id, count in r.nodes:
            intervals[node_id].append((r.start_s, r.end_s, count))
            jobs_hosted[node_id] += 1
            busy_gpu_s[node_id] += count * r.runtime_s
            if r.energy_kwh is not None and r.gpus > 0:
                energy[node_id] += r.energy_kwh * count / r.gpus
                energy_known[node_id] = True
    out: list[NodeRecord] = []
    for node_id in range(num_nodes):
        node_gpus = capacities[node_id]
        peak, idle = _metrics.node_activity(intervals[node_id], t0, t_end)
        util = busy_gpu_s[node_id] / (node_gpus * makespan_s) if node_gpus > 0 and makespan_s > 0 else 0.0
        out.append(
            NodeRecord(
                node_id=node_id,
                gpus=node_gpus,
                jobs_hosted=jobs_hosted[node_id],
                busy_gpu_s=busy_gpu_s[node_id],
                utilization=util,
                peak_gpus_used=peak,
                idle_s=idle,
                energy_kwh=energy[node_id] if energy_known[node_id] else None,
            )
        )
    return out


def _summarise(records: list[JobRecord], capacity_gpus: int) -> tuple[ClusterMetrics, Timeline]:
    """Per-cluster metrics + the aligned GPUs-in-use / queue-depth timeline over the scheduled jobs."""
    if not records:
        empty = ClusterMetrics(
            n_jobs=0,
            capacity_gpus=capacity_gpus,
            makespan_s=0.0,
            avg_wait_s=0.0,
            avg_run_s=0.0,
            avg_turnaround_s=0.0,
            utilization=0.0,
            goodput_jobs_per_s=0.0,
            total_energy_kwh=None,
            peak_gpus=0,
            peak_queue=0,
        )
        return empty, Timeline(times_s=[], gpus_in_use=[], queue_depth=[])

    n = len(records)
    makespan_s = max(r.end_s for r in records) - min(r.start_s for r in records)
    avg_wait_s = sum(r.wait_s for r in records) / n
    avg_run_s = sum(r.runtime_s for r in records) / n
    avg_turnaround_s = sum(r.turnaround_s for r in records) / n
    gpu_seconds = sum(r.gpus * r.runtime_s for r in records)  # area under the GPUs-in-use curve
    utilization = gpu_seconds / (capacity_gpus * makespan_s) if capacity_gpus > 0 and makespan_s > 0 else 0.0
    goodput = n / makespan_s if makespan_s > 0 else 0.0
    energies = [r.energy_kwh for r in records if r.energy_kwh is not None]
    total_energy = sum(energies) if energies else None

    # Timeline events, shifted so the axis starts at the first arrival.
    t0 = min(r.submit_s for r in records)
    gpu_events: list[tuple[float, float]] = []
    queue_events: list[tuple[float, float]] = []
    for r in records:
        gpu_events.append((r.start_s - t0, float(r.gpus)))  # claim GPUs at start
        gpu_events.append((r.end_s - t0, -float(r.gpus)))  # release them at end
        queue_events.append((r.submit_s - t0, 1.0))  # enter the queue at submit
        queue_events.append((r.start_s - t0, -1.0))  # leave it at start
    t_end = max(r.end_s for r in records) - t0
    times, gpus_series, queue_series = _metrics.build_timeline(gpu_events, queue_events, t_end)
    peak_gpus = int(max(gpus_series)) if gpus_series else 0
    peak_queue = int(max(queue_series)) if queue_series else 0

    metrics = ClusterMetrics(
        n_jobs=n,
        capacity_gpus=capacity_gpus,
        makespan_s=makespan_s,
        avg_wait_s=avg_wait_s,
        avg_run_s=avg_run_s,
        avg_turnaround_s=avg_turnaround_s,
        utilization=utilization,
        goodput_jobs_per_s=goodput,
        total_energy_kwh=total_energy,
        peak_gpus=peak_gpus,
        peak_queue=peak_queue,
    )
    return metrics, Timeline(times_s=times, gpus_in_use=gpus_series, queue_depth=queue_series)
