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
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

import admission_policies as _admission
from kavier.sdk.cluster.core import engine
from kavier.sdk.cluster.core import metrics as _metrics
from kavier.sdk.cluster.core.cluster_size_schedule import ClusterSizeChange, ClusterSizeSchedule
from kavier.sdk.cluster.core.vc_quota_schedule import VcQuotaChange
from kavier.sdk.cluster.vocab import Admission, Oversized, PlacementStrategy, Policy
from kavier.sdk.units import SECONDS_PER_HOUR, WS_PER_KWH

if TYPE_CHECKING:
    from admission_policies.recommender import RecommendationClient

# Valid string values, derived from the enums (single home) -- used for the membership guards and their
# error messages, which render these tuples verbatim (e.g. ``('cap', 'drop')``).
_POLICIES = tuple(p.value for p in Policy)
_ADMISSIONS = tuple(a.value for a in Admission)
_OVERSIZED = tuple(o.value for o in Oversized)
_PLACEMENTS = tuple(s.value for s in PlacementStrategy)


@dataclass(frozen=True)
class JobRecord:
    """Per-job simulation outcome. Canonical unit is seconds; ``*_h`` helpers give hours.

    Wait-time decomposition
    -----------------------
    Three related durations (all in seconds)::

        total_wait_s = start_s - submit_s                       dependency wait + admission_time_s + queue
        wait_s       = start_s - ready_s                        admission_time_s + queue (no dependency wait)
        queue_time_s = wait_s - admission_time_s                       pure time in the queue

    ``ready_s = max(submit_s, last_dep_end_s)``; ``admission_time_s`` is the part of
    ``[halted_at_s, released_at_s]`` that falls inside ``[ready_s, start_s]``.

    ``queue_time_s`` (pure queueing time after the job became ready, excluding admission wait) is split into two
    complementary parts:

    ``wait_behind_jobs_s`` (M4)
        Time from when the job became ready (``ready_s = max(submit_s, last_dep_end_s)``) until
        it first reached the **head of the queue** -- i.e. no other pending job was ranked ahead
        of it under the policy's ordering, excluding any time spent halted by the admission policy.
        Includes the part spent blocked by the VC quota (``fairshare_behind_s``).

        - *FCFS policies*: the head is the oldest pending job.  A job reaches the head the
          moment all earlier-submitted jobs have themselves been started (FCFS head-of-line
          serialisation).
        - *Backfill policies*: the first tick the job is ranked position 0 in the sorted
          pending queue (by ``(-priority, submit_s)`` when priorities are enabled, by
          ``submit_s`` otherwise).  If the job starts via backfill while other jobs are still
          ranked ahead of it, it **never** reached the head -- its entire wait is charged here.

    ``wait_gpus_s`` (M5)
        Time from reaching the head of the queue until actually starting, excluding any time spent
        halted by the admission policy: ``start_s - head_of_queue_s - admission_head_s``.
        This reflects waiting for enough free GPUs / node slots. Includes the part spent blocked by
        the VC quota (``fairshare_head_s``).

        For a backfill job that started without ever reaching the head, this is 0.

    ``fairshare_delay_s`` (M5a)
        Time the job was held back because its VC had used up its quota (0 when no ``vc_quotas``
        are given). It is the sum of two parts, each a SUBSET of the bucket it fell in (it is not
        subtracted from that bucket):

        - ``fairshare_behind_s``: quota time before the job reached the head (backfill only);
          part of ``wait_behind_jobs_s``.
        - ``fairshare_head_s``: quota time from the head until the job started; part of
          ``wait_gpus_s``.

    Invariant: ``wait_behind_jobs_s + wait_gpus_s == queue_time_s`` (up to floating-point rounding), and
    ``fairshare_behind_s <= wait_behind_jobs_s``, ``fairshare_head_s <= wait_gpus_s``. A job that
    starts the moment it becomes ready has all values at 0.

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
        where ``gpu_slack_per_node = node_idle_gpus - job_gpus_per_node``. None unless
        ``metrics.COMPUTE_GPU_FIT_RATIO`` is True.
    """

    job_id: Any
    gpus: int  # GPUs actually placed (after any oversized cap)
    submit_s: float
    start_s: float
    end_s: float
    wait_s: float  # start - ready_s (time queued after becoming ready)
    total_wait_s: float  # start - submit_s (submission to start: dependency wait + admission_time_s + queue)
    queue_time_s: float  # wait_s minus admission_time_s (pure time in the queue; == wait_s when the job was not halted)
    # time held by the halt admission policy inside [ready_s, start_s] (0 when not halted); wait_s - queue_time_s
    admission_time_s: float

    # M4: ready_s -> head_of_queue_s (waiting behind other pending jobs); includes fairshare_behind_s
    wait_behind_jobs_s: float
    # M5: head_of_queue_s -> start_s (waiting for free GPU/node resources); includes fairshare_head_s
    wait_gpus_s: float
    # M5a: time held back by the VC quota = fairshare_behind_s + fairshare_head_s (a subset of wait_s, not subtracted
    # from M4/M5); 0 when no quota or no quota delay
    fairshare_delay_s: float
    fairshare_behind_s: float  # M5a-i: part of fairshare_delay_s before the job reached the head (backfill only)
    fairshare_head_s: float  # M5a-ii: part of fairshare_delay_s from the head until the job started

    runtime_s: float  # end - start (equals the job's duration)
    turnaround_s: float  # end - ready_s (wait + runtime; ready_s = max(submit_s, max dep end_s))
    energy_kwh: float | None  # None when no per-GPU power is known
    nodes: tuple[tuple[int, int], ...]  # ((node_id, gpus_on_node), ...) the job was placed on
    dependencies: tuple[str, ...]  # job_id strings this job depends on (empty when none)
    priority: int = 0  # scheduling priority; higher value = higher priority
    vc: str = ""  # virtual-cluster label from the input ("" = none)
    # --------------------------------------
    # >> Contention Metrics
    # --------------------------------------
    queue_len: int = 0  # M6: other pending jobs at submit_s
    queue_gpus: int = 0  # M7: GPUs requested by those pending jobs
    queue_gpu_growth_rate: float = 0  # M8: GPUs submitted - GPUs started in the last window (>0 = growing)
    gpu_deficit: int = 0  # M9: job gpus - idle GPUs at head_of_queue_s (>0 = resource contention)
    # M10: count(nodes where gpu_slack_per_node >= 0) / req_nodes (pack view, all cluster nodes)
    gpu_fit_ratio: float | None = 0.0
    # M11: fit count among top-req_nodes most-free nodes / req_nodes (spread/LeastAllocated view)
    gpu_fit_ratio_spread: float = 0.0
    queue_gputime: float = 0.0  # M12: GPU-time (gpus * duration_s) of other pending jobs at submit_s
    # M13: GPU-time submitted - GPU-time started in the last window (>0 = growing)
    queue_gputime_growth_rate: float = 0.0
    # jobs submitted - jobs started in the last window, normalised by window_s (jobs/s)
    queue_len_growth_rate: float = 0.0
    # --------------------------------------
    # << Contention Metrics
    # --------------------------------------
    # --------------------------------------
    # >> Admission policy (see ``schedule(admission=...)``); ``gpus`` / ``runtime_s`` are the NEW config
    # --------------------------------------
    resized: bool = False  # True when the admission policy changed this job's GPUs (and duration)
    resize_skipped: bool = False  # True when the service had no size or no duration for the job: it is kept unchanged
    halted: bool = False  # True when the admission policy halted this job
    orig_gpus: int = 0  # GPUs before admission (== ``gpus`` when not resized)
    orig_duration_s: float = 0.0  # duration before admission (== ``runtime_s`` when not resized)
    orig_nodes: int = 0  # nodes the job requested in the input (the nodes it was placed on are ``len(nodes)``)
    orig_category: str = ""  # job category of ``orig_gpus`` ("" when no admission policy is active)
    category: str = ""  # job category of ``gpus`` ("" when no admission policy is active)
    target_gpu: int = 0  # resized jobs: GPU count the policy picked with the recommender
    target_nodes: int = 0  # resized jobs: nodes the policy gives the job at ``target_gpu``
    recommendation_used: bool = False  # resized jobs: True when the size came from the recommendation service
    recommendation_source: str = "none"  # "none" | "file" | "service" | "skip"
    # "timeout" | "unavailable" | "service-error" | "invalid-answer"
    # | "no-recommendation" (no duration from /predictions/duration)
    # | "no-valid-size" (no size from /policies/jain-fair, e.g. all are below the minimum GPUs)
    recommendation_skip_reason: str = ""
    recommendation_linear_estimate: float | None = None  # the service's linear estimate (est_duration_linear_s)
    jain_index_before: float = 0.0  # resized jobs: weighted Jain index with the job at its original GPU count
    jain_index: float = 0.0  # resized jobs: weighted Jain index with the job at its new GPU count
    jain_weights: dict[str, float] = field(default_factory=dict)  # resized jobs: {category: weight} at that moment
    # (job_id, GPUs, wait until admission, jobs overtaken) of the queued jobs (queue order, without this job; only with
    # enable_queue_snapshots)
    queue_job_gpus: list[tuple[str, int, float, int]] = field(default_factory=list)
    # resized jobs: throughput (samples/s) of the new GPU count, when the service gave it
    new_throughput: float | None = None
    # Fewest GPUs to avoid OOM (None: unknown), for the jobs sized by an oom-resize policy, min-gpus or prefer-8-gpus
    min_gpus: int | None = None
    min_gpus_unknown: bool = False  # True when the service did not know the job's minimum GPUs (any resizing policy)
    recommender_asked: bool = False  # True when the service was asked to size the job (any resizing policy)
    # jobs alpha-fair-thr-resize sized: the /policies/alpha-fair answer
    alpha: dict[str, Any] = field(default_factory=dict)
    halted_at_s: float = 0.0  # halted jobs: when the admission policy held the job back
    released_at_s: float = 0.0  # halted jobs: when the job was released to the queue (0 if never released)
    halted_by: str = ""  # halted jobs: the dominant starved category at the moment of the halt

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
    capacity_gpus: float  # the time-weighted average over the makespan when the cluster grows or shrinks, else an int
    makespan_s: float
    avg_wait_s: float
    avg_run_s: float
    avg_turnaround_s: float
    utilization: float  # GPU.s used / (capacity x makespan)
    goodput_jobs_per_s: float
    total_energy_kwh: float | None
    peak_gpus: int
    peak_queue: int
    n_resized: int = 0  # jobs the admission policy re-sized (0 when no policy ran)
    n_resized_up: int = 0  # resized jobs given more GPUs than they asked for
    n_resized_down: int = 0  # resized jobs given fewer GPUs than they asked for
    n_resize_skipped: int = 0  # jobs kept unchanged because the service had no size or no duration for them
    n_unknown_min_gpus: int = 0  # jobs whose minimum GPUs the service did not know (0 when no policy ran)
    n_recommender_asked: int = 0  # jobs the service was asked to size, each counted once (0 when no policy ran)
    n_halted: int = 0  # jobs the admission policy halted (0 when no policy ran)
    avg_jain_index: float | None = None  # mean per-job Jain index over the queue each job entered (None without jobs)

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
    utilization: float  # busy_gpu_s / (gpus x the part of makespan_s that the node was in the cluster)
    peak_gpus_used: int  # max concurrent GPUs in use on this node
    idle_s: float  # wall-seconds in the cluster with zero GPUs in use over the makespan window
    energy_kwh: float | None  # apportioned per-job energy; None when no hosted job had power


@dataclass(frozen=True)
class Timeline:
    """Aligned step-series over one shared time axis (seconds); ``*_h`` gives hours."""

    times_s: list[float]
    gpus_in_use: list[float]
    queue_depth: list[float]
    # ``(time_s, GPUs in the cluster from then on)``, on the same time axis. One entry when the size never changes.
    capacity_steps: list[tuple[float, int]] = field(default_factory=list)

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
    drop_reasons: dict[Any, str] = field(default_factory=dict)  # job_id -> why the job was dropped
    admission: str = Admission.NONE  # admission policy the run used
    # Jain index at every job admission: ``(time_s, job idx, jobs in the queue incl. the job, index)``
    jain_trace: list[tuple[float, int, int, float]] = field(default_factory=list)
    # Queue state at every job submission (only with ``enable_queue_snapshots``), see ``BaseAdmission.queue_snapshots``
    queue_snapshots: list[dict[str, Any]] = field(default_factory=list)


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
            vc = str(row.get("vc") or "")  # optional VC label; "" = no VC (never matches a quota entry)
        elif isinstance(row, (Sequence, tuple)) and not isinstance(row, (str, bytes)):
            submit_s, gpus, duration_s = row[0], row[1], row[2]
            nodes = row[3] if len(row) > 3 else 1
            nodes_given = len(row) > 3
            power = None
            job_id = index
            deps_raw = None
            vc = ""  # tuple rows carry no VC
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
            metadata = row.get("metadata")
            if metadata is None:
                # Blank, as in a CSV, when missing. The text "nan" would look like a GPU model or a training field
                meta_dict = {
                    str(k): "" if v is None or (isinstance(v, float) and math.isnan(v)) else str(v)
                    for k, v in row.items()
                    if str(k).startswith(("metadata.", "resources."))
                }
                metadata = meta_dict if meta_dict else None
        else:
            priority_raw = None
            metadata = None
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
                "vc": vc,
                "metadata": metadata or {},
            }
        )
    return out


def _validate_dependencies(jobs: list[dict[str, Any]]) -> None:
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
                raise ValueError(f"job {j['job_id']!r} depends on {dep!r}, which is not a known job_id")
            if id_to_submit[dep] >= j["submit_s"]:
                raise ValueError(
                    f"job {j['job_id']} (submit_s={j['submit_s']}) depends on {dep} "
                    f"(submit_s={id_to_submit[dep]}), but a dependency must have a strictly "
                    f"earlier submit_s"
                )


def _normalise_quota_changes(
    changes: Sequence[tuple[float, str, int]] | None, policy: str, oversized: str, vc_queues: bool
) -> list[VcQuotaChange]:
    """The changes of the VC quotas in time order. Raises when the run does not support them."""
    if not changes:
        return []
    if policy not in (Policy.CONSOLIDATED_FCFS, Policy.CONSOLIDATED_BACKFILL):
        raise ValueError(f"vc_quota_changes needs a consolidated policy, got {policy!r}")
    if not vc_queues:
        raise ValueError("vc_quota_changes requires vc_queues=True")
    if oversized != Oversized.CAP:
        raise ValueError(f"vc_quota_changes requires oversized='cap', got {oversized!r}")
    quota_changes = [VcQuotaChange(float(time_s), vc, int(gpus)) for time_s, vc, gpus in changes]
    if any(change.gpus < 0 for change in quota_changes):
        raise ValueError("vc_quota_changes: a quota must be >= 0 GPUs")
    return sorted(quota_changes, key=lambda change: change.time_s)


def _cluster_size_schedule(
    changes: Sequence[tuple[float, int]] | None,
    num_nodes: int,
    node_gpus: int,
    policy: str,
    heterogeneous: bool,
    vc_queues: bool,
) -> ClusterSizeSchedule | None:
    """The nodes of the cluster over time, None when they never change. Raises when the run does not support changes."""
    if not changes:
        return None
    if policy not in (Policy.CONSOLIDATED_FCFS, Policy.CONSOLIDATED_BACKFILL):
        raise ValueError(f"cluster_size_changes needs a consolidated policy, got {policy!r}")
    if heterogeneous:
        raise ValueError("cluster_size_changes is not supported with heterogeneous node_capacities")
    if not vc_queues:
        raise ValueError("cluster_size_changes requires vc_queues=True")
    return ClusterSizeSchedule(
        num_nodes, node_gpus, [ClusterSizeChange(float(time_s), int(nodes)) for time_s, nodes in changes]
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
    vc_quotas: Mapping[str, int] | None = None,
    vc_quota_changes: Sequence[tuple[float, str, int]] | None = None,
    cluster_size_changes: Sequence[tuple[float, int]] | None = None,
    vc_queues: bool = False,
    admission: str = Admission.NONE,
    admission_base_threshold_s: float = _admission.DEFAULT_BASE_THRESHOLD_S,
    admission_categories: Mapping[str, int] | None = None,
    admission_recommender_client: RecommendationClient | None = None,
    admission_min_wait_share: float | None = None,
    admission_max_growth_factor: int | None = None,
    admission_percentile: float | None = None,
    admission_trigger_overtaken: int | None = None,
    admission_trigger_hol_blocked_jobs: int | None = None,
    admission_allow_shrink: bool = True,
    admission_compute_weights_for_original_sizes: bool = False,
    admission_policy_action_on: str = "trigger",
    admission_alpha_ceiling_set_by: str = "pending_and_running_jobs_all",
    admission_prefer_8_gpus_allow_shrink: bool = True,
    admission_max_shrink_factor: int | None = None,
    admission_default_gpu_model: str | None = None,
    enable_queue_snapshots: bool = False,
    record_jain_trace: bool = True,
    record_admission_details: bool = True,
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

    **VC queues.** ``vc_queues=True`` (requires ``vc_quotas``) gives every virtual cluster its own
    queue instead of one global queue: order, head of queue (so ``wait_behind_jobs_s`` /
    ``wait_gpus_s``) and the queue measurements (``queue_len``, ``queue_gpus``, ``queue_gputime`` and
    their growth rates) are per VC, and a blocked job only holds back its own VC. The queues share the
    cluster's GPUs. With ``vc_queues=False`` (default) quotas only cap each VC's in-flight GPUs.

    **Quotas that change.** ``vc_quota_changes`` is a list of ``(time_s, vc, gpus)``. From ``time_s`` on, the quota of
    ``vc`` is ``gpus``. ``vc_quotas`` has the quotas at the start. Running jobs always finish, so a VC whose quota
    shrinks starts no job until it is back under it. A job larger than the quota is capped to it, when it is submitted
    and again when it starts. Needs ``vc_queues=True``, a ``consolidated-*`` policy and ``oversized="cap"``.

    **A cluster that grows and shrinks.** ``cluster_size_changes`` is a list of ``(time_s, nodes)``. From ``time_s`` on,
    the cluster has ``nodes`` nodes. ``num_nodes`` is the size at the start. Running jobs always finish. A removed node
    takes no new jobs and leaves the cluster when its last job ends. The size of a job, and the sizes that a policy can
    give it, are limited to the smallest size of the cluster. ``capacity_gpus`` and ``utilization`` use the
    time-weighted average of the GPUs in the cluster. Needs ``vc_queues=True``, a ``consolidated-*`` policy and nodes
    with the same number of GPUs.

    **Admission policy.** ``admission="none"`` (default) runs every job as submitted.
    ``admission="jain-fair-thr-resize"`` re-sizes each job's GPU count on submission to balance
    per-job queue fairness and normalized throughput gain, weighting each category by its share of the queue time
    (see :mod:`admission_policies`). ``admission="jain-fair-hold"`` (alias ``"job-halt"``) sizes each job like
    jain-fair-thr-resize (asking ``admission_recommender_client``) but never resizes it: a job whose size
    would change (grow or shrink) is held back, with its original size, until policy_action_enabled turns False again.
    ``admission="jain-fair-thr-resize-count-penalty"`` is jain-fair-thr-resize whose category weights are the
    queue time share divided by the share of pending jobs the category holds, penalizing categories with many jobs in
    the queue. ``admission="jain-fair-thr-resize-count-penalty-square"`` divides by the squared share instead,
    penalizing them more strongly.
    ``admission="jain-fair-oom-resize"`` is jain-fair-thr-resize where the recommender
    (``admission_recommender_client``) ignores the throughputs: the job gets the fairest size at or above
    the fewest GPUs it needs to avoid OOM. ``admission="jain-fair-oom-resize-count-penalty"`` is the same with the
    weights of jain-fair-thr-resize-count-penalty.
    ``admission="min-gpus"`` gives each job the fewest GPUs that avoid OOM, and ``admission="prefer-8-gpus"`` gives it 8
    GPUs, or the closest size it can run with. Both act on every arriving job and ignore the size limits below. With
    ``admission_prefer_8_gpus_allow_shrink=False``, prefer-8-gpus keeps the request of a job that asks for more than 8.
    ``admission_categories`` is an ordered ``{name: min_gpus}``
    mapping (the first is 1; a category ends before the next one's minimum, the last is unbounded); the default is
    ``XS: 1, S: 3, M: 9, L: 17, XL: 33``. The policy is dormant until the ``admission_percentile`` (default 90) queue
    time of a category's pending jobs exceeds ``admission_base_threshold_s`` (default 10 s; checked at every job
    arrival), and turns off again once no category does. While it is on, the category weights are epsilon-smoothed.
    ``admission_policy_action_on="continuous"`` skips that trigger: the policy acts on every arriving job (not with
    ``jain-fair-hold``, whose held jobs would never be released).
    In the alpha-fair policies, ``admission_alpha_ceiling_set_by`` picks the jobs whose largest gain a new job
    must exceed to grow: every queued job with a known gain (``pending_jobs_all``), the queued jobs they sized
    (``pending_jobs_resized``), every queued and running job with a known gain
    (``pending_and_running_jobs_all``, the default), or the queued and running jobs they sized
    (``pending_and_running_jobs_resized``). For the fair-gpu policies, a job may grow to
    ``admission_max_growth_factor`` times its GPUs and shrink to 1/``admission_max_shrink_factor`` of its GPUs,
    rounded up (-1 = no limit: the cluster capacity, or 1 GPU).
    Every policy except ``"none"`` needs ``admission_recommender_client``. The recommender drops the sizes that run out
    of memory and estimates the duration. It sizes every job for ``admission_default_gpu_model``, or for the GPU
    model of the job in the trace (``resources.gpu_model``) when it is None. Without an estimate, the duration scales
    inversely (``new = old * old_gpus / new_gpus``, so +100% GPUs halves it).
    ``JobRecord.gpus`` / ``runtime_s`` are
    the values actually run; ``resized`` / ``halted`` / ``orig_gpus`` / ``orig_duration_s`` / ``orig_category`` /
    ``category`` record the change.

    **Recorded data.** Both grow with the number of jobs and can be turned off to save memory.
    ``record_jain_trace=False`` leaves ``jain_trace`` empty (``ClusterMetrics.avg_jain_index`` is still computed).
    ``record_admission_details=False`` leaves the per-job fields read only by the details JSON at their defaults
    (``jain_index_before``, ``jain_index``, ``jain_weights``, ``new_throughput``, ``recommendation_linear_estimate``).
    """
    if policy not in _POLICIES:
        raise ValueError(f"policy must be one of {_POLICIES}, got {policy!r}")
    if oversized not in _OVERSIZED:
        raise ValueError(f"oversized must be one of {_OVERSIZED}, got {oversized!r}")
    if placement not in _PLACEMENTS:
        raise ValueError(f"placement must be one of {_PLACEMENTS}, got {placement!r}")
    if admission not in _ADMISSIONS:
        raise ValueError(f"admission must be one of {_ADMISSIONS}, got {admission!r}")
    if admission_policy_action_on not in _admission.ACTION_ON:
        raise ValueError(
            f"admission_policy_action_on must be one of {_admission.ACTION_ON}, got {admission_policy_action_on!r}"
        )
    if admission_alpha_ceiling_set_by not in _admission.CEILING_SET_BY:
        raise ValueError(
            f"admission_alpha_ceiling_set_by must be one of {_admission.CEILING_SET_BY}, "
            f"got {admission_alpha_ceiling_set_by!r}"
        )
    if vc_queues and not vc_quotas:
        raise ValueError("vc_queues=True requires vc_quotas")
    quota_changes = _normalise_quota_changes(vc_quota_changes, policy, oversized, vc_queues)
    heterogeneous = node_capacities is not None
    capacities: list[int] = []
    if node_capacities is not None:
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
        raise ValueError("cluster needs num_nodes and node_gpus (e.g. num_nodes=4, node_gpus=8) or node_capacities")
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
    cluster_size = _cluster_size_schedule(cluster_size_changes, num_nodes, node_gpus, policy, heterogeneous, vc_queues)
    if cluster_size is not None:
        num_nodes = cluster_size.smallest  # limits the size of the jobs, the kernel adds the other nodes
    capacity = sum(capacities) if heterogeneous else num_nodes * node_gpus

    norm = _normalise(jobs)
    _validate_dependencies(norm)
    if heterogeneous:
        _validate_heterogeneous_jobs(norm)
    if enable_priorities:
        missing = [j["job_id"] for j in norm if j["priority_raw"] is None]
        if missing:
            raise ValueError(f"enable_priorities=True but the following jobs have no 'priority' value: {missing}")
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
    # normalise quotas to ints; None/empty disables quota enforcement in every kernel
    vc_quotas_int: dict[str, int] | None = {k: int(v) for k, v in vc_quotas.items()} if vc_quotas else None
    if vc_quotas_int:
        # skip VCs of CPU-only jobs: a quota caps GPUs, and admission never resizes a 0-GPU job
        unlisted = sorted({j["vc"] for j in norm if j["gpus"] > 0} - vc_quotas_int.keys())
        if unlisted:
            warnings.warn(
                f"VC(s) {unlisted} have no row in the VC quotas; their jobs are not limited by a quota",
                UserWarning,
                stacklevel=2,
            )
    if oversized == Oversized.STRICT and vc_quotas_int:
        for j in norm:
            vc_quota = vc_quotas_int.get(j["vc"])
            if vc_quota is not None and j["gpus"] > vc_quota:
                raise ValueError(
                    f"job {j['job_id']!r} requests {j['gpus']} GPUs but VC {j['vc']!r} quota is "
                    f"{vc_quota}; use oversized='cap' or 'drop' to allow jobs above their VC quota"
                )
    ejobs = [
        engine.Job(
            j["index"],
            j["submit_s"],
            j["gpus"],
            j["duration_s"],
            j["nodes"],
            tuple(j["dep_indices"]),
            j["priority"],
            j["vc"],
        )
        for j in norm
    ]

    _wait_admissions = (Admission.JAIN_FAIR_THR_RESIZE, "jain-fair-thr-resize")
    _count_penalty_admissions = (Admission.JAIN_FAIR_THR_RESIZE_COUNT_PENALTY, "jain-fair-thr-resize-count-penalty")
    _count_penalty_square_admissions = (
        Admission.JAIN_FAIR_THR_RESIZE_COUNT_PENALTY_SQUARE,
        "jain-fair-thr-resize-count-penalty-square",
    )
    _oom_floor_admissions = (Admission.JAIN_FAIR_OOM_RESIZE, "jain-fair-oom-resize")
    _count_penalty_oom_floor_admissions = (
        Admission.JAIN_FAIR_OOM_RESIZE_COUNT_PENALTY,
        "jain-fair-oom-resize-count-penalty",
    )
    _alpha_admissions = (Admission.ALPHA_FAIR_THR_RESIZE, "alpha-fair-thr-resize")
    _min_gpus_admissions = (Admission.MIN_GPUS, "min-gpus")
    _prefer_8_gpus_admissions = (Admission.PREFER_8_GPUS, "prefer-8-gpus")
    _hold_admissions = (
        Admission.JAIN_FAIR_HOLD,
        Admission.POLICY_JOB_HALT,
        Admission.POLICY_HALT,
        "jain-fair-hold",
        "job-halt",
        "halt",
    )
    _all_sizing_admissions = (
        *_wait_admissions,
        *_count_penalty_admissions,
        *_count_penalty_square_admissions,
        *_oom_floor_admissions,
        *_count_penalty_oom_floor_admissions,
        *_alpha_admissions,
        *_min_gpus_admissions,
        *_prefer_8_gpus_admissions,
        *_hold_admissions,
    )
    if admission_recommender_client is not None and admission not in _all_sizing_admissions:
        raise ValueError(
            f"admission_recommender_client needs admission='jain-fair-thr-resize' "
            f"(or 'jain-fair-thr-resize-count-penalty', "
            f"'jain-fair-thr-resize-count-penalty-square', 'jain-fair-oom-resize', "
            f"'jain-fair-oom-resize-count-penalty', "
            f"'alpha-fair-thr-resize', 'min-gpus', 'prefer-8-gpus', 'jain-fair-hold'), got {admission!r}"
        )
    if admission_recommender_client is None and admission in _all_sizing_admissions:
        # without the recommender the policy cannot check OOM, so it would size jobs by fairness alone
        raise ValueError(f"admission={admission!r} needs admission_recommender_client")
    # The admission policy does not know how the queue is ordered, so it gets only the trigger that fits it
    is_backfill = policy in (Policy.DISTRIBUTED_BACKFILL, Policy.CONSOLIDATED_BACKFILL)
    trigger_overtaken = admission_trigger_overtaken if is_backfill else None
    trigger_hol_blocked_jobs = None if is_backfill else admission_trigger_hol_blocked_jobs
    admission_policy: _admission.BaseAdmission | None = None
    if admission in _all_sizing_admissions:
        fair_gpu_class: type[_admission.ResizingPolicy]
        if admission in _count_penalty_admissions:
            fair_gpu_class = _admission.JainFairThrResizeCountPenalty
        elif admission in _count_penalty_square_admissions:
            fair_gpu_class = _admission.JainFairThrResizeCountPenaltySquare
        elif admission in _oom_floor_admissions:
            fair_gpu_class = _admission.JainFairOOMResize
        elif admission in _count_penalty_oom_floor_admissions:
            fair_gpu_class = _admission.JainFairOOMResizeCountPenalty
        elif admission in _alpha_admissions:
            fair_gpu_class = _admission.AlphaFairThrResize
        elif admission in _min_gpus_admissions:
            fair_gpu_class = _admission.MinGpusPolicy
        elif admission in _prefer_8_gpus_admissions:
            fair_gpu_class = _admission.Prefer8GpusPolicy
        elif admission in _hold_admissions:
            fair_gpu_class = _admission.JainFairHold
        else:
            fair_gpu_class = _admission.JainFairThrResize
        # Only the alpha-fair policies take this argument
        alpha_kwargs: dict[str, Any] = (
            {"ceiling_set_by": admission_alpha_ceiling_set_by}
            if issubclass(fair_gpu_class, _admission.AlphaFairThrResize)
            else {}
        )
        admission_policy = fair_gpu_class(
            base_threshold_s=admission_base_threshold_s,
            categories=_admission.Categories.from_mapping(admission_categories)
            if admission_categories is not None
            else None,
            recommender_client=admission_recommender_client,
            job_specs={j["index"]: j for j in norm},
            node_capacities=capacities if heterogeneous else ([node_gpus] * num_nodes),
            cluster_capacity_gpus=capacity,
            min_wait_share=admission_min_wait_share,
            max_growth_factor=admission_max_growth_factor,
            percentile=admission_percentile,
            trigger_overtaken=trigger_overtaken,
            trigger_hol_blocked_jobs=trigger_hol_blocked_jobs,
            allow_shrink=admission_prefer_8_gpus_allow_shrink
            if fair_gpu_class is _admission.Prefer8GpusPolicy
            else admission_allow_shrink,
            max_shrink_factor=admission_max_shrink_factor,
            compute_weights_for_original_sizes=admission_compute_weights_for_original_sizes,
            continuous=admission_policy_action_on == "continuous",
            default_gpu_model=admission_default_gpu_model,
            **alpha_kwargs,
        )
    else:  # no policy: a passive one that leaves every job unchanged and only records the Jain index
        admission_policy = _admission.Observe(
            base_threshold_s=admission_base_threshold_s,
            categories=_admission.Categories.from_mapping(admission_categories)
            if admission_categories is not None
            else None,
            min_wait_share=admission_min_wait_share,
            percentile=admission_percentile,
            trigger_overtaken=trigger_overtaken,
            trigger_hol_blocked_jobs=trigger_hol_blocked_jobs,
        )

    if enable_queue_snapshots:
        admission_policy.queue_snapshots = []
    if not record_jain_trace:
        admission_policy.jain_trace = None
    admission_policy.record_details = record_admission_details

    spread = placement == PlacementStrategy.SPREAD
    if policy == Policy.DISTRIBUTED_FCFS:
        placements = engine.run_fcfs(
            ejobs,
            num_nodes,
            node_gpus,
            oversized,
            vc_quotas=vc_quotas_int,
            vc_queues=vc_queues,
            admission=admission_policy,
        )
    elif policy == Policy.DISTRIBUTED_BACKFILL:
        placements = engine.run_backfill(
            ejobs,
            node_gpus,
            num_nodes,
            oversized,
            priorities=enable_priorities,
            vc_quotas=vc_quotas_int,
            vc_queues=vc_queues,
            admission=admission_policy,
        )
    elif policy == Policy.CONSOLIDATED_FCFS:
        placements = engine.run_fcfs_consolidated(
            ejobs,
            num_nodes,
            node_gpus,
            oversized,
            spread=spread,
            heterogeneous=heterogeneous,
            capacities=capacities,
            vc_quotas=vc_quotas_int,
            vc_queues=vc_queues,
            admission=admission_policy,
            vc_quota_changes=quota_changes,
            cluster_size=cluster_size,
        )
    else:  # consolidated-backfill
        placements = engine.run_backfill_consolidated(
            ejobs,
            node_gpus,
            num_nodes,
            oversized,
            spread=spread,
            priorities=enable_priorities,
            heterogeneous=heterogeneous,
            capacities=capacities,
            vc_quotas=vc_quotas_int,
            vc_queues=vc_queues,
            admission=admission_policy,
            vc_quota_changes=quota_changes,
            cluster_size=cluster_size,
        )

    placed = {p.idx: p for p in placements}
    resizes = admission_policy.resizes if isinstance(admission_policy, _admission.ResizingPolicy) else {}
    halts = admission_policy.halted_indices if isinstance(admission_policy, _admission.JainFairHold) else set()
    # Duration actually run: the admission policy may have rescaled it along with the GPU count.
    for job in norm:
        if job["index"] in resizes:
            job["duration_s"] = resizes[job["index"]].new_duration_s
    # end_s keyed by job index -- used to compute dependency-aware ready_s below.
    idx_to_end_s: dict[int, float] = {
        job["index"]: placed[job["index"]].start_s + job["duration_s"] for job in norm if job["index"] in placed
    }
    records: list[JobRecord] = []
    head_times: list[float] = []  # clamped head_of_queue_s, aligned with ``records``
    requested_nodes: list[int] = []  # job's requested node count (from input spec), aligned with ``records``
    record_vcs: list[str] = []  # job's VC, aligned with ``records`` (one queue per VC when vc_queues is set)
    for job in norm:
        placed_job = placed.get(job["index"])
        if placed_job is None:
            continue
        start_s = placed_job.start_s
        gpus = placed_job.gpus
        runtime_s = job["duration_s"]
        end_s = start_s + runtime_s
        # ready_s: the moment the job became schedulable -- submit time, or whenever its last
        # dependency finished, whichever is later. Time held by the halt admission policy is NOT excluded
        # (it counts in ``wait_s``).
        dep_ends = [idx_to_end_s[d] for d in job["dep_indices"] if d in idx_to_end_s]
        ready_s = max(job["submit_s"], *dep_ends) if dep_ends else job["submit_s"]
        power = job["power_w_per_gpu"] if job["power_w_per_gpu"] is not None else default_watts_per_gpu
        energy_kwh = None if power is None else power * gpus * runtime_s / WS_PER_KWH

        wait_s = start_s - ready_s
        total_wait_s = start_s - job["submit_s"]

        # time held by the halt admission policy that falls inside [ready_s, start_s] (0 when not halted);
        # ``queue_time_s`` is the wait with that hold removed.
        halted_at = (
            admission_policy.halted_at_s.get(job["index"])
            if isinstance(admission_policy, _admission.JainFairHold)
            else None
        )
        released_at = (
            admission_policy.released_at_s.get(job["index"])
            if isinstance(admission_policy, _admission.JainFairHold)
            else None
        )
        admission_time_s = (
            max(0.0, min(released_at, start_s) - max(halted_at, ready_s))
            if halted_at is not None and released_at is not None
            else 0.0
        )
        queue_time_s = wait_s - admission_time_s

        # head_of_queue_s: the engine records when this job first reached the head of the queue.
        # Clamp to [ready_s, start_s] so that jobs that arrive after last_start in FCFS are
        # not credited with negative wait_behind_jobs_s.
        head_of_queue_s = max(ready_s, min(placed_job.head_of_queue_s, start_s))

        # split admission_time_s by head_of_queue_s:
        # any admission halt duration before the job reaches the head of the queue is subtracted
        # from wait_behind_jobs_s, and any admission halt duration after the head is subtracted
        # from wait_gpus_s.
        if halted_at is not None and released_at is not None:
            halt_start = max(halted_at, ready_s)
            halt_end = min(released_at, start_s)
            admission_behind_s = max(0.0, min(halt_end, head_of_queue_s) - halt_start)
            admission_head_s = max(0.0, halt_end - max(halt_start, head_of_queue_s))
        else:
            admission_behind_s = 0.0
            admission_head_s = 0.0

        wait_behind_jobs_s = (head_of_queue_s - ready_s) - admission_behind_s
        wait_gpus_s = (start_s - head_of_queue_s) - admission_head_s

        # time held back by the VC quota, split by head_of_queue_s: the part before the head is a subset
        # of wait_behind_jobs_s, the part from the head on is a subset of wait_gpus_s (neither is
        # subtracted, so wait_behind_jobs_s + wait_gpus_s == queue_time_s). Clamp each part to the bucket it
        # belongs to, in case head_of_queue_s was clamped.
        fairshare_behind_s = max(0.0, min(placed_job.fairshare_behind_s, wait_behind_jobs_s))
        fairshare_head_s = max(0.0, min(placed_job.fairshare_head_s, wait_gpus_s))
        fairshare_delay_s = fairshare_behind_s + fairshare_head_s
        head_times.append(head_of_queue_s)
        requested_nodes.append(job["nodes"])
        record_vcs.append(job["vc"])

        resize = resizes.get(job["index"])
        orig_gpus = resize.orig_gpus if resize else gpus
        orig_duration_s = resize.orig_duration_s if resize and resize.orig_duration_s is not None else runtime_s
        categories = (
            admission_policy.categories if admission != Admission.NONE else None
        )  # none: passive policy, no categories

        records.append(
            JobRecord(
                job_id=job["job_id"],
                gpus=gpus,
                submit_s=job["submit_s"],
                start_s=start_s,
                end_s=end_s,
                wait_s=wait_s,
                total_wait_s=total_wait_s,
                queue_time_s=queue_time_s,
                admission_time_s=admission_time_s,
                wait_behind_jobs_s=wait_behind_jobs_s,
                wait_gpus_s=wait_gpus_s,
                fairshare_delay_s=fairshare_delay_s,
                fairshare_behind_s=fairshare_behind_s,
                fairshare_head_s=fairshare_head_s,
                runtime_s=runtime_s,
                turnaround_s=end_s - ready_s,
                energy_kwh=energy_kwh,
                nodes=placed_job.nodes,
                dependencies=tuple(job["dependencies"]),
                priority=job["priority"],
                vc=job["vc"],
                resized=resize is not None,
                resize_skipped=isinstance(admission_policy, _admission.ResizingPolicy)
                and job["index"] in admission_policy.resize_skipped,
                halted=job["index"] in halts,
                orig_gpus=orig_gpus,
                orig_duration_s=orig_duration_s,
                orig_nodes=job["nodes"],
                orig_category=categories.name(orig_gpus) if categories else "",
                category=categories.name(gpus) if categories else "",
                target_gpu=admission_policy.best_gpus.get(job["index"], 0)
                if isinstance(admission_policy, _admission.ResizingPolicy)
                else 0,
                target_nodes=admission_policy.best_nodes.get(job["index"], 0)
                if isinstance(admission_policy, _admission.ResizingPolicy)
                else 0,
                recommendation_used=isinstance(admission_policy, _admission.ResizingPolicy)
                and job["index"] in admission_policy.recommendation_used,
                recommendation_source=admission_policy.recommendation_source.get(job["index"], "none")
                if isinstance(admission_policy, _admission.ResizingPolicy)
                else "none",
                recommendation_skip_reason=admission_policy.recommendation_skip_reason.get(job["index"], "")
                if isinstance(admission_policy, _admission.ResizingPolicy)
                else "",
                recommendation_linear_estimate=admission_policy.recommendation_linear_estimates.get(job["index"])
                if isinstance(admission_policy, _admission.ResizingPolicy)
                else None,
                jain_index_before=admission_policy.jain_index_before.get(job["index"], 0.0)
                if isinstance(admission_policy, _admission.ResizingPolicy)
                else 0.0,
                jain_index=admission_policy.jain_index.get(job["index"], 0.0)
                if isinstance(admission_policy, _admission.ResizingPolicy)
                else 0.0,
                jain_weights=dict(admission_policy.jain_weights.get(job["index"], {}))
                if isinstance(admission_policy, _admission.ResizingPolicy)
                else {},
                queue_job_gpus=list(admission_policy.queue_job_gpus.get(job["index"], []))
                if isinstance(admission_policy, _admission.ResizingPolicy)
                else [],
                new_throughput=admission_policy.new_throughput.get(job["index"])
                if isinstance(admission_policy, _admission.ResizingPolicy)
                else None,
                min_gpus=getattr(admission_policy, "min_gpus", {}).get(job["index"]),
                min_gpus_unknown=isinstance(admission_policy, _admission.ResizingPolicy)
                and job["index"] in admission_policy.unknown_min_gpus,
                recommender_asked=isinstance(admission_policy, _admission.ResizingPolicy)
                and job["index"] in admission_policy.asked_jobs,
                alpha=dict(getattr(admission_policy, "alpha_details", {}).get(job["index"], {})),
                halted_at_s=admission_policy.halted_at_s.get(job["index"], 0.0)
                if isinstance(admission_policy, _admission.JainFairHold)
                else 0.0,
                released_at_s=admission_policy.released_at_s.get(job["index"], 0.0)
                if isinstance(admission_policy, _admission.JainFairHold)
                else 0.0,
                halted_by=admission_policy.halted_by.get(job["index"], "")
                if isinstance(admission_policy, _admission.JainFairHold)
                else "",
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
        [
            (r.submit_s, r.start_s, r.end_s, r.gpus, h, r.nodes, rn)
            for r, h, rn in zip(records, head_times, requested_nodes)
        ],
        cluster_size.largest * node_gpus if cluster_size is not None else capacity,
        queue_growth_window_m,
        capacities if heterogeneous else node_gpus,
        vcs=record_vcs if vc_quotas_int and vc_queues else None,  # per-VC queue measurements only with VC queues
        cluster_size=cluster_size,
    )
    records = [
        replace(
            r,
            queue_len=queue_len,
            queue_gpus=queue_gpus,
            queue_gpu_growth_rate=queue_gpu_growth_rate,
            gpu_deficit=gpu_deficit,
            gpu_fit_ratio=gpu_fit_ratio,
            gpu_fit_ratio_spread=gpu_fit_ratio_spread,
            queue_gputime=queue_gputime,
            queue_gputime_growth_rate=queue_gputime_growth_rate,
            queue_len_growth_rate=queue_len_growth_rate,
        )
        for r, (
            queue_len,
            queue_gpus,
            queue_gpu_growth_rate,
            gpu_deficit,
            gpu_fit_ratio,
            gpu_fit_ratio_spread,
            queue_gputime,
            queue_gputime_growth_rate,
            queue_len_growth_rate,
        ) in zip(records, contention)
    ]
    # --------------------------------------
    # << Contention Metrics
    # --------------------------------------
    dropped = [job["job_id"] for job in norm if job["index"] not in placed]
    # Why each dropped job never ran. With oversized="drop" the engine skips a job that cannot fit an
    # otherwise-empty cluster (same feasibility test as the engine). With oversized="cap" such a job is
    # clamped instead, so a later drop can only come from the VC quota: the (capped) request exceeds the
    # quota, ``vc_in_use + gpus <= quota`` can never hold and the job is never admitted.
    empty = list(capacities) if heterogeneous else [node_gpus] * num_nodes
    consolidated = policy in (Policy.CONSOLIDATED_FCFS, Policy.CONSOLIDATED_BACKFILL)
    drop_reasons: dict[Any, str] = {}
    last_quotas = dict(vc_quotas_int or {})  # with changing quotas, a job is only dropped when its VC closes for good
    last_quotas.update({change.vc: change.gpus for change in quota_changes})
    for job in norm:
        if job["index"] in placed:
            continue
        if consolidated:
            infeasible = engine.place_consolidated(empty, job["gpus"], max(1, int(job["nodes"])), node_gpus) is None
        else:
            infeasible = job["gpus"] > capacity
        quota = last_quotas.get(job["vc"])
        resize = resizes.get(job["index"])
        job_gpus = resize.new_gpus if resize else job["gpus"]  # a resized job is placed with its new size
        requested = min(job_gpus, capacity)  # what the engine actually tries to place after capping
        if infeasible and oversized == Oversized.DROP:
            drop_reasons[job["job_id"]] = (
                f"oversized: requests {job['gpus']} GPUs on {job['nodes']} node(s) "
                f"and cannot fit the cluster (capacity {capacity} GPUs)"
            )
        elif quota is not None and requested > quota:
            drop_reasons[job["job_id"]] = f"vc quota: requests {requested} GPUs but VC {job['vc']!r} quota is {quota}"
        else:
            drop_reasons[job["job_id"]] = "dropped: could not be scheduled"
    cluster, timeline = _summarise(records, capacity, cluster_size)
    all_nodes = num_nodes if cluster_size is None else cluster_size.largest
    nodes = _node_records(records, capacities if heterogeneous else [node_gpus] * all_nodes, cluster_size)
    jain_trace = (
        sorted(admission_policy.jain_trace or [], key=lambda point: point[0]) if admission_policy is not None else []
    )
    if jain_trace:
        cluster = replace(cluster, avg_jain_index=sum(point[3] for point in jain_trace) / len(jain_trace))
    elif admission_policy is not None and admission_policy.jain_sum.count:  # trace not kept
        cluster = replace(cluster, avg_jain_index=admission_policy.jain_sum.total / admission_policy.jain_sum.count)
    return ClusterSimResult(
        policy=policy,
        jobs=records,
        cluster=cluster,
        timeline=timeline,
        dropped=dropped,
        nodes=nodes,
        drop_reasons=drop_reasons,
        admission=admission,
        jain_trace=jain_trace,
        queue_snapshots=sorted(admission_policy.queue_snapshots or [], key=lambda s: s["time_s"]),
    )


def _validate_heterogeneous_jobs(jobs: list[dict[str, Any]]) -> None:
    """Every job on a heterogeneous cluster must state ``nodes``."""
    for j in jobs:
        if not j["nodes_given"]:
            raise ValueError(f"job {j['job_id']!r}: 'nodes' is required on a heterogeneous cluster")


def _node_records(
    records: list[JobRecord], capacities: Sequence[int], cluster_size: ClusterSizeSchedule | None = None
) -> list[NodeRecord]:
    """Per-node aggregates over the makespan window ``[min start, max end]``.

    Node energy is the per-job energy apportioned by GPU fraction (``energy_kwh x gpus_on_node /
    gpus``), so per-node energies sum to the cluster total and a job with unknown power contributes
    nothing (never a poisoned NaN). ``capacities[n]`` is node ``n``'s GPU count. The time that a node was not in the
    cluster (``cluster_size``) does not count.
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
    absent_s = cluster_size.absent_s(t0, t_end) if cluster_size is not None else [0.0] * num_nodes
    out: list[NodeRecord] = []
    for node_id in range(num_nodes):
        node_gpus = capacities[node_id]
        present_s = makespan_s - absent_s[node_id]
        peak, idle = _metrics.node_activity(intervals[node_id], t0, t_end)
        idle = max(0.0, idle - absent_s[node_id])
        util = busy_gpu_s[node_id] / (node_gpus * present_s) if node_gpus > 0 and present_s > 0 else 0.0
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


def _summarise(
    records: list[JobRecord], capacity_gpus: float, cluster_size: ClusterSizeSchedule | None = None
) -> tuple[ClusterMetrics, Timeline]:
    """Per-cluster metrics + the aligned GPUs-in-use / queue-depth timeline over the scheduled jobs.

    With ``cluster_size`` the capacity is the time-weighted average of the GPUs in the cluster over the makespan.
    """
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
    first_start_s, last_end_s = min(r.start_s for r in records), max(r.end_s for r in records)
    makespan_s = last_end_s - first_start_s
    if cluster_size is not None and makespan_s > 0:
        absent_s = sum(cluster_size.absent_s(first_start_s, last_end_s))
        capacity_gpus = cluster_size.node_gpus * (cluster_size.largest - absent_s / makespan_s)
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
        n_resized=sum(r.resized for r in records),
        n_resized_up=sum(r.resized and r.gpus > r.orig_gpus for r in records),
        n_resized_down=sum(r.resized and r.gpus < r.orig_gpus for r in records),
        n_resize_skipped=sum(r.resize_skipped for r in records),
        n_unknown_min_gpus=sum(r.min_gpus_unknown for r in records),
        n_recommender_asked=sum(r.recommender_asked for r in records),
        n_halted=sum(r.halted for r in records),
    )
    capacity_steps = [(0.0, int(capacity_gpus))]
    if cluster_size is not None:
        capacity_steps = [(time_s - t0, gpus) for time_s, gpus in cluster_size.gpus_over_time(t0, t0 + t_end)]
    timeline = Timeline(times_s=times, gpus_in_use=gpus_series, queue_depth=queue_series, capacity_steps=capacity_steps)
    return metrics, timeline
