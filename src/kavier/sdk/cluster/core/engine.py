"""Discrete-event cluster schedulers: strict FCFS / backfill, spread or consolidated placement.

Import-light (``heapq`` + ``math`` + the stdlib-only ``vocab`` enums): this is the simulation kernel,
so keep pandas/numpy and the spec library out of it. The *spread* kernels (:func:`run_fcfs`,
:func:`run_backfill`) are parity-checked against frozen reference schedulers by
``tests/test_cluster/test_schedule_parity.py`` — don't change their scheduling logic. The
*consolidated* kernels (:func:`run_fcfs_consolidated`, :func:`run_backfill_consolidated`) honour each
job's ``nodes`` request via :func:`place_consolidated` (gang placement: a ``gpus`` job asking for
``nodes`` replicas lands on exactly ``nodes`` distinct nodes, evenly split, never scattered wider).

Both kernels take a list of :class:`Job`\\ s and return one :class:`Placement` per scheduled job
(a job dropped for being oversized gets none). Times are in seconds; a started job runs to completion.
"""

from __future__ import annotations

import heapq
import math
from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import Any, NamedTuple, cast

from admission_policies import BaseAdmission, ClusterJob, JainFairHold, resized_nodes
from kavier.sdk.cluster.core.cluster_size_schedule import ClusterSizeSchedule
from kavier.sdk.cluster.core.vc_quota_schedule import VcQuotaChange, VcQuotaSchedule
from kavier.sdk.cluster.vocab import Oversized

# Tuning switch for ``Placement.fairshare_delay_s`` (see :class:`Placement`). Fair-share delay is the
# queueing that occurs when the job's virtual cluster has used up its GPU quota.
#   False (default) -- Level 2: if ``vc_in_use + job_gpus > quota``, count the time as fair-share delay,
#                    whether or not free GPUs exist. FCFS counts only at the head; backfill at any time.
#   True            -- Level 3 (strict): additionally require that the job would fit the free GPUs,
#                    i.e. the quota is the SOLE blocker; time the cluster is full anyway is not counted.
FAIRSHARE_SOLE_BLOCKER_ONLY = False

# Debug switch for the per-VC queues the backfill kernels keep between ticks (see :func:`_admit_backfill_per_vc`).
# When on, every tick compares them with a fresh split of the queue. It is off by default, since that costs a pass
# over the whole queue. The tests turn it on.
CHECK_KEPT_VC_QUEUES = False

_Row = tuple[Any, ...]  # a queue row, (idx, submit_s, gpus, duration_s) or (idx, submit_s, gpus, nodes, duration_s)


class Job(NamedTuple):
    """A schedulable job. ``gpus`` is the job's TOTAL GPU count. The ``nodes`` field is ignored by the
    spread kernels (:func:`run_fcfs`, :func:`run_backfill` place tight-pack) and honoured by the
    consolidated kernels (:func:`run_fcfs_consolidated`, :func:`run_backfill_consolidated`), which
    split ``gpus`` evenly over ``nodes`` (see :func:`place_consolidated`).
    ``vc`` is an optional virtual-cluster label used by the ``vc_quotas`` enforcement."""

    idx: int  # position in the caller's job list (not ``index`` — that shadows tuple.index)
    submit_s: float
    gpus: int
    duration_s: float
    nodes: int
    dependencies: tuple[int, ...] = ()
    priority: int = 0
    vc: str = ""


def job_schedulable(job: Job, completed: set[int]) -> bool:
    """Return True when all of job's dependency indices are in the completed set."""
    return all(dep in completed for dep in job.dependencies)


class _ScanFit:
    """What one tick's scan of the queue knows about placement, used to skip attempts that cannot succeed.

    During the scan jobs only start and none end, so the free GPUs only go down. A job that needs more GPUs than
    are free in total cannot be placed. A consolidated shape ``(gpus, nodes)`` that failed once fails again, since
    :func:`place_consolidated` finds a placement whenever one exists, and fewer free GPUs never make one exist.
    """

    __slots__ = ("free_total", "failed")

    def __init__(self, free_total: int) -> None:
        self.free_total = free_total  # free GPUs over all nodes; the kernel lowers it on every start
        self.failed: set[tuple[int, int]] = set()  # (gpus, nodes) whose consolidated placement failed this tick


class Placement(NamedTuple):
    """The scheduler's decision for one job: start time, GPU count, per-node assignment, and
    head-of-queue time.

    ``head_of_queue_s`` records the simulation time at which this job first became the head of the
    pending queue (i.e. no other pending job was ranked ahead of it under the policy's ordering):

    - **FCFS policies**: the head is the oldest pending job.  A job reaches the head at
      ``max(ready_s, last_start_before_this_job)`` — the moment all jobs that were submitted
      before it have themselves been started (FCFS is strictly serialised).  The job then waits
      at the head until enough GPUs free up.
    - **Backfill policies**: the pending queue is re-ranked every tick (by priority then
      submit_s, or just submit_s when priorities are disabled).  A job reaches the head the
      first tick it is ranked at position 0 among still-pending schedulable jobs.  If the job
      starts via backfill while other jobs are still ranked ahead of it, it never reached the
      head, so ``head_of_queue_s`` is set to ``start_s`` — making ``wait_gpus_s = 0`` and the
      entire wait charged to ``wait_behind_jobs_s``.

    Invariant: ``ready_s <= head_of_queue_s <= start_s`` (where ``ready_s`` is computed by the
    facade from ``submit_s`` and dependency end times).

    Fair-share delay is the time the job was held back because its VC had no quota left
    (``vc_in_use + gpus > quota``), accumulated over every such interval (0 when no quota is
    configured or the quota never held the job back). It is split in two by ``head_of_queue_s``,
    so the facade can remove each part from the wait bucket it fell in:

    - ``fairshare_behind_s``: quota time BEFORE ``head_of_queue_s`` (the job was still behind other
      jobs). Only backfill produces it; FCFS counts only at the head, so it is always 0 there.
    - ``fairshare_head_s``: quota time from ``head_of_queue_s`` on (``<= start_s - head_of_queue_s``).

    ``fairshare_delay_s`` is their sum. By default the cluster may also be out of GPUs during that
    time; with the module switch ``FAIRSHARE_SOLE_BLOCKER_ONLY = True`` only the time the job would
    have fit the free GPUs (quota is the **sole** blocker) is counted.
    """

    idx: int
    start_s: float
    gpus: int
    nodes: tuple[tuple[int, int], ...]  # ((node_id, gpus_on_node), ...); sum of gpus_on_node == gpus

    head_of_queue_s: float = 0.0  # see class docstring; defaults to 0.0 (overwritten by every kernel)
    fairshare_behind_s: float = 0.0  # VC-quota time before head_of_queue_s (see class docstring)
    fairshare_head_s: float = 0.0  # VC-quota time from head_of_queue_s on (see class docstring)

    @property
    def fairshare_delay_s(self) -> float:
        """Total VC-quota delay: ``fairshare_behind_s + fairshare_head_s``."""
        return self.fairshare_behind_s + self.fairshare_head_s


def place(free: list[int], gpus: int) -> list[tuple[int, int]] | None:
    """Tight-pack ``gpus`` GPUs, best-fit: fill the least-free node first ("8+2").

    ``free`` is the per-node free-GPU count. Fills the least-free node first (ties broken by lowest
    node id), allowing partial nodes, until ``gpus`` are placed — consolidating onto small gaps and
    keeping the roomiest nodes open. Returns the assignment as ``[(node_id, gpus_on_node), ...]``
    sorted by node id, or ``None`` if ``sum(free) < gpus`` (the job does not fit). ``gpus <= 0``
    returns ``[]``. Does not mutate ``free``.
    """
    if gpus <= 0:
        return []
    if sum(free) < gpus:
        return None
    remaining = gpus
    taken: dict[int, int] = {}
    for node_id in sorted(range(len(free)), key=lambda n: (free[n], n)):
        if remaining <= 0:
            break
        avail = free[node_id]
        if avail <= 0:
            continue
        take = avail if avail < remaining else remaining
        taken[node_id] = take
        remaining -= take
    return sorted(taken.items())


def place_consolidated(
    free: list[int],
    gpus: int,
    nodes: int,
    node_gpus: int,
    spread: bool = False,
) -> list[tuple[int, int]] | None:
    """Consolidated (gang) placement: put ``gpus`` GPUs on EXACTLY ``n_eff`` distinct nodes.

    Honours a job's ``nodes`` request so a ``gpus``/``nodes`` job is co-located on that many nodes
    and never scattered wider (the fix for the split-placement bug). ``free`` is the per-node
    free-GPU count; nodes may have different capacities (heterogeneous clusters), and every check
    below uses each node's own ``free`` value. The algorithm:

    1. ``n_eff = max(1, min(nodes, len(free)))`` — clamp the request to the nodes that exist.
    2. even-split ``gpus`` across ``n_eff`` nodes so the demands sum to EXACTLY ``gpus``
       (``base, rem = divmod(gpus, n_eff)``; the first ``rem`` nodes get one extra). For the
       divisible case every demand is ``gpus // nodes``.
    3. if any single node's share exceeds ``node_gpus`` the job cannot fit one replica per node →
       return ``None`` (infeasible; this is the oversized signal for the consolidated policies).
    4. assign each demand (largest first) to a DISTINCT node with ``free >= demand``. Node order
       depends on ``spread``: ``False`` (default) → tightest-fit (least-free node first, lowest id
       on ties) to keep roomy nodes open (bin-packing); ``True`` → most-free node first (lowest id
       on ties), mirroring the Kubernetes ``LeastAllocated`` scorer to spread load evenly.

    Returns ``[(node_id, gpus_on_node), ...]`` sorted by node id (summing to ``gpus``), ``[]`` for
    ``gpus <= 0``, or ``None`` if it does not fit right now. Does not mutate ``free``.
    """
    if gpus <= 0:  # nothing to place
        return []
    # Step 1: number of distinct nodes to use (at least 1, at most the nodes that exist)
    n_eff = max(1, min(nodes, len(free)))
    # Step 2: even split; the first ``rem`` nodes take one extra GPU so shares sum to exactly ``gpus``
    base, rem = divmod(gpus, n_eff)
    demands = [base + (1 if i < rem else 0) for i in range(n_eff)]
    # Step 3: the largest share must fit on a single node, otherwise the job is infeasible
    if max(demands) > node_gpus:
        return None
    # Step 4: candidate node order decides the packing strategy
    if spread:
        order = sorted(range(len(free)), key=lambda n: (-free[n], n))  # most-free first, id tiebreak
    else:
        order = sorted(range(len(free)), key=lambda n: (free[n], n))  # least-free first, id tiebreak
    # Step 5: greedily assign each share to one node. Example: free=[2, 8, 5, 8], gpus=10, nodes=2
    # -> demands=[5, 5]. Pack order is [0, 2, 1, 3] (least-free first): share 1 skips node 0
    # (2 < 5) and lands on node 2; share 2 skips node 0 and the used node 2, and lands on node 1.
    # Result: [(1, 5), (2, 5)]. With spread=True the order is [1, 3, 2, 0] -> [(1, 5), (3, 5)].
    used: set[int] = set()  # nodes already given a share (one share per distinct node)
    taken: dict[int, int] = {}  # node_id -> GPUs placed on it
    # ``free`` is never modified here, so ``order`` stays valid for every share; ``used`` is what
    # stops two shares of the same job from landing on the same node (the job must span exactly
    # ``n_eff`` distinct nodes).
    for demand in demands:  # already largest first: the first ``rem`` shares are base + 1
        chosen: int | None = None
        # first node in strategy order that is unused and has enough free GPUs for this share
        for node_id in order:
            if node_id not in used and free[node_id] >= demand:
                chosen = node_id
                break
        # Greedy, not backtracking: if any share finds no node, the whole job does not fit now
        if chosen is None:  # no fresh distinct node can hold this replica's share
            return None  # all-or-nothing (gang): nothing is reserved; caller's ``free`` is untouched
        used.add(chosen)  # this node can't take another share of the same job
        taken[chosen] = demand
    # Caller subtracts these amounts from ``free`` when it actually starts the job
    return sorted(taken.items())  # sorted by node id, as documented


def run_fcfs(
    jobs: list[Job],
    num_nodes: int,
    node_gpus: int,
    oversized: str = "cap",
    vc_quotas: dict[str, int] | None = None,
    vc_queues: bool = False,
    admission: BaseAdmission | None = None,
) -> list[Placement]:
    """Strict First-Come-First-Served timing on a flat pool of ``num_nodes * node_gpus`` GPUs.

    The timing (start/end of every job) is the frozen ``gen_exp2.py::schedule`` behaviour — jobs run
    in submission order and never start before the previous one (head-of-line blocking). Node IDs are
    assigned afterwards by :func:`_assign_nodes` (tight-pack), which never changes the timing.
    ``oversized="cap"`` clamps a job wanting more than the whole cluster; ``"drop"`` skips it.
    ``vc_quotas`` is an optional ``{vc: max_gpus}`` cap; a job is held until its VC's in-use GPU
    count plus its own request fits within the quota. With ``vc_queues=True`` (needs ``vc_quotas``)
    every VC has its own FCFS queue (no order across VCs): delegated to :func:`run_backfill` with
    ``fifo=True``. ``admission`` is an optional admission policy that may re-size each job's GPU count
    when it is submitted (see :func:`_admit_fcfs`).
    """
    if vc_quotas and vc_queues:
        return run_backfill(
            jobs,
            node_gpus,
            num_nodes,
            oversized,
            vc_quotas=vc_quotas,
            vc_queues=vc_queues,
            fifo=True,
            admission=admission,
        )
    capacity_gpus = num_nodes * node_gpus
    active: list[tuple[int, float, int, float]] = []
    job_by_idx = {job.idx: job for job in jobs}
    for job in jobs:
        gpus = job.gpus
        if gpus > capacity_gpus:
            if oversized == Oversized.DROP:
                continue
            gpus = capacity_gpus  # cap
        quota_gpus = _apply_vc_quota_oversize(job, gpus, vc_quotas, oversized)
        if quota_gpus is None:
            continue  # drop: larger than its VC quota
        gpus = quota_gpus
        job_by_idx[job.idx] = job._replace(gpus=gpus)  # VC charge/release must use the placed GPUs
        active.append((job.idx, job.submit_s, gpus, job.duration_s))
    if not active:
        return []

    order = sorted(active, key=lambda t: t[1])  # by submission time; stable => FIFO on ties
    running: list[tuple[float, int, int]] = []  # min-heap of (end_s, idx, gpus)
    free = capacity_gpus
    completed: set[int] = set()
    last_start = order[0][1]
    scheduled: list[tuple[int, float, int, float]] = []  # (idx, start, gpus, duration)
    vc_in_use: dict[str, int] = {}  # vc -> GPUs currently running
    admitted_log: list[_AdmittedJob] = []  # admission only

    head_times: dict[int, float] = {}  # idx -> head_of_queue_s
    fairshare_heads: dict[int, float] = {}  # idx -> accumulated fairshare_head_s (FCFS: always at the head)

    # --------------------------------------
    # Scheduling loop (distributed-fcfs)
    # --------------------------------------

    def feasible_for(row: _Row) -> Callable[[int], bool]:
        return _distributed_feasible(capacity_gpus, job_by_idx[row[0]], vc_quotas)

    for row, ready in _admit_fcfs_halt(admission, order, admitted_log, feasible_for):
        index, submit, gpus, duration = row
        if admission is not None:
            gpus, duration = _admit_fcfs(
                admission,
                admitted_log,
                ready,
                index,
                gpus,
                duration,
                feasible_for(row),
                _quota_of(job_by_idx[index], vc_quotas),
            )
            job_by_idx[index] = job_by_idx[index]._replace(gpus=gpus, duration_s=duration)
        start = max(ready, last_start)  # FCFS: never start before the previous job
        # release all jobs that finish by `start`
        while running and running[0][0] <= start:
            end_s, finished_idx, freed = heapq.heappop(running)
            free += freed
            completed.add(finished_idx)
            _vc_release(vc_quotas, vc_in_use, job_by_idx[finished_idx])

        # Record head-of-queue time: this job is now at the head (no job submitted before it is
        # still pending — FCFS has already started every earlier job). Any further waiting from
        # this point is for GPU resources, VC quota, or dependency satisfaction.
        head_times[index] = start

        job_vc, quota = _job_vc_and_quota(job_by_idx[index], vc_quotas, capacity_gpus)
        fairshare_heads[index] = 0.0
        # wait for resources, VC quota, AND dependency satisfaction
        while (
            free < gpus
            or (vc_quotas and vc_in_use.get(job_vc, 0) + gpus > quota)
            or not job_schedulable(job_by_idx[index], completed)
        ):
            # Next completion event: ``end_s`` is the finish time of an already-RUNNING job (not of
            # this waiting job, which has no end yet); the min-heap yields the earliest one. ``start``
            # is this job's candidate start time and is only final once the loop exits.
            end_s, finished_idx, freed = heapq.heappop(running)
            # ``end_s >= start`` always holds (jobs finished by ``start`` were already released and
            # the heap pops in non-decreasing order), so ``end_s`` is the next candidate start time.
            # The state (free GPUs, VC usage) is constant over [start, end_s]. The job is at the head
            # for the whole wait, so if its dependencies are met but its VC has no quota left, charge
            # the interval as fair-share delay. In strict mode (FAIRSHARE_SOLE_BLOCKER_ONLY) the job
            # must also have enough free GPUs, i.e. the quota is the sole blocker.
            if (
                vc_quotas
                and job_vc in vc_quotas  # uncapped VCs have no quota to be held back by
                and (free >= gpus or not FAIRSHARE_SOLE_BLOCKER_ONLY)
                and vc_in_use.get(job_vc, 0) + gpus > quota
                and job_schedulable(job_by_idx[index], completed)
            ):
                fairshare_heads[index] += end_s - start
            start = max(start, end_s)
            free += freed
            completed.add(finished_idx)
            _vc_release(vc_quotas, vc_in_use, job_by_idx[finished_idx])
        free -= gpus
        _vc_charge(vc_quotas, vc_in_use, job_vc, gpus)
        heapq.heappush(running, (start + duration, index, gpus))
        scheduled.append((index, start, gpus, duration))
        admitted_log.append(
            _AdmittedJob(start, start + duration, ClusterJob(index, gpus, job_by_idx[index].vc, submit))
        )
        last_start = start

    assignments = _assign_nodes(scheduled, num_nodes, node_gpus)
    return [
        Placement(idx, start, gpus, assignments[idx], head_times[idx], 0.0, fairshare_heads[idx])
        for idx, start, gpus, _ in scheduled
    ]


def _assign_nodes(
    scheduled: list[tuple[int, float, int, float]], num_nodes: int, node_gpus: int
) -> dict[int, tuple[tuple[int, int], ...]]:
    """Post-hoc node placement for an already-timed schedule (used by FCFS).

    Replays ``scheduled`` (``(idx, start, gpus, duration)``, in scheduling order) on an empty
    ``num_nodes x node_gpus`` datacenter, tight-packing each job with :func:`place`. The schedule never uses more
    than ``num_nodes*node_gpus`` GPUs at once, and tight-pack can split a job across any nodes, so every job fits.
    """
    free = [node_gpus] * num_nodes
    running: list[tuple[float, tuple[tuple[int, int], ...]]] = []  # (end_s, node_assignment)
    assignments: dict[int, tuple[tuple[int, int], ...]] = {}
    # Sort by start time only (instead of the previous start time, then trace order), so that jobs with the same
    # start keep their scheduling order (the sort is stable). This matters for 0-second jobs: the next job may start
    # at the same time, on the GPUs they just freed.
    for idx, start, gpus, duration in sorted(scheduled, key=lambda s: s[1]):
        while running and running[0][0] <= start:
            _, freed = heapq.heappop(running)
            for node_id, count in freed:
                free[node_id] += count
        assigned = place(free, gpus)
        if assigned is None:  # pragma: no cover - flat-pool feasibility guarantees a fit
            raise RuntimeError(f"node placement infeasible for job {idx}")
        for node_id, count in assigned:
            free[node_id] -= count
        nodes = tuple(assigned)
        heapq.heappush(running, (start + duration, nodes))
        assignments[idx] = nodes
    return assignments


def run_backfill(
    jobs: list[Job],
    node_gpus: int,
    num_nodes: int,
    oversized: str = "cap",
    priorities: bool = False,
    vc_quotas: dict[str, int] | None = None,
    vc_queues: bool = False,
    fifo: bool = False,
    admission: BaseAdmission | None = None,
) -> list[Placement]:
    """Best-effort FIFO with aggressive backfill on a ``num_nodes x node_gpus`` cluster.

    Jobs are considered in submission order every tick; any queued job that fits (tight-pack,
    ``sum(free) >= gpus``) starts now, so a small later job backfills past a larger blocked one. Node
    IDs are assigned intrinsically by :func:`place`. A job wanting more than the whole cluster is
    capped to the total (``oversized="cap"``) or skipped (``"drop"``). The per-job ``nodes`` request
    field is ignored — placement is automatic. When ``priorities=True`` the pending queue is re-sorted
    before each tick by ``(-priority, submit_s)`` so higher-priority jobs are admitted first.
    ``vc_quotas`` is an optional ``{vc: max_gpus}`` cap; a job whose VC is already at or over quota
    is skipped until enough VC GPUs free up. With ``vc_queues=True`` (needs ``vc_quotas``) every VC
    has its own queue (own order, own head of queue); queues only compete for the shared GPUs.
    ``fifo=True`` makes each queue strict (a job never starts before the one ahead of it in its VC);
    :func:`run_fcfs` uses it with ``vc_queues``. ``admission`` is an optional admission policy that may
    re-size each job's GPU count when it arrives (see :func:`_admit_backfill`).
    """
    per_vc = bool(vc_quotas and vc_queues)  # one queue per VC
    total = node_gpus * num_nodes
    prepared: list[tuple[int, float, int, float]] = []  # (idx, submit, gpus, duration)
    job_by_idx = {job.idx: job for job in jobs}
    for job in jobs:
        gpus = job.gpus
        if gpus > total:
            if oversized == Oversized.DROP:
                continue
            gpus = total  # cap
        quota_gpus = _apply_vc_quota_oversize(job, gpus, vc_quotas, oversized)
        if quota_gpus is None:
            continue  # drop: larger than its VC quota
        gpus = quota_gpus
        job_by_idx[job.idx] = job._replace(gpus=gpus)  # VC charge/release must use the placed GPUs
        prepared.append((job.idx, job.submit_s, gpus, job.duration_s))
    if not prepared:
        return []

    arrivals = sorted(prepared, key=lambda t: t[1])  # by submission time; stable => FIFO on ties
    n = len(arrivals)
    pending: list[tuple[int, float, int, float]] = []
    running: list[tuple[float, int, tuple[tuple[int, int], ...]]] = []  # min-heap of (end_s, idx, node_assignment)
    free = [node_gpus] * num_nodes
    completed: set[int] = set()
    next_arrival = 0
    done: dict[int, Placement] = {}
    vc_in_use: dict[str, int] = {}  # vc -> GPUs currently running

    head_times: dict[int, float] = {}  # idx -> first tick ranked at the head of queue
    fairshare_behind: dict[int, float] = {}  # idx -> accumulated fairshare_behind_s
    fairshare_heads: dict[int, float] = {}  # idx -> accumulated fairshare_head_s
    overtaken: dict[int, int] = {}  # idx -> newer jobs that started while it waited
    # One admission policy per VC when every VC has its own queue (see _admit_backfill_per_vc)
    vc_policies: dict[str, BaseAdmission] = {}
    if admission is not None and per_vc:
        admission.queue_policies = vc_policies
    queue_of = (lambda row: job_by_idx[row[0]].vc) if per_vc else None
    # The queued rows of each VC in queue order, kept in step with ``pending`` so the per-VC admission does not split
    # the whole queue on every tick. Re-sorting by priority reorders ``pending``, so then it is split every tick.
    queued_by_vc: dict[str, list[_Row]] | None = {} if per_vc and admission is not None and not priorities else None

    time = arrivals[0][1]
    # --------------------------------------
    # Scheduling loop (distributed-backfill)
    # --------------------------------------
    while len(done) < n:
        first_new = len(pending)
        while next_arrival < n and arrivals[next_arrival][1] <= time:
            pending.append(arrivals[next_arrival])
            next_arrival += 1
        while running and running[0][0] <= time:
            _, finished_idx, freed = heapq.heappop(running)
            for node_id, count in freed:
                free[node_id] += count
            completed.add(finished_idx)
            _vc_release(vc_quotas, vc_in_use, job_by_idx[finished_idx])
            if admission is not None:
                admission.job_finished(job_by_idx[finished_idx].duration_s)
        if admission is not None:
            feasible_for = lambda row: _distributed_feasible(total, job_by_idx[row[0]], vc_quotas)  # noqa: E731
            if per_vc:
                _admit_backfill_per_vc(
                    admission,
                    vc_policies,
                    pending,
                    first_new,
                    running,
                    time,
                    job_by_idx,
                    feasible_for,
                    vc_quotas,
                    consolidated=False,
                    overtaken=overtaken,
                    queued_by_vc=queued_by_vc,
                )
            else:
                first_new = _admit_backfill_halt(
                    admission, pending, first_new, time, job_by_idx, feasible_for, overtaken
                )
                _admit_backfill(
                    admission,
                    pending,
                    first_new,
                    running,
                    time,
                    job_by_idx,
                    feasible_for,
                    vc_quotas,
                    consolidated=False,
                    overtaken=overtaken,
                )
        if priorities:
            pending.sort(key=lambda t: (-job_by_idx[t[0]].priority, job_by_idx[t[0]].submit_s))
        admitted: list[int] = []
        quota_blocked: list[tuple[int, int]] = []  # (idx, gpus) of jobs whose attempt this tick failed on the VC quota

        # Record head-of-queue: find the first schedulable job in sorted order; it is the head
        # this tick. Only record the time if it hasn't been set yet (we want the *first* tick it
        # reached the head, not the most recent).
        _mark_heads(pending, job_by_idx, completed, head_times, time, per_vc, fifo, queued_by_vc)

        blocked_vcs: set[str] = set()  # fifo: VCs whose queue is blocked by an earlier job this tick
        scan = _ScanFit(sum(free))
        for queue_pos, (index, _submit, gpus, duration) in enumerate(pending):
            if fifo and job_by_idx[index].vc in blocked_vcs:
                continue
            if not job_schedulable(job_by_idx[index], completed):
                if fifo:
                    blocked_vcs.add(job_by_idx[index].vc)
                continue
            job_vc, quota = _job_vc_and_quota(job_by_idx[index], vc_quotas, total)
            # Skip (don't block the queue) a job whose VC quota or node capacity can't take it now
            assigned = _try_place_within_quota(free, gpus, vc_quotas, vc_in_use, job_vc, quota, scan)
            if assigned is None:
                # Fair-share: charged only when this attempt was blocked by the VC quota. Uncapped VCs
                # have no quota to be held back by.
                if vc_quotas and job_vc in vc_quotas and vc_in_use.get(job_vc, 0) + gpus > quota:
                    quota_blocked.append((index, gpus))
                if fifo:
                    blocked_vcs.add(job_vc)
                continue
            for node_id, count in assigned:
                free[node_id] -= count
            scan.free_total -= gpus
            _vc_charge(vc_quotas, vc_in_use, job_vc, gpus)
            nodes = tuple(assigned)
            heapq.heappush(running, (time + duration, index, nodes))
            # If this job never reached the head (backfilled past others), charge all wait to
            # wait_behind_jobs_s by setting head_of_queue_s = start_s.
            hoq = head_times.get(index, time)
            done[index] = Placement(
                index, time, gpus, nodes, hoq, fairshare_behind.get(index, 0.0), fairshare_heads.get(index, 0.0)
            )
            admitted.append(queue_pos)
        # A strict queue (fifo) never starts a job ahead of an older one of its VC, so there is nothing to count.
        if not fifo:
            _count_overtaken(overtaken, pending, admitted, queue_of)
        if queued_by_vc is not None and admitted:
            _drop_started(queued_by_vc, pending, admitted, job_by_idx)
        for queue_pos in reversed(admitted):
            pending.pop(queue_pos)

        # After removing admitted jobs, the first schedulable job remaining becomes the new head
        # at this same tick time (it had no one ahead of it once the admitted jobs departed).
        _mark_heads(pending, job_by_idx, completed, head_times, time, per_vc, fifo, queued_by_vc)

        candidates: list[float] = []
        if next_arrival < n:
            candidates.append(arrivals[next_arrival][1])
        if running:
            candidates.append(running[0][0])
        if not candidates:
            break
        next_time = max(time, min(candidates))
        # Backfill counts fair-share delay at ANY time, for every job whose placement attempt this tick
        # was blocked by its VC quota (``quota_blocked``; not only the head, since a backfilled job may
        # never reach the head). The state is constant over [time, next_time], so charge the whole
        # interval. In strict mode (FAIRSHARE_SOLE_BLOCKER_ONLY) the job must also fit the free GPUs
        # left AFTER this tick's admissions, i.e. the quota alone held it back. head_times is only ever
        # set at a tick time <= ``time``, so a job already in it is past its head_of_queue_s for the
        # whole interval (fairshare_head_s); otherwise it is still behind other jobs
        # (fairshare_behind_s).
        interval_s = next_time - time
        for q_index, q_gpus in quota_blocked:
            if FAIRSHARE_SOLE_BLOCKER_ONLY and place(free, q_gpus) is None:
                continue
            if q_index in head_times:  # already at the head during this interval
                fairshare_heads[q_index] = fairshare_heads.get(q_index, 0.0) + interval_s
            else:  # still behind other jobs
                fairshare_behind[q_index] = fairshare_behind.get(q_index, 0.0) + interval_s
        time = next_time
    return [done[i] for i in sorted(done)]


def _quota_of(job: Job, vc_quotas: dict[str, int] | None) -> int | None:
    """The GPU quota of the VC of ``job``, None when it has none."""
    return vc_quotas.get(job.vc) if vc_quotas else None


def _within_quota(job: Job, gpus: int, vc_quotas: dict[str, int] | None) -> bool:
    """True if a ``gpus``-GPU version of ``job`` fits its VC's quota (VCs without a quota are uncapped)."""
    quota = _quota_of(job, vc_quotas)
    return quota is None or gpus <= quota


def _distributed_feasible(capacity_gpus: int, job: Job, vc_quotas: dict[str, int] | None) -> Callable[[int], bool]:
    """Predicate: can a ``g``-GPU version of ``job`` fit the cluster (``capacity_gpus``) and its VC quota?"""
    return lambda g: g <= capacity_gpus and _within_quota(job, g, vc_quotas)


def _consolidated_feasible(
    empty: Sequence[int], nodes: int, node_gpus: int, job: Job, vc_quotas: dict[str, int] | None
) -> Callable[[int], bool]:
    """Predicate: can a ``g``-GPU version of ``job`` ever be placed consolidated on the otherwise-empty
    cluster ``empty`` and fit its VC quota? A resized job gets more nodes when its GPUs need them
    (:func:`resized_nodes`), so ``g`` is split over that node count, not over the ``nodes`` it asked for."""
    return lambda g: (
        _within_quota(job, g, vc_quotas)
        and place_consolidated(list(empty), g, resized_nodes(nodes, g, empty), node_gpus) is not None
    )


class _AdmittedJob(NamedTuple):
    """A job an FCFS kernel already scheduled. It is pending until ``start_s`` and running until ``end_s``."""

    start_s: float
    end_s: float
    job: ClusterJob


def _gpu_model(admission: BaseAdmission, idx: int) -> str | None:
    """The GPU model of job ``idx`` in the trace, for the policy. None when the trace has none."""
    job_specs = getattr(admission, "job_specs", {})  # ``Observe`` has none
    metadata = job_specs.get(idx, {}).get("metadata") or {}
    return metadata.get("resources.gpu_model") or None


def _admit_fcfs(
    admission: BaseAdmission,
    log: list[_AdmittedJob],
    submit: float,
    index: int,
    gpus: int,
    duration: float,
    feasible: Callable[[int], bool],
    quota_gpus: int | None,
) -> tuple[int, float]:
    """Admission for an FCFS kernel: the ``(gpus, duration)`` job ``index`` should get when submitted at ``submit``.

    FCFS processes jobs in submission order and fixes each start time before moving on, so when job
    ``index`` is reached every earlier job's start is known and the cluster state at ``submit`` can be
    rebuilt exactly. ``log`` holds the jobs scheduled so far: those that start after ``submit`` are
    pending, those running at ``submit`` are in use. Entries finished by
    ``submit`` are reported to the policy and dropped (submissions arrive in non-decreasing order, so they never
    matter again).
    """
    for entry in log:
        if entry.end_s <= submit:
            admission.job_finished(entry.end_s - entry.start_s)
    log[:] = [entry for entry in log if entry.end_s > submit]
    pending = [entry.job for entry in log if entry.start_s > submit]
    running = [entry.job for entry in log if entry.start_s <= submit]
    gpu_model = _gpu_model(admission, index)
    policy: Any = admission  # each policy defines its own ``admit``, the base class has none
    new_gpus, new_duration = policy.admit(
        submit, index, gpus, duration, pending, running, feasible, quota_gpus, gpu_model
    )
    admission.record_fairness(submit, index, new_gpus, [job.gpus for job in pending], gpus)
    return new_gpus, new_duration


def _admit_halt(
    admission: JainFairHold,
    now: float,
    queued: Sequence[ClusterJob],
    arrivals: Sequence[_Row],
    feasible_for: Callable[[_Row], Callable[[int], bool]],
) -> tuple[list[_Row], list[_Row]]:
    """Halt-policy step shared by the FCFS and backfill kernels: returns ``(released, admitted)`` rows.

    The policy is refreshed at ``now`` on ``queued`` (the jobs already waiting, before ``arrivals``). While its
    action is off, the halted jobs are
    ``released`` (they re-enter the queue ahead of ``arrivals``); while it is on, the ``arrivals`` it rejects
    are held back (halted) and the rest are ``admitted``. Rows are ``(idx, submit, gpus, ...)``. ``feasible_for``
    gives the sizes a row can have, so no job is held for a size that can never run.
    """
    admission.check_contention(now, queued)
    released = admission.release_halted(now)
    admitted = []
    for row in arrivals:
        gpu_model = _gpu_model(admission, row[0])
        if admission.should_halt(row[0], row[2], queued, gpu_model, feasible_for(row)):
            admission.halt(row, now)
        else:
            admitted.append(row)
    return released, admitted


def _admit_fcfs_halt(
    admission: BaseAdmission | None,
    order: Sequence[_Row],
    log: list[_AdmittedJob],
    feasible_for: Callable[[_Row], Callable[[int], bool]],
) -> Iterator[tuple[_Row, float]]:
    """Halt-policy step for an FCFS kernel: yield ``(row, ready_s)`` for each job in the order it is processed.

    ``ready_s`` is when the job enters the queue: its submit time, or later if it was halted. For a policy
    without ``should_halt`` this is just ``(row, submit)``. Each arrival goes through :func:`_admit_halt`
    on the queue rebuilt from ``log`` (see :func:`_admit_fcfs`). Jobs still held after the last arrival are
    released at the first later event (a job start or end) at which the policy is off. This is a generator:
    the caller must append each yielded job to ``log`` before requesting the next one.
    """
    if not hasattr(admission, "should_halt"):
        for row in order:
            yield row, row[1]
        return
    hold = cast(JainFairHold, admission)

    def pending_at(now: float) -> list[ClusterJob]:
        return [entry.job for entry in log if entry.start_s > now]

    for row in order:
        now = row[1]
        released, admitted = _admit_halt(hold, now, pending_at(now), [row], feasible_for)
        for job in released + admitted:
            yield job, now
    now = order[-1][1] if order else 0.0
    while hold.halted_queue:
        events = [t for entry in log for t in (entry.start_s, entry.end_s) if t > now]
        now = min(events) if events else now  # nothing pending: a refresh at ``now`` switches the policy off
        released, _ = _admit_halt(hold, now, pending_at(now), [], feasible_for)
        for job in released:
            yield job, now


def _queued_job(row: _Row, job_by_idx: Mapping[int, Job], overtaken: Mapping[int, int]) -> ClusterJob:
    """The queue row of a backfill kernel as the policies get it."""
    idx, submit_s, gpus = row[:3]
    return ClusterJob(idx, gpus, job_by_idx[idx].vc, submit_s, overtaken.get(idx, 0))


def _admit_backfill_halt(
    admission: BaseAdmission,
    pending: list[_Row],
    first_new: int,
    time: float,
    job_by_idx: Mapping[int, Job],
    feasible_for: Callable[[_Row], Callable[[int], bool]],
    overtaken: Mapping[int, int] | None = None,
) -> int:
    """Halt-policy step for a backfill kernel; returns the (possibly shifted) ``first_new``. No-op for other policies.

    Runs :func:`_admit_halt` on the queue as it was before this tick's arrivals (``pending_without_new_arrivals``):
    released jobs re-enter ahead of the ``arrivals`` and rejected arrivals are removed.
    """
    if not hasattr(admission, "should_halt"):
        return first_new
    pending_without_new_arrivals = pending[:first_new]
    arrivals = pending[first_new:]
    overtaken = overtaken or {}
    queued = [_queued_job(row, job_by_idx, overtaken) for row in pending_without_new_arrivals]
    hold = cast(JainFairHold, admission)
    released, admitted = _admit_halt(hold, time, queued, arrivals, feasible_for)
    pending[first_new:] = released + admitted
    for pos in range(first_new, first_new + len(released)):  # released jobs enter the queue now (they skip ``admit``)
        admission.record_fairness(time, pending[pos][0], pending[pos][2], [row[2] for row in pending[:pos]])
    return first_new + len(released)


def _count_overtaken(
    counts: dict[int, int],
    pending: Sequence[_Row],
    admitted: Sequence[int],
    queue_of: Callable[[_Row], str] | None = None,
) -> None:
    """Backfill bookkeeping: each job that stays queued gains 1 for every job behind it admitted this tick.

    ``admitted`` holds the positions in ``pending`` (before the admitted rows are removed) of the jobs started.
    With ``queue_of`` (one queue per VC) only jobs of the same queue count: a job of another VC starting is
    not an overtake, since the two never were in the same queue.
    """
    started_behind: dict[str | None, int] = {}
    admitted_positions = set(admitted)
    for pos in range(len(pending) - 1, -1, -1):
        queue = queue_of(pending[pos]) if queue_of else None
        if pos in admitted_positions:
            started_behind[queue] = started_behind.get(queue, 0) + 1
        elif started_behind.get(queue):
            counts[pending[pos][0]] = counts.get(pending[pos][0], 0) + started_behind[queue]


def _admit_backfill(
    admission: BaseAdmission,
    pending: list[_Row],
    first_new: int,
    running: Sequence[tuple[float, int, tuple[tuple[int, int], ...]]],
    time: float,
    job_by_idx: dict[int, Job],
    feasible_for: Callable[[_Row], Callable[[int], bool]],
    vc_quotas: dict[str, int] | None,
    consolidated: bool,
    empty: Sequence[int] = (),
    overtaken: Mapping[int, int] | None = None,
) -> None:
    """Admission for a backfill kernel: re-size the jobs that arrived this tick (``pending[first_new:]``).

    Each new job is judged against the jobs queued ahead of it (``pending[:pos]``, including earlier
    arrivals of this tick, already re-sized) and the running jobs. Rows are ``(idx, submit, gpus,
    duration)`` or, when ``consolidated``, ``(idx, submit, gpus, nodes, duration)``. A re-sized job gets
    its row (GPUs and duration) and ``job_by_idx`` entry (used for VC charge/release) updated; its
    ``nodes`` request is narrowed to at most its new GPU count, and widened so each node's share fits
    (see :func:`resized_nodes`; ``empty``, the per-node capacities, is only needed when ``consolidated``).
    ``overtaken`` maps a job idx to the newer jobs that started ahead of it (0 when missing).
    """
    if first_new == len(pending):
        return
    overtaken = overtaken or {}
    # Built once, since the queue only gains the arrivals below while they are admitted
    queued = [_queued_job(row, job_by_idx, overtaken) for row in pending[:first_new]]
    in_use = [ClusterJob(idx, job_by_idx[idx].gpus, job_by_idx[idx].vc) for _, idx, _ in running]
    for pos in range(first_new, len(pending)):
        row = pending[pos]
        gpus, duration = row[2], row[-1]
        quota_gpus = _quota_of(job_by_idx[row[0]], vc_quotas)
        gpu_model = _gpu_model(admission, row[0])
        policy: Any = admission  # each policy defines its own ``admit``, the base class has none
        new_gpus, new_duration = policy.admit(
            time, row[0], gpus, duration, queued, in_use, feasible_for(row), quota_gpus, gpu_model
        )
        admission.record_fairness(time, row[0], new_gpus, [job.gpus for job in queued], gpus)
        if new_gpus != gpus:
            job_by_idx[row[0]] = job_by_idx[row[0]]._replace(gpus=new_gpus, duration_s=new_duration)
            row = row[:2] + (new_gpus,) + row[3:-1] + (new_duration,)
            if consolidated:
                row = row[:3] + (admission.nodes_after_admit(row[0], row[3], new_gpus, empty),) + row[4:]
            pending[pos] = row
        queued.append(_queued_job(row, job_by_idx, overtaken))


def _admit_backfill_per_vc(
    admission: BaseAdmission,
    policies: dict[str, BaseAdmission],
    pending: list[_Row],
    first_new: int,
    running: Sequence[tuple[float, int, tuple[tuple[int, int], ...]]],
    time: float,
    job_by_idx: dict[int, Job],
    feasible_for: Callable[[_Row], Callable[[int], bool]],
    vc_quotas: dict[str, int] | None,
    consolidated: bool,
    empty: Sequence[int] = (),
    overtaken: Mapping[int, int] | None = None,
    queued_by_vc: dict[str, list[_Row]] | None = None,
) -> None:
    """Admission with one queue per VC (``vc_queues``): every VC runs its own policy on its own jobs.

    ``policies`` maps each VC to its policy (created from ``admission`` with :meth:`BaseAdmission.for_queue`
    the first time the VC is seen). For every VC, the halt step (:func:`_admit_backfill_halt`) and the
    re-sizing (:func:`_admit_backfill`) see only that VC's queued jobs, arrivals and running jobs, so its
    starvation check, weights and halted queue are its own. ``pending`` is rebuilt in place in the same
    layout as the single-queue path: the jobs already queued (unchanged order), then the released jobs of
    every VC (by submit time), then the admitted arrivals (in arrival order, re-sized).

    Only the VCs with arrivals or held jobs are processed. For any other VC both steps change nothing. There
    are no new rows to re-size and no held jobs to release. The halt step would still refresh the policy's
    weights and switch, but every reader (``admit`` and the halt step) refreshes them first, so skipping is
    safe. On most ticks no VC is left, and the queue is not even split.

    ``queued_by_vc`` holds the kernel's per-VC queues (each VC's rows of ``pending[:first_new]``, in queue
    order). They are read instead of splitting the queue, and the rows added to ``pending`` here are added to
    them too. The kernel removes the rows of the jobs it starts. Without it the queue is split on each call.
    """
    arrivals = pending[first_new:]
    arrivals_by_vc: dict[str, list[_Row]] = {}
    for row in arrivals:
        arrivals_by_vc.setdefault(job_by_idx[row[0]].vc, []).append(row)
    if queued_by_vc is not None and CHECK_KEPT_VC_QUEUES:
        _check_kept_vc_queues(queued_by_vc, pending[:first_new], job_by_idx)
    holding = {vc for vc, policy in policies.items() if getattr(policy, "halted_queue", None)}
    vcs = sorted(arrivals_by_vc.keys() | holding)
    if not vcs:
        return
    kept = queued_by_vc is not None
    if queued_by_vc is None:
        # Split the rows by VC in one pass (order kept). Filtering the whole queue once per VC made every tick
        # cost VCs x queue length, the main cost of runs with long queues.
        queued_by_vc = {vc: [] for vc in vcs}
        for row in pending[:first_new]:
            rows = queued_by_vc.get(job_by_idx[row[0]].vc)
            if rows is not None:
                rows.append(row)
    running_by_vc: dict[str, list[tuple[float, int, tuple[tuple[int, int], ...]]]] = {vc: [] for vc in vcs}
    for entry in running:
        entries = running_by_vc.get(job_by_idx[entry[1]].vc)
        if entries is not None:
            entries.append(entry)
    released_all: list[_Row] = []
    admitted_by_idx: dict[int, _Row] = {}
    for vc in vcs:
        policy = policies.get(vc)
        if policy is None:
            policy = policies[vc] = admission.for_queue(vc)
        vc_queued = queued_by_vc.get(vc, [])
        n_queued = len(vc_queued)
        sub = vc_queued + arrivals_by_vc.get(vc, [])  # a new list, since the steps below edit it in place
        sub_first_new = _admit_backfill_halt(policy, sub, n_queued, time, job_by_idx, feasible_for, overtaken)
        vc_running = running_by_vc[vc]
        _admit_backfill(
            policy,
            sub,
            sub_first_new,
            vc_running,
            time,
            job_by_idx,
            feasible_for,
            vc_quotas,
            consolidated=consolidated,
            empty=empty,
            overtaken=overtaken,
        )
        released_all += sub[n_queued:sub_first_new]
        admitted_by_idx.update((row[0], row) for row in sub[sub_first_new:])
    released_all.sort(key=lambda row: row[1])  # stable: FIFO by submit time across VCs
    # Replace only the arrivals, so the cost does not grow with the queue
    del pending[first_new:]
    pending += released_all
    pending += [admitted_by_idx[row[0]] for row in arrivals if row[0] in admitted_by_idx]
    if kept:
        for row in pending[first_new:]:
            queued_by_vc.setdefault(job_by_idx[row[0]].vc, []).append(row)


def _drop_started(
    queued_by_vc: dict[str, list[_Row]], pending: Sequence[_Row], admitted: Sequence[int], job_by_idx: dict[int, Job]
) -> None:
    """Remove the jobs started this tick (their positions in ``pending`` are ``admitted``) from the kept per-VC queues.

    Only the lists of the VCs with starts are filtered, so the cost is their length, not the whole queue's.
    """
    started: dict[str, set[int]] = {}
    for queue_pos in admitted:
        idx = pending[queue_pos][0]
        started.setdefault(job_by_idx[idx].vc, set()).add(idx)
    for vc, indices in started.items():
        queued_by_vc[vc] = [row for row in queued_by_vc[vc] if row[0] not in indices]


def _check_kept_vc_queues(
    queued_by_vc: Mapping[str, list[_Row]], queued: Sequence[_Row], job_by_idx: dict[int, Job]
) -> None:
    """Debug check (``CHECK_KEPT_VC_QUEUES``). The kept per-VC queues must equal a fresh split of ``queued``."""
    fresh: dict[str, list[_Row]] = {}
    for row in queued:
        fresh.setdefault(job_by_idx[row[0]].vc, []).append(row)
    if {vc: rows for vc, rows in queued_by_vc.items() if rows} != fresh:
        raise AssertionError("the kept per-VC queues differ from a fresh split of the queue")


def _mark_heads(
    pending: Sequence[_Row],
    job_by_idx: dict[int, Job],
    completed: set[int],
    head_times: dict[int, float],
    time: float,
    per_vc: bool,
    fifo: bool,
    queued_by_vc: Mapping[str, Sequence[_Row]] | None = None,
) -> None:
    """Record ``time`` as head_of_queue_s for each queue's head job that does not have one yet.

    Without quotas there is one queue: its head is the first schedulable pending job. With quotas
    (``per_vc``) every VC has its own queue, so each VC's first schedulable pending job is a head. In
    a strict queue (``fifo``) only the VC's oldest pending job can be its head (and only if its
    dependencies are met). Rows are ``(idx, ...)`` tuples in queue order.

    ``queued_by_vc`` is the kernel's per-VC split of ``pending`` (see :func:`_admit_backfill_per_vc`). With it,
    each VC's head is read from its own list instead of scanning the whole queue.
    """
    if per_vc and queued_by_vc is not None:
        for rows in queued_by_vc.values():
            for row in rows:
                job = job_by_idx[row[0]]
                if job_schedulable(job, completed):
                    head_times.setdefault(job.idx, time)
                    break
                if fifo:
                    break  # a strict queue's head is its oldest job, and it cannot start yet
        return
    seen_vcs: set[str] = set()
    for row in pending:
        job = job_by_idx[row[0]]
        if per_vc and job.vc in seen_vcs:
            continue
        if job_schedulable(job, completed):
            head_times.setdefault(job.idx, time)
        elif not fifo:
            continue  # backfill: the head is the first *schedulable* job
        if not per_vc:
            return  # single queue: always stop at the first schedulable job (it IS the head)
        seen_vcs.add(job.vc)


def _fits_empty(caps_desc: Sequence[int], gpus: int, nodes: int) -> bool:
    """True if ``gpus`` split evenly over ``nodes`` fits an otherwise-empty cluster.

    ``caps_desc`` is the per-node capacity, largest first. The even split is also largest first, so the
    i-th biggest share must fit the i-th biggest node (matching big to big is optimal).
    """
    n = min(nodes, len(caps_desc))
    base, rem = divmod(gpus, n)
    return all(base + (1 if i < rem else 0) <= caps_desc[i] for i in range(n))


def _cap_job(caps_desc: Sequence[int], gpus: int, nodes: int) -> tuple[int, int]:
    """Shrink an infeasible job so it fits an empty cluster; returns ``(gpus, nodes)``.

    1. clamp ``gpus`` to the total capacity;
    2. widen ``nodes`` (up to every node) until the even split fits;
    3. if no width fits (e.g. 9 GPUs on nodes ``[8, 1]``), lower ``gpus`` to the largest value that does.
       Fitting is monotone in ``gpus`` for a fixed width, so this is a binary search.
    """

    def widest_fit(g: int) -> int | None:
        start = min(nodes, len(caps_desc))  # a request for more nodes than exist means "all of them"
        return next((n for n in range(start, len(caps_desc) + 1) if _fits_empty(caps_desc, g, n)), None)

    gpus = min(gpus, sum(caps_desc))
    if (n := widest_fit(gpus)) is not None:
        return gpus, n
    lo, hi = 1, gpus - 1  # 1 GPU always fits, so ``lo`` is always feasible
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if widest_fit(mid) is None:
            hi = mid - 1
        else:
            lo = mid
    return lo, widest_fit(lo)  # type: ignore[return-value]


def _job_vc_and_quota(job: Job, vc_quotas: dict[str, int] | None, capacity_gpus: int) -> tuple[str, int]:
    """Return ``(vc, quota)`` for ``job``; VCs without a quota entry default to the whole cluster
    capacity (uncapped)."""
    quota = vc_quotas.get(job.vc, capacity_gpus) if vc_quotas else capacity_gpus
    return job.vc, quota


def _apply_vc_quota_oversize(job: Job, gpus: int, vc_quotas: dict[str, int] | None, oversized: str) -> int | None:
    """Handle a job requesting more GPUs than its VC's quota — it could never be admitted.

    Returns ``gpus`` unchanged when it fits the quota (or the VC has none). Otherwise
    ``oversized="drop"`` returns ``None`` (skip the job) and ``"cap"`` clamps ``gpus`` to the quota
    (a quota below 1 cannot host any GPU, so the job is dropped). ``"strict"`` is rejected up front by
    the facade, so it never reaches here with an oversize job.
    """
    quota = vc_quotas.get(job.vc) if vc_quotas else None
    if quota is None or gpus <= quota:
        return gpus
    if oversized == Oversized.DROP or quota < 1:
        return None
    return quota  # cap


def _vc_charge(vc_quotas: dict[str, int] | None, vc_in_use: dict[str, int], job_vc: str, gpus: int) -> None:
    """Charge a started job's ``gpus`` to its VC's in-flight count (no-op without VC quotas)."""
    if vc_quotas:
        vc_in_use[job_vc] = vc_in_use.get(job_vc, 0) + gpus


def _vc_release(vc_quotas: dict[str, int] | None, vc_in_use: dict[str, int], finished_job: Job) -> None:
    """Release a finished job's GPUs from its VC's in-flight count (no-op without VC quotas)."""
    if vc_quotas:
        vc_in_use[finished_job.vc] = vc_in_use.get(finished_job.vc, 0) - finished_job.gpus


def _try_place_within_quota(
    free: list[int],
    gpus: int,
    vc_quotas: dict[str, int] | None,
    vc_in_use: dict[str, int],
    job_vc: str,
    quota: int,
    scan: _ScanFit | None = None,
) -> list[tuple[int, int]] | None:
    """Flat-pool counterpart of :func:`_try_place_consolidated_within_quota` (tight-pack ``place``)."""
    if vc_quotas and vc_in_use.get(job_vc, 0) + gpus > quota:
        return None
    if scan is not None and gpus > scan.free_total:
        return None  # what ``place`` finds by summing ``free``
    return place(free, gpus)


def _try_place_consolidated_within_quota(
    free: list[int],
    gpus: int,
    nodes: int,
    node_gpus: int,
    spread: bool,
    vc_quotas: dict[str, int] | None,
    vc_in_use: dict[str, int],
    job_vc: str,
    quota: int,
    scan: _ScanFit | None = None,
) -> list[tuple[int, int]] | None:
    """Check the VC quota first and only then try the node placement.

    Returns ``None`` without attempting placement when the job's VC cannot take ``gpus`` more GPUs;
    otherwise the :func:`place_consolidated` result (``None`` if the nodes cannot fit the job).
    With ``scan`` (inside a backfill tick's scan) a placement that cannot succeed is not attempted.
    """
    if vc_quotas and vc_in_use.get(job_vc, 0) + gpus > quota:
        return None  # a quota failure, so it does not go into ``scan.failed``
    if scan is None:
        return place_consolidated(free, gpus, nodes, node_gpus, spread=spread)
    if gpus > scan.free_total or (gpus, nodes) in scan.failed:
        return None
    assigned = place_consolidated(free, gpus, nodes, node_gpus, spread=spread)
    if assigned is None:
        scan.failed.add((gpus, nodes))
    return assigned


def _prepare_consolidated(
    jobs: list[Job],
    num_nodes: int,
    node_gpus: int,
    oversized: str,
    heterogeneous: bool = False,
    capacities: Sequence[int] = (),
    vc_quotas: dict[str, int] | None = None,
    quota_schedule: VcQuotaSchedule | None = None,
) -> list[tuple[int, float, int, int, float]]:
    """Apply consolidated oversized handling and return ``(idx, submit, gpus, nodes, duration)`` rows.

    A job is *infeasible* when even a fully-free cluster cannot host it consolidated — i.e. its
    per-node share exceeds ``node_gpus`` (which also covers "wants more GPUs than the whole cluster").
    ``oversized="drop"`` skips such a job (the facade reports it in ``dropped``). ``oversized="cap"``
    shrinks it so it fits while staying as consolidated as possible: clamp ``gpus`` to the cluster
    capacity, then widen ``nodes`` just enough that each node's even-split share is ``<= node_gpus``
    (bounded by ``num_nodes``). A feasible job is passed through unchanged.

    A job larger than its VC's quota (``vc_quotas``) is likewise dropped or capped to the quota
    (:func:`_apply_vc_quota_oversize`); capping only lowers ``gpus``, so the placement stays feasible.
    With ``quota_schedule`` it is the quota when the job is submitted. A job of a closed VC (0 GPUs) waits until the VC
    opens.

    Heterogeneous clusters (``heterogeneous=True``; ``capacities`` is the per-node GPU count): the
    even-split share is checked against the real per-node capacities, and ``"cap"`` shrinks the job
    with :func:`_cap_job` (clamp to ``sum(capacities)``, widen ``nodes``, then lower ``gpus`` if no
    width fits).
    """
    capacity = num_nodes * node_gpus
    empty = list(capacities) if heterogeneous else [node_gpus] * num_nodes
    caps_desc = sorted(empty, reverse=True)
    prepared: list[tuple[int, float, int, int, float]] = []
    for job in jobs:
        gpus = job.gpus
        nodes = max(1, int(job.nodes))
        if place_consolidated(empty, gpus, nodes, node_gpus) is None:
            if oversized == Oversized.DROP:
                continue
            if heterogeneous:
                gpus, nodes = _cap_job(caps_desc, gpus, nodes)
            else:
                gpus = min(gpus, capacity)  # cap: keep it as consolidated as it can be
                nodes = min(max(nodes, math.ceil(gpus / node_gpus)), num_nodes)
        limits = vc_quotas
        if quota_schedule is not None and job.vc in quota_schedule.now:
            limits = {job.vc: quota_schedule.first_open_quota(job.vc, job.submit_s)}
        quota_gpus = _apply_vc_quota_oversize(job, gpus, limits, oversized)
        if quota_gpus is None:
            continue  # drop: larger than its VC quota
        if quota_gpus < gpus:  # capped to the quota: no point in more nodes than GPUs
            gpus = quota_gpus
            nodes = max(1, min(nodes, gpus))
        prepared.append((job.idx, job.submit_s, gpus, nodes, job.duration_s))
    return prepared


def run_fcfs_consolidated(
    jobs: list[Job],
    num_nodes: int,
    node_gpus: int,
    oversized: str = "cap",
    spread: bool = False,
    heterogeneous: bool = False,
    capacities: Sequence[int] = (),
    vc_quotas: dict[str, int] | None = None,
    vc_queues: bool = False,
    admission: BaseAdmission | None = None,
    vc_quota_changes: Sequence[VcQuotaChange] = (),
    cluster_size: ClusterSizeSchedule | None = None,
) -> list[Placement]:
    """Strict FCFS timing with consolidated (gang) placement honouring each job's ``nodes`` request.

    Like :func:`run_fcfs` this is head-of-line: jobs start in submission order and never before the
    previous one (``start = max(submit, last_start)``). Unlike the flat-pool spread kernel, admission
    is node-aware — a job starts at the earliest time its consolidated placement
    (:func:`place_consolidated`) fits the per-node free GPUs, waiting for running jobs to finish if
    needed. ``oversized`` is handled by :func:`_prepare_consolidated` (``"drop"`` skips an infeasible
    job; ``"cap"`` shrinks it). ``spread`` selects the node-order strategy: ``False`` (default) →
    bin-packing (least-free first); ``True`` → ``LeastAllocated``-style (most-free first).
    ``heterogeneous=True`` selects a cluster with per-node GPU counts ``capacities`` (``len ==
    num_nodes``); each job's ``gpus`` is still split evenly over its ``nodes``.
    ``vc_quotas`` is an optional ``{vc: max_gpus}`` cap; a job is held until its VC's in-use GPU
    count plus its own request fits within the quota. With ``vc_queues=True`` (needs ``vc_quotas``)
    every VC has its own FCFS queue (no order across VCs): delegated to
    :func:`run_backfill_consolidated` with ``fifo=True``. ``admission`` is an optional admission policy
    that may re-size each job's GPU count when it is submitted (see :func:`_admit_fcfs`).
    ``vc_quota_changes`` and ``cluster_size`` need ``vc_queues`` (see :func:`run_backfill_consolidated`).
    """
    if vc_quotas and vc_queues:
        return run_backfill_consolidated(
            jobs,
            node_gpus,
            num_nodes,
            oversized,
            spread=spread,
            heterogeneous=heterogeneous,
            capacities=capacities,
            vc_quotas=vc_quotas,
            vc_queues=vc_queues,
            fifo=True,
            admission=admission,
            vc_quota_changes=vc_quota_changes,
            cluster_size=cluster_size,
        )
    if vc_quota_changes or cluster_size is not None:
        raise ValueError("vc_quota_changes and cluster_size need vc_quotas and vc_queues")
    capacity_gpus = sum(capacities) if heterogeneous else num_nodes * node_gpus
    prepared = _prepare_consolidated(jobs, num_nodes, node_gpus, oversized, heterogeneous, capacities, vc_quotas)
    if not prepared:
        return []

    job_by_idx = {job.idx: job for job in jobs}
    for p_idx, _, p_gpus, _, _ in prepared:
        job_by_idx[p_idx] = job_by_idx[p_idx]._replace(gpus=p_gpus)  # VC charge/release must use the placed GPUs
    order = sorted(prepared, key=lambda t: t[1])  # by submission time; stable => FIFO on ties
    free = list(capacities) if heterogeneous else [node_gpus] * num_nodes
    running: list[tuple[float, int, tuple[tuple[int, int], ...]]] = []  # min-heap of (end_s, idx, assignment)
    completed: set[int] = set()
    last_start = order[0][1]
    placements: list[Placement] = []
    vc_in_use: dict[str, int] = {}  # vc -> GPUs currently running
    admitted_log: list[_AdmittedJob] = []  # admission only
    empty = list(capacities) if heterogeneous else [node_gpus] * num_nodes

    def feasible_for(row: _Row) -> Callable[[int], bool]:
        return _consolidated_feasible(empty, row[3], node_gpus, job_by_idx[row[0]], vc_quotas)

    for row, ready in _admit_fcfs_halt(admission, order, admitted_log, feasible_for):
        index, submit, gpus, nodes, duration = row
        if admission is not None:
            gpus, duration = _admit_fcfs(
                admission,
                admitted_log,
                ready,
                index,
                gpus,
                duration,
                feasible_for(row),
                _quota_of(job_by_idx[index], vc_quotas),
            )
            nodes = admission.nodes_after_admit(index, nodes, gpus, empty)
            job_by_idx[index] = job_by_idx[index]._replace(gpus=gpus, duration_s=duration)
        start = max(ready, last_start)  # FCFS: never start before the previous job
        # release all jobs that finish by `start`
        while running and running[0][0] <= start:
            _, finished_idx, freed = heapq.heappop(running)
            for node_id, count in freed:
                free[node_id] += count
            completed.add(finished_idx)
            _vc_release(vc_quotas, vc_in_use, job_by_idx[finished_idx])

        head_of_queue_s = start

        job_vc, quota = _job_vc_and_quota(job_by_idx[index], vc_quotas, capacity_gpus)
        fairshare_head_s = 0.0  # time at the head held back by the VC quota (FCFS: always at the head)
        assigned = _try_place_consolidated_within_quota(
            free, gpus, nodes, node_gpus, spread, vc_quotas, vc_in_use, job_vc, quota
        )

        # advance time until VC quota allows, placement fits, AND dependencies are satisfied
        while assigned is None or not job_schedulable(job_by_idx[index], completed):
            if not running:  # pragma: no cover - _prepare_consolidated guarantees feasibility
                reasons = []
                unmet = [d for d in job_by_idx[index].dependencies if d not in completed]
                if unmet:
                    reasons.append(f"unsatisfied dependencies {unmet} (none running to complete them)")
                if assigned is None:
                    if vc_quotas and job_vc in vc_quotas and vc_in_use.get(job_vc, 0) + gpus > quota:
                        reasons.append(
                            f"VC '{job_vc}' quota exceeded (in use {vc_in_use.get(job_vc, 0)} "
                            f"+ requested {gpus} > quota {quota})"
                        )
                    else:
                        reasons.append(
                            f"no consolidated placement for {gpus} GPUs over {nodes} node(s) "
                            f"with free GPUs per node {free}"
                        )
                raise RuntimeError(f"consolidated placement infeasible for job {index}: {'; '.join(reasons)}")

            # Next completion event: ``end_s`` is the finish time of an already-RUNNING job (not of
            # this waiting job, which has no end yet); the min-heap yields the earliest one. ``start``
            # is this job's candidate start time and is only final once the loop exits.
            end_s, finished_idx, freed = heapq.heappop(running)

            # ---- CURRENT job (``index``, waiting) -------------------------------------------
            if (
                vc_quotas
                and job_vc in vc_quotas  # uncapped VCs have no quota to be held back by
                and vc_in_use.get(job_vc, 0) + gpus > quota
                and job_schedulable(job_by_idx[index], completed)
                and (
                    not FAIRSHARE_SOLE_BLOCKER_ONLY
                    or place_consolidated(free, gpus, nodes, node_gpus, spread=spread) is not None
                )
            ):
                fairshare_head_s += end_s - start

            # ---- PREVIOUS job (``finished_idx``, just popped from ``running``) --------------
            # Release its VC quota, node GPUs and dependency completion at ``end_s``.
            _vc_release(vc_quotas, vc_in_use, job_by_idx[finished_idx])
            for node_id, count in freed:
                free[node_id] += count
            completed.add(finished_idx)

            # ---- CURRENT job (``index``): advance candidate start, re-check quota, then place
            start = end_s
            assigned = _try_place_consolidated_within_quota(
                free, gpus, nodes, node_gpus, spread, vc_quotas, vc_in_use, job_vc, quota
            )

        for node_id, count in assigned:
            free[node_id] -= count
        _vc_charge(vc_quotas, vc_in_use, job_vc, gpus)
        nodes_assignment = tuple(assigned)
        heapq.heappush(running, (start + duration, index, nodes_assignment))
        placements.append(Placement(index, start, gpus, nodes_assignment, head_of_queue_s, 0.0, fairshare_head_s))
        admitted_log.append(
            _AdmittedJob(start, start + duration, ClusterJob(index, gpus, job_by_idx[index].vc, submit))
        )
        last_start = start
    return placements


def run_backfill_consolidated(
    jobs: list[Job],
    node_gpus: int,
    num_nodes: int,
    oversized: str = "cap",
    spread: bool = False,
    priorities: bool = False,
    heterogeneous: bool = False,
    capacities: Sequence[int] = (),
    vc_quotas: dict[str, int] | None = None,
    vc_queues: bool = False,
    fifo: bool = False,
    admission: BaseAdmission | None = None,
    vc_quota_changes: Sequence[VcQuotaChange] = (),
    cluster_size: ClusterSizeSchedule | None = None,
) -> list[Placement]:
    """Best-effort FIFO + aggressive backfill with consolidated (gang) placement.

    Same event loop as :func:`run_backfill` — every tick, any queued job whose placement fits starts
    now, so a small later job backfills past a blocked larger one — but placement is
    :func:`place_consolidated`, so a ``gpus``/``nodes`` job lands on exactly that many distinct nodes
    (co-located) instead of tight-packed across fragments. ``oversized`` is handled by
    :func:`_prepare_consolidated` (``"drop"`` skips an infeasible job; ``"cap"`` shrinks it).
    ``spread`` selects the node-order strategy: ``False`` (default) → bin-packing (least-free first);
    ``True`` → ``LeastAllocated``-style (most-free first). When ``priorities=True`` the pending queue
    is re-sorted before each tick by ``(-priority, submit_s)`` so higher-priority jobs are admitted first.
    ``heterogeneous=True`` selects a cluster with per-node GPU counts ``capacities`` (``len ==
    num_nodes``); each job's ``gpus`` is still split evenly over its ``nodes``.
    ``vc_quotas`` is an optional ``{vc: max_gpus}`` cap; a job whose VC is already at or over quota
    is skipped until enough VC GPUs free up. With ``vc_queues=True`` (needs ``vc_quotas``) every VC
    has its own queue (own order, own head of queue); queues only compete for the shared GPUs.
    ``fifo=True`` makes each queue strict (a job never starts before the one ahead of it in its VC);
    :func:`run_fcfs_consolidated` uses it. ``admission`` is an optional admission policy that may
    re-size each job's GPU count when it arrives (see :func:`_admit_backfill`).
    ``vc_quota_changes`` change the ``vc_quotas`` during the run. Running jobs always finish, so a VC whose quota
    shrinks starts no job until it is back under it. A waiting job larger than the new quota is capped to it when it
    starts. A policy sees the quota at the arrival of each job.
    ``cluster_size`` adds and removes nodes during the run. ``num_nodes`` is then the smallest number of nodes, which
    limits the size of every job, so a job always fits the cluster again when it is empty.
    """
    quota_schedule: VcQuotaSchedule | None = None
    if vc_quota_changes:
        quota_schedule = VcQuotaSchedule(vc_quotas or {}, vc_quota_changes)
        vc_quotas = quota_schedule.now  # updated in place on every tick, so the code below reads the current quotas
    per_vc = bool(vc_quotas and vc_queues)  # one queue per VC
    capacity_gpus = sum(capacities) if heterogeneous else num_nodes * node_gpus
    if cluster_size is not None:
        capacity_gpus = cluster_size.largest * node_gpus  # the limit of a VC without a quota
    prepared = _prepare_consolidated(
        jobs, num_nodes, node_gpus, oversized, heterogeneous, capacities, vc_quotas, quota_schedule
    )
    if not prepared:
        return []
    if cluster_size is not None:  # placement only limits the nodes of a job to the largest size
        prepared = [(idx, submit, gpus, min(nodes, num_nodes), dur) for idx, submit, gpus, nodes, dur in prepared]

    job_by_idx = {job.idx: job for job in jobs}
    for p_idx, _, p_gpus, _, _ in prepared:
        job_by_idx[p_idx] = job_by_idx[p_idx]._replace(gpus=p_gpus)  # VC charge/release must use the placed GPUs
    arrivals = sorted(prepared, key=lambda t: t[1])  # by submission time; stable => FIFO on ties
    n = len(arrivals)
    pending: list[tuple[int, float, int, int, float]] = []
    running: list[tuple[float, int, tuple[tuple[int, int], ...]]] = []  # min-heap of (end_s, idx, assignment)
    free = list(capacities) if heterogeneous else [node_gpus] * num_nodes
    if cluster_size is not None:
        free = cluster_size.free
    completed: set[int] = set()
    next_arrival = 0
    done: dict[int, Placement] = {}
    vc_in_use: dict[str, int] = {}  # vc -> GPUs currently running

    head_times: dict[int, float] = {}  # idx -> first tick ranked at the head of queue
    fairshare_behind: dict[int, float] = {}  # idx -> accumulated fairshare_behind_s
    fairshare_heads: dict[int, float] = {}  # idx -> accumulated fairshare_head_s
    overtaken: dict[int, int] = {}  # idx -> newer jobs that started while it waited

    empty = list(capacities) if heterogeneous else [node_gpus] * num_nodes
    # One admission policy per VC when every VC has its own queue (see _admit_backfill_per_vc)
    vc_policies: dict[str, BaseAdmission] = {}
    if admission is not None and per_vc:
        admission.queue_policies = vc_policies
    queue_of = (lambda row: job_by_idx[row[0]].vc) if per_vc else None
    # The queued rows of each VC in queue order, kept in step with ``pending`` so the per-VC admission does not split
    # the whole queue on every tick. Re-sorting by priority reorders ``pending``, so then it is split every tick.
    queued_by_vc: dict[str, list[_Row]] | None = {} if per_vc and admission is not None and not priorities else None
    time = arrivals[0][1]
    while len(done) < n:
        if quota_schedule is not None:
            quota_schedule.advance(time)
        first_new = len(pending)
        while next_arrival < n and arrivals[next_arrival][1] <= time:
            pending.append(arrivals[next_arrival])
            next_arrival += 1
        while running and running[0][0] <= time:
            end_s, finished_idx, freed = heapq.heappop(running)
            for node_id, count in freed:
                if cluster_size is None:
                    free[node_id] += count
                else:
                    cluster_size.release(node_id, count, end_s)
            completed.add(finished_idx)
            _vc_release(vc_quotas, vc_in_use, job_by_idx[finished_idx])
            if admission is not None:
                admission.job_finished(job_by_idx[finished_idx].duration_s)
        if cluster_size is not None:
            cluster_size.advance(time)  # after the jobs above ended, so their nodes count as empty
        if admission is not None:
            feasible_for = lambda row: _consolidated_feasible(  # noqa: E731
                empty, row[3], node_gpus, job_by_idx[row[0]], vc_quotas
            )
            if per_vc:
                _admit_backfill_per_vc(
                    admission,
                    vc_policies,
                    pending,
                    first_new,
                    running,
                    time,
                    job_by_idx,
                    feasible_for,
                    vc_quotas,
                    consolidated=True,
                    empty=empty,
                    overtaken=overtaken,
                    queued_by_vc=queued_by_vc,
                )
            else:
                first_new = _admit_backfill_halt(
                    admission, pending, first_new, time, job_by_idx, feasible_for, overtaken
                )
                _admit_backfill(
                    admission,
                    pending,
                    first_new,
                    running,
                    time,
                    job_by_idx,
                    feasible_for,
                    vc_quotas,
                    consolidated=True,
                    empty=empty,
                    overtaken=overtaken,
                )
        if priorities:
            pending.sort(key=lambda t: (-job_by_idx[t[0]].priority, job_by_idx[t[0]].submit_s))
        admitted: list[int] = []
        # (idx, gpus, nodes) of jobs whose placement attempt this tick failed on the VC quota
        quota_blocked: list[tuple[int, int, int]] = []

        # Record head-of-queue: find the first schedulable job in sorted order; it is the head
        # this tick. Only record the time if it hasn't been set yet (we want the *first* tick it
        # reached the head, not the most recent).
        _mark_heads(pending, job_by_idx, completed, head_times, time, per_vc, fifo, queued_by_vc)

        blocked_vcs: set[str] = set()  # fifo: VCs whose queue is blocked by an earlier job this tick
        scan = _ScanFit(sum(free))
        for queue_pos, (index, _submit, gpus, nodes, duration) in enumerate(pending):
            # fifo: if the job's VC is already in blocked_vcs, skip it, because an older job of that
            # VC is still waiting.
            if fifo and job_by_idx[index].vc in blocked_vcs:
                continue
            # fifo: if the job's dependencies aren't met, add its VC to blocked_vcs and skip it.
            if not job_schedulable(job_by_idx[index], completed):
                if fifo:
                    blocked_vcs.add(job_by_idx[index].vc)
                continue
            # Otherwise try to place it, with the same quota and node checks as before.
            job_vc, quota = _job_vc_and_quota(job_by_idx[index], vc_quotas, capacity_gpus)
            if quota_schedule is not None and job_vc in quota_schedule.now and 0 < quota < gpus:
                # The VC shrank while the job waited. Without this cap the job could block its VC forever.
                gpus, nodes = quota, min(nodes, quota)
            # Skip (don't block the queue) a job whose VC quota or node capacity can't take it now
            assigned = _try_place_consolidated_within_quota(
                free, gpus, nodes, node_gpus, spread, vc_quotas, vc_in_use, job_vc, quota, scan
            )
            if assigned is None:
                # Fair-share: charged only when this attempt was blocked by the VC quota. Uncapped VCs
                # have no quota to be held back by.
                if vc_quotas and job_vc in vc_quotas and vc_in_use.get(job_vc, 0) + gpus > quota:
                    quota_blocked.append((index, gpus, nodes))
                # fifo: if placement fails, for quota or GPUs, add its VC to blocked_vcs.
                if fifo:
                    blocked_vcs.add(job_vc)
                continue
            # If placement succeeds, the job starts. The VC is not added to blocked_vcs, so the next
            # job of that VC can also start in the same tick (strict FIFO still allows consecutive
            # starts).
            for node_id, count in assigned:
                free[node_id] -= count
            scan.free_total -= gpus
            if quota_schedule is not None:
                job_by_idx[index] = job_by_idx[index]._replace(gpus=gpus)  # VC release must use the placed GPUs
            _vc_charge(vc_quotas, vc_in_use, job_vc, gpus)
            nodes_assignment = tuple(assigned)
            heapq.heappush(running, (time + duration, index, nodes_assignment))
            # If this job never reached the head (backfilled past others), charge all wait to
            # wait_behind_jobs_s by setting head_of_queue_s = start_s.
            hoq = head_times.get(index, time)
            done[index] = Placement(
                index,
                time,
                gpus,
                nodes_assignment,
                hoq,
                fairshare_behind.get(index, 0.0),
                fairshare_heads.get(index, 0.0),
            )
            admitted.append(queue_pos)
        # A strict queue (fifo) never starts a job ahead of an older one of its VC, so there is nothing to count.
        if not fifo:
            _count_overtaken(overtaken, pending, admitted, queue_of)
        if queued_by_vc is not None and admitted:
            _drop_started(queued_by_vc, pending, admitted, job_by_idx)
        for queue_pos in reversed(admitted):
            pending.pop(queue_pos)

        # After removing admitted jobs, the first schedulable job remaining becomes the new head
        # at this same tick time (it had no one ahead of it once the admitted jobs departed).
        _mark_heads(pending, job_by_idx, completed, head_times, time, per_vc, fifo, queued_by_vc)

        candidates: list[float] = []
        if next_arrival < n:
            candidates.append(arrivals[next_arrival][1])
        if running:
            candidates.append(running[0][0])
        if quota_schedule is not None and quota_schedule.next_change_s is not None:
            candidates.append(quota_schedule.next_change_s)
        if cluster_size is not None and cluster_size.next_change_s is not None:
            candidates.append(cluster_size.next_change_s)
        if not candidates:
            break
        next_time = max(time, min(candidates))
        # Backfill counts fair-share delay at ANY time, for every job whose placement attempt this tick
        # was blocked by its VC quota (``quota_blocked``; not only the head, since a backfilled job may
        # never reach the head). The state is constant over [time, next_time], so charge the whole
        # interval. In strict mode (FAIRSHARE_SOLE_BLOCKER_ONLY) the job must also fit the free GPUs
        # left AFTER this tick's admissions, i.e. the quota alone held it back. head_times is only ever
        # set at a tick time <= ``time``, so a job already in it is past its head_of_queue_s for the
        # whole interval (fairshare_head_s); otherwise it is still behind other jobs
        # (fairshare_behind_s).
        interval_s = next_time - time
        for q_index, q_gpus, q_nodes in quota_blocked:
            if (
                FAIRSHARE_SOLE_BLOCKER_ONLY
                and place_consolidated(free, q_gpus, q_nodes, node_gpus, spread=spread) is None
            ):
                continue
            if q_index in head_times:  # already at the head during this interval
                fairshare_heads[q_index] = fairshare_heads.get(q_index, 0.0) + interval_s
            else:  # still behind other jobs
                fairshare_behind[q_index] = fairshare_behind.get(q_index, 0.0) + interval_s
        time = next_time
    return [done[i] for i in sorted(done)]
