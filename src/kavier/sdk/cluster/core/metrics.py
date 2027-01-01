"""Timeline step-series and per-node activity helpers for the cluster simulator (stdlib-only).

``cumulative_steps`` builds a single staircase from events; ``build_timeline`` builds the aligned
GPUs-in-use and queue-depth staircases the timeline figure draws (on one shared time axis).
``node_activity`` reduces one node's busy intervals to peak concurrent GPUs and idle wall-time.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections.abc import Sequence
from fractions import Fraction
from itertools import accumulate
from typing import Any

from kavier.sdk.cluster.core.cluster_size_schedule import ClusterSizeSchedule, value_at

# Tunables for the queue-contention measurements in :func:`contention_metrics` (queue_len, queue_gpus,
# queue_gputime and the three *_growth_rate fields). They are read at call time, so they can be changed
# at runtime (e.g. ``metrics.QUEUE_COUNT_SELF = False``).

# When True, jobs submitted at the exact same timestamp as job i are included in its metrics.
QUEUE_COUNT_SIMULTANEOUS_SUBMISSIONS = True

# When True, job i itself is counted in its own metrics.
QUEUE_COUNT_SELF = True

# When False, gpu_fit_ratio (M10) is not computed and is None, an empty cell in the per-job CSV. Off because
# no analysis uses it anymore. Also read at call time.
COMPUTE_GPU_FIT_RATIO = False


def cumulative_steps(events: list[tuple[float, float]], t_end: float) -> tuple[list[float], list[float]]:
    """Turn ``(time, change)`` events into a step line ``(times, values)``.

    Same-instant events are netted so a zero-net instant (e.g. a job that starts the moment it is
    submitted) never makes the line dip. Anchored at ``(0, 0)`` and closed at ``(t_end, final)``.
    """
    net: dict[float, float] = {}
    for time, change in events:
        net[time] = net.get(time, 0.0) + change
    times: list[float] = [0.0]
    values: list[float] = [0.0]
    running = 0.0
    for time in sorted(net):
        change = net[time]
        if change == 0:
            continue
        times.append(time)
        values.append(running)
        running += change
        times.append(time)
        values.append(running)
    times.append(t_end)
    values.append(running)
    return times, values


def build_timeline(
    gpu_events: list[tuple[float, float]],
    queue_events: list[tuple[float, float]],
    t_end: float,
) -> tuple[list[float], list[float], list[float]]:
    """Aligned ``(times, gpus_in_use, queue_depth)`` staircases on one shared time axis.

    Both series are netted per instant and stepped together, so the three returned lists have equal
    length. Anchored at ``t=0`` and closed at ``t_end``; instants where neither series changes are
    skipped.
    """
    net_gpu: dict[float, float] = {}
    net_queue: dict[float, float] = {}
    for time, change in gpu_events:
        net_gpu[time] = net_gpu.get(time, 0.0) + change
    for time, change in queue_events:
        net_queue[time] = net_queue.get(time, 0.0) + change

    times: list[float] = [0.0]
    gpus: list[float] = [0.0]
    queue: list[float] = [0.0]
    run_gpu = 0.0
    run_queue = 0.0
    for time in sorted(set(net_gpu) | set(net_queue)):
        d_gpu = net_gpu.get(time, 0.0)
        d_queue = net_queue.get(time, 0.0)
        if d_gpu == 0 and d_queue == 0:
            continue
        times.append(time)
        gpus.append(run_gpu)
        queue.append(run_queue)
        run_gpu += d_gpu
        run_queue += d_queue
        times.append(time)
        gpus.append(run_gpu)
        queue.append(run_queue)
    times.append(t_end)
    gpus.append(run_gpu)
    queue.append(run_queue)
    return times, gpus, queue


def node_activity(intervals: list[tuple[float, float, int]], t0: float, t_end: float) -> tuple[int, float]:
    """Peak concurrent GPUs and idle wall-seconds for one node over ``[t0, t_end]``.

    ``intervals`` are ``(start_s, end_s, gpus_on_node)`` for the jobs that placed GPUs on this node.
    ``idle_s`` is the wall-clock time in the window during which the node had zero GPUs in use. A
    node with no intervals is idle for the whole window.
    """
    if not intervals:
        return 0, max(0.0, t_end - t0)
    events: list[tuple[float, int]] = []
    for start, end, gpus in intervals:
        events.append((start, gpus))
        events.append((end, -gpus))
    events.sort()
    peak = 0
    current = 0
    busy_wall = 0.0
    prev_t = t0
    for time, delta in events:
        if current > 0:
            busy_wall += time - prev_t
        current += delta
        if current > peak:
            peak = current
        prev_t = time
    idle = (t_end - t0) - busy_wall
    return peak, idle if idle > 0.0 else 0.0


def _build_cumulative(times: list[float], weights: Sequence[float | Fraction]) -> tuple[list[float], list[Fraction]]:
    """Build a sorted time axis and a lst_cumulative sum array over arbitrary per-event weights.

    Sorts ``(time, weight)`` pairs by time and returns:
    - ``sorted_times``: the sorted event timestamps.
    - ``lst_cumulative``: cumulative weight sums with ``lst_cumulative[0] = 0``, so
      ``lst_cumulative[k]`` = sum of weights for the first ``k`` events.

    Range query: ``lst_cumulative[b] - lst_cumulative[a]`` = total weight for events
    whose time falls in the slice ``(sorted_times[a-1], sorted_times[b-1]]``.

    The weights can be anything -- GPU counts, GPU-time (gpus * duration_s), etc.
    No multiplication is performed here; pass pre-computed weights.

    The running sums are exact (``Fraction``), so two prefix sums over the same jobs added in a different
    order (submit order vs start order) are identical and their difference is exactly 0 for an empty
    queue, with no float rounding residue. Callers convert the final value to ``float``.
    """
    pairs = sorted(zip(times, weights))
    sorted_times = [t for t, _ in pairs]
    lst_cumulative = [Fraction(0)]
    for _, w in pairs:
        lst_cumulative.append(lst_cumulative[-1] + Fraction(w))
    return sorted_times, lst_cumulative


def contention_metrics(
    jobs: list[tuple[float, float, float, int, float, tuple[tuple[int, int], ...], int]],
    capacity: int,
    window_m: float,
    node_gpus: int | Sequence[int],
    vcs: Sequence[str] | None = None,
    cluster_size: ClusterSizeSchedule | None = None,
) -> list[tuple[int, int, float, int, float | None, float, float, float, float]]:
    """Queue- and resource-contention measurements for every job, in O(n log n).

    ``jobs`` are ``(submit_s, start_s, end_s, gpus, head_of_queue_s, nodes_assignment, req_nodes)`` tuples;
    the result is aligned with the input and holds
    ``(queue_len, queue_gpus, queue_gpu_growth_rate, gpu_deficit, gpu_fit_ratio, gpu_fit_ratio_spread,
    queue_gputime, queue_gputime_growth_rate, queue_len_growth_rate)`` per job.

    Queue depth is measured at the job's ``submit_s`` (``t``). By default the job itself is counted (it
    is pending at its own submit time unless it starts at that same instant), and so are other jobs
    submitted at exactly ``t``; the module flags ``QUEUE_COUNT_SELF`` and
    ``QUEUE_COUNT_SIMULTANEOUS_SUBMISSIONS`` switch each of those out of every queue measurement below
    (both pending counts and growth rates, removing a job's submission *and* its start from the window).
    Dependencies are ignored: a job waiting on a dependency is pending from its ``submit_s``.

    ``vcs`` is an optional virtual-cluster label per job (aligned with ``jobs``). When given, every
    VC has its own queue, so the queue measurements below (``queue_len``, ``queue_gpus``,
    ``queue_gputime`` and the three ``*_growth_rate`` fields) only count the jobs of the job's own
    VC. When ``None`` all jobs share one queue. The resource-contention measurements always look at
    the whole (shared) cluster.

    - ``queue_len``: jobs pending at ``t`` (``submit_k <= t < start_k``).
    - ``queue_gpus``: GPUs requested by those pending jobs.
    - ``queue_gputime``: GPU-time (gpus * duration_s) of those pending jobs.

    Queue growth is also measured at ``t``, over the look-back window ``(t - window_s, t]`` where
    ``window_s = window_m * 60``. Each rate is a net inflow divided by ``window_s``, so it is per second:

    - ``queue_gpu_growth_rate``: (GPUs submitted - GPUs started) / ``window_s``, in GPUs/s. Positive
      means the queue is growing.
    - ``queue_gputime_growth_rate``: (GPU-time submitted - GPU-time started) / ``window_s``.
    - ``queue_len_growth_rate``: (jobs submitted - jobs started) / ``window_s``, in jobs/s.

    Resource contention is measured when the job reaches the head of the queue (``h = head_of_queue_s``):

    - ``gpu_deficit``: ``gpus - idle_gpus(h)`` where ``idle_gpus(h) = capacity - GPUs of the other
      jobs running at h`` (``start_k <= h < end_k``). Positive means resource contention.

    - ``gpu_fit_ratio``: ``count(nodes where gpu_slack_per_node >= 0) / job_nodes``
      where ``gpu_slack_per_node = node_idle_gpus - job_gpus_per_node``, evaluated at ``h``.
      A ratio of 1.0 means every node the job landed on had enough idle GPUs; 0.0 means none did.
      None unless ``COMPUTE_GPU_FIT_RATIO`` is True.

    - ``gpu_fit_ratio_spread``: idle GPUs at ``h`` on the ``req_nodes`` most-free nodes, divided by
      ``gpus`` and capped at 1.0 (1.0 when the job did not wait at the head). Below 1.0 means even the
      most-free nodes could not fit the job.

    Same-instant events are order-independent: a job starting at ``t`` is no longer pending, and a job
    ending at ``h`` has already released its GPUs.

    ``node_gpus`` is the per-node GPU count: an int for a homogeneous cluster, or a sequence indexed
    by node id for a heterogeneous one.

    ``cluster_size`` is the schedule of a cluster that grows and shrinks. ``capacity`` is then the GPUs of its largest
    size. Nodes that are not in the cluster, or that are being removed, have no idle GPUs.
    """
    unusable_times, unusable_gpus = cluster_size.unusable_gpus() if cluster_size is not None else ([], [])
    away: dict[int, list[tuple[float, float]]] = {}  # node_id -> when it takes no jobs
    for node in cluster_size.away() if cluster_size is not None else []:
        away.setdefault(node.node_id, []).append((node.removed_s, node.back_s))

    def _takes_jobs(node_id: int, h: float) -> bool:
        return not any(removed_s <= h < back_s for removed_s, back_s in away.get(node_id, ()))

    def _cap(node_id: int) -> int:
        return node_gpus if isinstance(node_gpus, int) else node_gpus[node_id]

    submits = [job[0] for job in jobs]
    starts = [job[1] for job in jobs]
    ends = [job[2] for job in jobs]
    gpu_list = [job[3] for job in jobs]
    # gpus * duration_s per job, exact (Fraction) so every GPU-time sum below is order independent
    gpu_times = [Fraction(gpu) * (Fraction(end) - Fraction(start)) for gpu, start, end in zip(gpu_list, starts, ends)]

    # Cluster-wide cumulative arrays (running GPUs, for the resource-contention metrics below).
    # start_gpus_cumulative[k] = sum of weights for the first k jobs sorted by that event time;
    # start_gpus_cumulative[b] - start_gpus_cumulative[a] = total weight for jobs whose event time falls in the
    # slice (a, b].
    start_times_idxs, start_gpus_cumulative = _build_cumulative(starts, gpu_list)
    end_times_idxs, end_gpus_cumulative = _build_cumulative(ends, gpu_list)
    # Note: job[6] is req_nodes (requested node count from the input spec, placement-independent).

    window_s = window_m * 60

    # One queue per VC (a single queue holding every job when ``vcs`` is not given): the queue
    # measurements only look at the jobs of the job's own queue. Each queue holds the same cumulative
    # arrays as above, restricted to its jobs, plus per-submit-timestamp aggregates so excluding
    # same-instant jobs is O(1) per job. For each distinct submit time t, three [count, gpus, gpu_time]
    # weight vectors summed over the jobs submitted at t:
    #   [0] submitted - every job in the group
    #   [1] pending   - those still waiting after t (start > t)
    #   [2] started   - those that start at t (start <= t, so inside the growth window's "started" slice)
    queue_of = list(vcs) if vcs is not None else [""] * len(jobs)
    members: dict[str, list[int]] = {}
    for i, key in enumerate(queue_of):
        members.setdefault(key, []).append(i)
    queues: dict[str, dict[str, Any]] = {}
    for key, idxs in members.items():
        q_submits = [submits[i] for i in idxs]
        q_starts = [starts[i] for i in idxs]
        q_gpus = [gpu_list[i] for i in idxs]
        q_gputimes = [gpu_times[i] for i in idxs]
        q_ones = [1.0] * len(idxs)  # weight = 1 per job (for counting jobs in a window)
        queue: dict[str, Any] = {}
        queue["submit_times"], queue["submit_gpus"] = _build_cumulative(q_submits, q_gpus)
        queue["start_times"], queue["start_gpus"] = _build_cumulative(q_starts, q_gpus)
        _, queue["submit_ones"] = _build_cumulative(q_submits, q_ones)
        _, queue["start_ones"] = _build_cumulative(q_starts, q_ones)
        _, queue["submit_gputime"] = _build_cumulative(q_submits, q_gputimes)  # weight = gpus * duration_s
        _, queue["start_gputime"] = _build_cumulative(q_starts, q_gputimes)
        groups: dict[float, tuple[list[int | Fraction], list[int | Fraction], list[int | Fraction]]] = {}
        for i in idxs:
            group = groups.setdefault(submits[i], ([0, 0, Fraction(0)], [0, 0, Fraction(0)], [0, 0, Fraction(0)]))
            for vec in (group[0], group[1] if starts[i] > submits[i] else group[2]):
                vec[0] += 1
                vec[1] += gpu_list[i]
                vec[2] += gpu_times[i]
        queue["groups"] = groups
        queues[key] = queue

    # Per-node event lists for M10 and M11: (time, delta_gpus) on each node, built from all job placements.
    # Keyed by node_id; used to compute idle GPUs on every cluster node at an arbitrary time.
    node_events: dict[int, list[tuple[float, int]]] = {}
    for _sub, start, end, _gpus, _head, nodes, _rn in jobs:
        for node_id, count in nodes:
            if node_id not in node_events:
                node_events[node_id] = []
            node_events[node_id].append((start, count))
            node_events[node_id].append((end, -count))
    # Each node's sorted event times and the GPUs in use after each event, so the usage at any instant is one
    # binary search (walking the events from the start made this the slowest part of the metrics).
    node_times: dict[int, list[float]] = {}
    node_busy: dict[int, list[int]] = {}
    for node_id, evs in node_events.items():
        evs.sort()
        node_times[node_id] = [t for t, _ in evs]
        node_busy[node_id] = list(accumulate((delta for _, delta in evs), initial=0))
    all_node_ids = sorted(node_events.keys())

    def _node_busy_at(node_id: int, h: float) -> int:
        """GPUs in use on ``node_id`` at time ``h`` (open interval: events at exactly h not counted)."""
        return max(node_busy[node_id][bisect_left(node_times[node_id], h)], 0)

    def _pending_sum(queue: dict[str, Any], submit_key: str, start_key: str, t: float) -> Fraction:
        """Sum of weights for the queue's jobs submitted but not yet started by time ``t`` (open interval on start)."""
        submitted: Fraction = queue[submit_key][bisect_right(queue["submit_times"], t)]
        started: Fraction = queue[start_key][bisect_right(queue["start_times"], t)]
        return submitted - started

    def _window_sum(
        queue: dict[str, Any], submit_key: str, start_key: str, t_lo: float, t_hi: float
    ) -> tuple[Fraction, Fraction]:
        """Sum of weights for the queue's jobs submitted / started in the window ``(t_lo, t_hi]``."""
        submit_prefix, submit_times = queue[submit_key], queue["submit_times"]
        start_prefix, start_times = queue[start_key], queue["start_times"]
        submitted = submit_prefix[bisect_right(submit_times, t_hi)] - submit_prefix[bisect_right(submit_times, t_lo)]
        started = start_prefix[bisect_right(start_times, t_hi)] - start_prefix[bisect_right(start_times, t_lo)]
        return submitted, started

    out: list[tuple[int, int, float, int, float | None, float, float, float, float]] = []
    for (submit, start, end, gpus, head, nodes, req_nodes), gpu_time, queue_key in zip(jobs, gpu_times, queue_of):
        queue = queues[queue_key]  # this job's queue (its VC's)
        # Jobs to leave out of this job's queue measurements, as [count, gpus, gpu_time] weight vectors:
        # their submission (ex_submitted), their pending contribution (ex_pending) and their start inside
        # the window (ex_started). A job is pending at t iff it starts after t; one that starts at t is not.
        me = (1, gpus, gpu_time)
        me_pending = start > submit
        ex_submitted: list[int | Fraction] = [0, 0, 0]
        ex_pending: list[int | Fraction] = [0, 0, 0]
        ex_started: list[int | Fraction] = [0, 0, 0]
        if not QUEUE_COUNT_SIMULTANEOUS_SUBMISSIONS:  # the other jobs submitted at exactly `submit`
            grp_submitted, grp_pending, grp_started = queue["groups"][submit]
            for k in range(3):
                ex_submitted[k] += grp_submitted[k] - me[k]
                ex_pending[k] += grp_pending[k] - (me[k] if me_pending else 0)
                ex_started[k] += grp_started[k] - (0 if me_pending else me[k])
        if not QUEUE_COUNT_SELF:  # job i itself
            for k in range(3):
                ex_submitted[k] += me[k]
                ex_pending[k] += me[k] if me_pending else 0
                ex_started[k] += 0 if me_pending else me[k]

        # queue_len / queue_gpus / queue_gputime: snapshot of pending jobs at submit_s.
        # pending = submitted but not yet started; difference cancels out already-started jobs.
        idx_submit = bisect_right(queue["submit_times"], submit)
        idx_start = bisect_right(queue["start_times"], submit)
        queue_len = idx_submit - idx_start - int(ex_pending[0])
        queue_gpus = _pending_sum(queue, "submit_gpus", "start_gpus", submit) - ex_pending[1]
        queue_gputime = _pending_sum(queue, "submit_gputime", "start_gputime", submit) - ex_pending[2]
        # All GPU-time sums are exact (Fraction), so this is exactly 0 for an empty queue; a negative value
        # can only be a bookkeeping bug.
        if queue_gputime < 0:
            raise ValueError(
                f"queue_gputime is negative ({float(queue_gputime)}) (queue_len={queue_len}, submit_s={submit})"
            )

        # queue_len_growth_rate / queue_gpu_growth_rate / queue_gputime_growth_rate: net inflow rate over
        # (window_start, submit].
        window_start = submit - window_s
        jobs_submitted, jobs_started = _window_sum(queue, "submit_ones", "start_ones", window_start, submit)
        gpus_submitted, gpus_started = _window_sum(queue, "submit_gpus", "start_gpus", window_start, submit)
        gputime_submitted, gputime_started = _window_sum(queue, "submit_gputime", "start_gputime", window_start, submit)

        # (jobs_submitted - jobs_started) / window_s (jobs/s)
        queue_len_growth_rate = ((jobs_submitted - ex_submitted[0]) - (jobs_started - ex_started[0])) / window_s
        # (gpus_submitted - gpus_started) / window_s (GPUs/s)
        queue_gpu_growth_rate = ((gpus_submitted - ex_submitted[1]) - (gpus_started - ex_started[1])) / window_s
        # (gputime_submitted - gputime_started) / window_s (GPU-time/s)
        queue_gputime_growth_rate = (
            (gputime_submitted - ex_submitted[2]) - (gputime_started - ex_started[2])
        ) / window_s

        # gpu_deficit: GPUs held by other running jobs at the head-of-queue instant.
        running = (
            start_gpus_cumulative[bisect_right(start_times_idxs, head)]
            - end_gpus_cumulative[bisect_right(end_times_idxs, head)]
        )
        if start <= head < end:
            running -= gpus
        idle = capacity - running
        if cluster_size is not None:
            idle -= value_at(unusable_times, unusable_gpus, head)
        gpu_deficit = gpus - idle

        # Both ratios are snapshots at head_of_queue_s, only meaningful when the job waited at the head for
        # GPUs (start > head); they default to 1.0 otherwise. They use req_nodes / gpus from the input spec
        # and ALL cluster nodes, not the job's final allocation (chosen at start_s, which would make them
        # circular with the wait time).
        gpu_fit_ratio = None  # stays None when COMPUTE_GPU_FIT_RATIO is False
        if nodes and start > head:
            node_idle_at_head = [
                _cap(node_id) - _node_busy_at(node_id, head) for node_id in all_node_ids if _takes_jobs(node_id, head)
            ]
            # M10 gpu_fit_ratio, pack view. Nodes whose idle GPUs cover the job's per-node share, divided by
            # req_nodes. E.g. 0.6 means 60% of cluster nodes had enough idle GPUs for the job's per-node share.
            if COMPUTE_GPU_FIT_RATIO:
                job_gpus_per_node = gpus / req_nodes
                fit_count = sum(1 for node_idle in node_idle_at_head if node_idle >= job_gpus_per_node)
                gpu_fit_ratio = min(1.0, fit_count / req_nodes)
            # M11 gpu_fit_ratio_spread, spread view (mirrors LeastAllocated placement). Idle GPUs of the
            # req_nodes most-free nodes divided by the job's GPUs. Below 1.0 means even the most-free nodes
            # in the cluster cannot fit the job.
            top_idle_sum = sum(sorted(node_idle_at_head, reverse=True)[:req_nodes])
            gpu_fit_ratio_spread = min(1.0, top_idle_sum / gpus) if gpus > 0 else 1.0
        else:
            if COMPUTE_GPU_FIT_RATIO:
                gpu_fit_ratio = 1.0
            gpu_fit_ratio_spread = 1.0

        # The prefix sums are exact Fractions; hand back the plain int / float types callers expect.
        out.append(
            (
                queue_len,
                int(queue_gpus),
                float(queue_gpu_growth_rate),
                int(gpu_deficit),
                gpu_fit_ratio,
                gpu_fit_ratio_spread,
                float(queue_gputime),
                float(queue_gputime_growth_rate),
                float(queue_len_growth_rate),
            )
        )
    return out
