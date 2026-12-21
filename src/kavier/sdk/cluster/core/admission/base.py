"""Shared types, constants, pure functions, and base class for admission policies."""

from __future__ import annotations

import copy
import math
from bisect import bisect_left
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import chain
from typing import Any, NamedTuple

DEFAULT_MAX_GROWTH_FACTOR = -1  # max growth factor (-1 = only cluster capacity)
DEFAULT_MAX_SHRINK_FACTOR = -1  # max shrink factor (-1 = down to 1 GPU)
DEFAULT_PERCENTILE = 90.0  # percentile (0-100] of the pending queue time used by the policy
DEFAULT_BASE_THRESHOLD_S = 10.0  # starvation threshold per GPU of the category's upper bound (s)
DEFAULT_DOMINANT_SHARE = 0.75  # dominant share of total queue time (at least 75%)
DEFAULT_OVERTAKEN = 0  # starvation threshold for number of newer jobs started ahead (backfill only)

# name -> minimum GPUs of the category (it ends before the next one's minimum; the last one is unbounded).
# The first must be 1; order = ascending.
DEFAULT_CATEGORIES: dict[str, int] = {
    "XS": 1,
    "S": 3,
    "M": 9,
    "L": 17,
    "XL": 33,
}


@dataclass(frozen=True)
class Categories:
    """Job categories by GPU count: ``names[i]`` covers ``bounds[i-1] < gpus <= bounds[i]``; the last is unbounded."""

    names: tuple[str, ...]
    bounds: tuple[int, ...]  # inclusive upper bound of every category but the last
    # GPU count -> category index, filled by ``index``. GPU counts are small integers, so it stays tiny. It is left
    # out of equality and hashing, so two equal categories stay equal whatever they have looked up.
    _index_cache: dict[int, int] = field(default_factory=dict, init=False, repr=False, compare=False)

    @classmethod
    def from_mapping(cls, spec: Mapping[str, int]) -> Categories:
        """Build from ``{name: min_gpus}`` in ascending order: a category covers ``min_gpus <= gpus < next min_gpus``.

        The first ``min_gpus`` must be 1; the last category has no upper bound.
        """
        if not isinstance(spec, Mapping) or not spec:
            raise ValueError("admission categories must be a non-empty mapping of name: min_gpus")
        names = tuple(str(name) for name in spec)
        minimums = list(spec.values())
        previous = 0
        for name, low in zip(names, minimums):
            if isinstance(low, bool) or not isinstance(low, int) or low <= previous:
                raise ValueError(
                    f"admission category {name!r}: min_gpus must be an integer greater than the previous "
                    f"category's ({previous}), got {low!r}"
                )
            previous = low
        if minimums[0] != 1:
            raise ValueError(f"the first admission category ({names[0]!r}) must start at 1 GPU, got {minimums[0]!r}")
        return cls(names, tuple(low - 1 for low in minimums[1:]))

    def index(self, gpus: int) -> int:
        """Index of the category of a ``gpus``-GPU job."""
        # Memoized, since the admission policies look up every queued job on every arrival (tens of millions of calls)
        try:
            return self._index_cache[gpus]
        except KeyError:
            idx = self._index_cache[gpus] = bisect_left(self.bounds, gpus)
            return idx

    def name(self, gpus: int) -> str:
        """Name of the category of a ``gpus``-GPU job."""
        return self.names[self.index(gpus)]

    def upper_bound(self, idx: int) -> int:
        """Most GPUs a job of category ``idx`` has; the unbounded last category counts as twice the previous bound."""
        if idx < len(self.bounds):
            return self.bounds[idx]
        return 2 * (self.bounds[-1] if self.bounds else 1)

    def __len__(self) -> int:
        return len(self.names)


class Resize(NamedTuple):
    """One admission decision that changed a job: GPUs and duration before and after."""

    orig_gpus: int
    orig_duration_s: float
    new_gpus: int
    new_duration_s: float


@dataclass(frozen=True)
class FairnessCandidates:
    """One candidate job size weighed by the admission policy."""

    gpus: int
    nodes: int
    jain_index: float


class FairestGpus(NamedTuple):
    """The GPU counts the policy weighed for a job, ordered by the weighted Jain index they would give."""

    gpus: int  # the count the policy picks under its limits (growth cap, no shrink)
    jain_index: float  # Jain index of ``gpus``
    nodes: int  # nodes the policy gives the job at ``gpus``
    target: int  # the best count if nothing limited the job (only the cluster capacity)
    targets_by_fairness: list[FairnessCandidates]  # every count within the limits, best Jain index first


class Recommendation(NamedTuple):
    """A recommended size for a job, made for the GPU count ``target_gpu`` the policy picked under its limits."""

    target_gpu: int  # the policy's constrained choice (growth cap, no shrink) the recommendation was made for
    gpus: int  # recommended total GPUs
    duration_s: float | None  # recommended duration (None: rescale linearly)
    nodes: int | None = None  # recommended node count (None: the policy's own rule, see ``resized_nodes``)
    target_nodes: int | None = None  # nodes the policy gave the job when the recommendation was made (information only)


def percentile(values: Sequence[float], pct: float = DEFAULT_PERCENTILE) -> float:
    """Nearest-rank ``pct``-th percentile, ``pct`` in (0, 100] (``0.0`` for an empty sequence)."""
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[math.ceil(pct / 100.0 * len(ordered)) - 1]


def p90(values: Sequence[float]) -> float:
    """Nearest-rank 90th percentile (``0.0`` for an empty sequence)."""
    return percentile(values, 90.0)


def weighted_jain(allocated: Sequence[float], weights: Sequence[float], one_sided: int | None = None) -> float:
    """Jain's fairness index of ``allocated[c] / weights[c]`` over the categories with ``weights[c] > 0``.

    1.0 means the allocation is proportional to the weights. Categories with weight 0 are ignored. With
    ``one_sided`` (a category index), that category's share is capped at the mean share of the other
    weighted categories, so holding more than its weight is not penalised (holding less still is).
    """
    weighted = [(c, a / w) for c, (a, w) in enumerate(zip(allocated, weights)) if w > 0]
    others = [s for c, s in weighted if c != one_sided]
    if one_sided is not None and others and len(others) < len(weighted):
        cap = sum(others) / len(others)
        shares = [min(s, cap) if c == one_sided else s for c, s in weighted]
    else:
        shares = [s for _, s in weighted]
    squares = sum(s * s for s in shares)
    if squares == 0:
        return 1.0
    return min(1.0, sum(shares) ** 2 / (len(shares) * squares))  # rounding can give 1.0000000000000002


def weighted_jain_per_job(
    pending_jobs: Sequence[Any],
    candidate_gpus: int,
    weights: Sequence[float],
    categories: Categories,
    orig_gpus: int | None = None,
) -> float:
    """Jain's fairness index over the shares of all N pending jobs, including the arriving job at candidate size.

    ``orig_gpus`` picks the category whose weight scores the arriving job (default: ``candidate_gpus``). Pass the
    requested size so every candidate is scored with the same weight, which does not jump at category borders.

    share_j = pending_gpus_j / weight_{c(j)}
    Jain = (sum(shares))^2 / (N * sum(shares^2))

    To score many candidate sizes against the same queue, call :func:`queue_shares` once and
    :func:`jain_with_candidate` per size instead: the result is the same float.
    """
    return jain_with_candidate(
        queue_shares(pending_jobs, weights, categories), candidate_gpus, weights, categories, orig_gpus
    )


class QueueShares(NamedTuple):
    """The shares of the pending jobs and their squares, in queue order."""

    shares: list[float]
    squares: list[float]


@dataclass
class JainSum:
    """Running sum and count of the per-job Jain indexes, for the average when the trace is not kept."""

    total: float = 0.0
    count: int = 0

    def add(self, jain: float) -> None:
        self.total += jain
        self.count += 1


def _job_share(gpus: int, weights: Sequence[float], categories: Categories, orig_gpus: int | None = None) -> float:
    """``gpus`` over the weight of the category of ``orig_gpus`` (default: ``gpus``).

    1.0 without weights, and a near-0 weight for weight 0.
    """
    w = weights[categories.index(gpus if orig_gpus is None else orig_gpus)] if weights else 1.0
    return gpus / w if w > 0 else gpus / 1e-12


def queue_shares(pending_jobs: Sequence[Any], weights: Sequence[float], categories: Categories) -> QueueShares:
    """The queue's part of :func:`weighted_jain_per_job`, which is the same for every candidate size.

    A pending item is ``(gpus, ...)`` or a plain GPU count.
    """
    # Jobs of the same size have the same share, so compute it once per size. ``_job_share`` keeps the float the same.
    share_of: dict[int, float] = {}
    shares = []
    for item in pending_jobs:
        gpus = item[0] if isinstance(item, (tuple, list)) else item
        share = share_of.get(gpus)
        if share is None:
            share = share_of[gpus] = _job_share(gpus, weights, categories)
        shares.append(share)
    return QueueShares(shares, [s * s for s in shares])


def jain_with_candidate(
    queue: QueueShares,
    candidate_gpus: int,
    weights: Sequence[float],
    categories: Categories,
    orig_gpus: int | None = None,
) -> float:
    """:func:`weighted_jain_per_job` from the queue's part (:func:`queue_shares`) and one candidate size."""
    share = _job_share(candidate_gpus, weights, categories, orig_gpus)
    # Built-in sum() over the same values in the same order as one list of all shares. Since Python 3.12 sum() is
    # compensated, so "sum of the queue + share" could round differently.
    sum_shares = sum(chain(queue.shares, (share,)))
    sum_squares = sum(chain(queue.squares, (share * share,)))
    if sum_squares == 0:
        return 1.0
    n = len(queue.shares) + 1
    return min(1.0, (sum_shares ** 2) / (n * sum_squares))  # rounding can give 1.0000000000000002


def compute_scaled_duration_s(duration_s: float, old_gpus: int, new_gpus: int) -> float:
    """Duration of a job resized from ``old_gpus`` to ``new_gpus``: ``duration_s * old_gpus / new_gpus``.

    Linear scaling (GPU-time conserved), not rounded, like the service's ``est_duration_linear_s``; a job never
    drops below 1s.
    """
    return max(1.0, duration_s * old_gpus / new_gpus)


def _fits_evenly(gpus: int, capacities: Sequence[int]) -> bool:
    """True if ``gpus`` split evenly over these nodes fits each node.

    ``capacities`` must be sorted largest first: the first ``gpus % len(capacities)`` nodes get one GPU
    more than the rest, so the biggest nodes take the biggest shares.
    """
    share, extra = divmod(gpus, len(capacities))
    return all(
        capacity >= share + (1 if position < extra else 0)
        for position, capacity in enumerate(capacities)
    )


def resized_nodes(nodes: int, gpus: int, node_capacities: Sequence[int]) -> int:
    """Node count for a job resized to ``gpus``: its requested ``nodes``, increased until the job fits.

    A consolidated job splits its GPUs evenly over that many nodes. The request is first limited to at most
    ``gpus`` nodes. When all nodes have the same size that is simply ``ceil(gpus / node_gpus)`` nodes at
    least, and at most every node. Otherwise this returns the first node count whose split fits on the
    largest nodes of the cluster, or the starting count if even all nodes are not enough.
    """
    start = max(1, min(nodes, gpus))
    if len(set(node_capacities)) == 1:  # homogeneous cluster
        return min(len(node_capacities), max(start, math.ceil(gpus / node_capacities[0])))
    largest_first = sorted(node_capacities, reverse=True)
    for count in range(start, len(largest_first) + 1):
        if _fits_evenly(gpus, largest_first[:count]):
            return count
    return start


class BaseAdmission:
    """Base class for stateful admission policies."""

    # Attribute names :meth:`for_queue` shares between the per-VC copies (and the parent) instead of copying: clients and
    # the per-job records read after the run. A subclass lists its own; :meth:`for_queue` joins those of all base classes.
    shared_across_queues: tuple[str, ...] = ("jain_trace", "jain_sum", "queue_snapshots")

    def nodes_after_admit(self, idx: int, nodes: int, gpus: int, node_capacities: Sequence[int]) -> int:
        """Node count of job ``idx`` that asked for ``nodes`` and now runs with ``gpus`` GPUs."""
        return resized_nodes(nodes, gpus, node_capacities)

    def __init__(
        self,
        base_threshold_s: float = DEFAULT_BASE_THRESHOLD_S,
        categories: Categories | None = None,
        dominant_share: float | None = None,
        percentile: float | None = None,
        trigger_overtaken: int | None = None,
        trigger_hol_blocked_jobs: int | None = None,
        continuous: bool = False,
    ) -> None:
        if base_threshold_s <= 0:
            raise ValueError(f"base_threshold_s must be > 0, got {base_threshold_s}")
        if dominant_share is None:
            dominant_share = DEFAULT_DOMINANT_SHARE
        if not 0 < dominant_share <= 1:
            raise ValueError(f"dominant_share must be in (0, 1], got {dominant_share}")
        if percentile is None:
            percentile = DEFAULT_PERCENTILE
        if not 0 < percentile <= 100:
            raise ValueError(f"percentile must be in (0, 100], got {percentile}")
        self.percentile = percentile
        self.base_threshold_s = base_threshold_s
        self.dominant_share = dominant_share
        self.trigger_overtaken = DEFAULT_OVERTAKEN if trigger_overtaken is None else trigger_overtaken
        self.trigger_hol_blocked_jobs = trigger_hol_blocked_jobs
        self.categories = categories or Categories.from_mapping(DEFAULT_CATEGORIES)
        # True: the policy acts on every arriving job, whether or not a category is starved. The weights and the
        # dominant category are still refreshed at every arrival.
        self.continuous = continuous
        self.policy_action_enabled = continuous
        self.dominant_category: str | None = None
        self.dominant_category_idx: int | None = None
        self.weights: list[float] = [1.0 / len(self.categories)] * len(self.categories)
        # One independent policy per queue (VC) when the kernel runs one queue per VC (``vc_queues``);
        # filled by the kernel through :meth:`for_queue`, keyed by VC label. Empty for single-queue runs.
        self.queue_policies: dict[str, BaseAdmission] = {}
        # One point per job that entered the queue: (time_s, job idx, queue length incl. the job, Jain index).
        # None: the points are not kept (it grows with the jobs), only ``jain_sum`` for the average.
        self.jain_trace: list[tuple[float, int, int, float]] | None = []
        self.jain_sum = JainSum()
        # False: skip the per-job records read only by the details JSON (e.g. the fair-gpu Jain indexes and weights)
        self.record_details = True
        # Queue state at each submission, filled only when set to a list (``enable_queue_snapshots``): dicts with
        # time_s, job_idx, queue (queued jobs' (category, gpus), newest first) and the job's before/after values
        self.queue_snapshots: list[dict[str, Any]] | None = None

    @property
    def queue_snapshots_enabled(self) -> bool:
        """True when the run records queue snapshots (``enable_queue_snapshots``), which can be large."""
        return self.queue_snapshots is not None

    def record_fairness(
        self, now: float, idx: int, gpus: int, queued_gpus: Sequence[int], orig_gpus: int | None = None
    ) -> None:
        """Record the per-job weighted Jain index of the queue ``queued_gpus`` plus job ``idx`` (``gpus`` GPUs) entering it at ``now``.

        ``orig_gpus`` is the job's size before the admission policy (default: ``gpus``); with queue snapshots enabled
        it is recorded together with the queue (``queued_gpus`` is oldest first) and the before/after values.
        """
        jain = weighted_jain_per_job(queued_gpus, gpus, self.weights, self.categories)
        self.jain_sum.add(jain)
        if self.jain_trace is not None:
            self.jain_trace.append((now, idx, len(queued_gpus) + 1, jain))
        if self.queue_snapshots is not None:
            orig = gpus if orig_gpus is None else orig_gpus
            jain_before = jain if orig == gpus else weighted_jain_per_job(queued_gpus, orig, self.weights, self.categories)
            self.queue_snapshots.append({
                "time_s": now,
                "job_idx": idx,
                "queue": [(self.categories.name(g), g) for g in reversed(list(queued_gpus))],
                "orig_category": self.categories.name(orig),
                "orig_gpus": orig,
                "orig_jain": jain_before,
                "new_category": self.categories.name(gpus),
                "new_gpus": gpus,
                "new_jain": jain,
            })

    def for_queue(self, key: str) -> BaseAdmission:
        """A fresh policy for one queue (VC) of a multi-queue run: a deep copy with its own state.

        The copy has its own starvation switch, weights, dominant category and (for halt policies) halted
        queue, so one VC's starvation never halts or re-sizes another VC's jobs. ``queue_policies`` is not
        copied (the copy starts with none). Attributes that cannot be deep-copied (e.g. an HTTP client
        holding an ``SSLContext``) and those named in ``shared_across_queues`` are shared with this policy,
        not copied, so they must not hold per-queue state. The per-job records a subclass keeps for the results
        (e.g. ``resizes``) are listed there: every job belongs to exactly one queue, so all copies write
        into the one object the parent exposes.
        """
        memo: dict[int, Any] = {id(self.queue_policies): {}}
        shared_names = {name for cls in type(self).__mro__ for name in vars(cls).get("shared_across_queues", ())}
        for name, value in vars(self).items():
            if name == "queue_policies":
                continue
            if name not in shared_names:
                try:
                    copy.deepcopy(value)
                    continue
                except Exception:  # not copyable (SSLContext, lock, socket, ...): share it
                    pass
            memo[id(value)] = value  # deepcopy returns the memoised object itself: shared, not copied
        return copy.deepcopy(self, memo)

    def check_starvation(self, now: float, pending: Sequence[Any]) -> None:
        """Backfill starvation check: update the switch and weights from the pending queue (called at every admit).

        A category is starved when its wait exceeds its threshold, it holds ``dominant_share`` of the waiting
        and its overtaken percentile reaches ``trigger_overtaken``; the dominant category is the first such one.
        ``pending`` is a sequence of ``(gpus, submit_s, overtaken)``.
        """
        self._check_dominant_category(now, pending, self._overtaken_by_per_category(pending), self.trigger_overtaken)

    def check_hol_blocking(self, now: float, pending: Sequence[Any]) -> None:
        """FCFS head-of-line blocking check: update the switch and weights from the pending queue (called at every admit).

        Same rule as :meth:`check_starvation`, with the head-of-line blocked jobs percentile (jobs queued behind
        each pending job) in place of the overtaken percentile, and ``trigger_hol_blocked_jobs`` (optional) as its
        trigger. ``pending`` is a sequence of ``(gpus, submit_s)``, in queue order.
        """
        self._check_dominant_category(now, pending, self._hol_blocked_per_category(pending), self.trigger_hol_blocked_jobs)

    def _check_dominant_category(
        self, now: float, pending: Sequence[Any], trigger_metric: Sequence[float], trigger: float | None
    ) -> None:
        """Shared starvation rule: update the switch and weights, then pick the dominant category.

        A category is starved when its percentile wait exceeds its threshold, it holds ``dominant_share`` of the
        waiting and, if ``trigger`` is defined, its ``trigger_metric`` (percentile per category) reaches it. The
        dominant category is the first such one.
        """
        p90_waits = self._update_weights(now, pending)
        total_wait = sum(p90_waits)
        starved_indices = [
            idx
            for idx in range(len(self.categories))
            if p90_waits[idx] > self.threshold_s(idx)
            and (trigger is None or trigger_metric[idx] >= trigger)
            and (p90_waits[idx] / total_wait if total_wait > 0 else 0.0) >= self.dominant_share
        ]
        self._set_dominant_category(starved_indices[0] if starved_indices else None)

    def _update_weights(self, now: float, pending: Sequence[Any]) -> list[float]:
        """Refresh the epsilon-smoothed weights from the pending queue; returns the percentile wait per category."""
        p90_waits = self._p90_waits_per_category(now, pending)
        # weight_c = (queue_time_c + epsilon) / sum(queue_time_k + epsilon), with the same epsilon
        # (base_threshold_s) for every category
        smoothed = [w + self.base_threshold_s for w in p90_waits]
        sum_smoothed = sum(smoothed)
        self.weights = [s / sum_smoothed if sum_smoothed > 0 else 1.0 / len(self.categories) for s in smoothed]
        return p90_waits

    def _set_dominant_category(self, idx: int | None) -> None:
        """Switch the policy action on for the dominant category ``idx``, or off when ``idx`` is None.

        With ``continuous`` the action stays on, and ``idx`` only records the dominant category.
        """
        self.policy_action_enabled = self.continuous or idx is not None
        self.dominant_category_idx = idx
        self.dominant_category = None if idx is None else self.categories.names[idx]

    def _p90_waits_per_category(self, now: float, pending: Sequence[Any]) -> list[float]:
        """``percentile`` of the queue time (``now - submit_s``) of the pending jobs of each category (0 if none wait)."""
        waits: list[list[float]] = [[] for _ in self.categories.names]
        index = self.categories.index
        for item in pending:
            waits[index(item[0])].append(now - item[1])
        return [percentile(category_waits, self.percentile) for category_waits in waits]

    def _overtaken_by_per_category(self, pending: Sequence[Any]) -> list[float]:
        """``percentile`` of overtaken count of the pending jobs of each category (0 if none wait or not tracked)."""
        skipped: list[list[float]] = [[] for _ in self.categories.names]
        index = self.categories.index
        for item in pending:
            if len(item) > 2:
                skipped[index(item[0])].append(float(item[2]))
        return [percentile(cat_skipped, self.percentile) if cat_skipped else 0.0 for cat_skipped in skipped]

    def _hol_blocked_per_category(self, pending: Sequence[Any]) -> list[float]:
        """``percentile`` of jobs queued behind each pending job of each category (0 if none wait)."""
        blocked: list[list[float]] = [[] for _ in self.categories.names]
        n_pending = len(pending)
        index = self.categories.index
        for i, item in enumerate(pending):
            blocked[index(item[0])].append(float(n_pending - 1 - i))
        return [percentile(cat_blocked, self.percentile) if cat_blocked else 0.0 for cat_blocked in blocked]

    def threshold_s(self, category_idx: int) -> float:
        """Queue time a category's percentile wait must exceed to count as starved.

        Grows with the job size: ``base_threshold_s`` times the category's upper GPU bound (twice the previous bound
        for the unbounded last category), so bigger jobs are allowed to wait proportionally longer.
        """
        return self.base_threshold_s * self.categories.upper_bound(category_idx)

    def _dominant_starved_category_idx(self, p90_waits: Sequence[float], shares: Sequence[float]) -> int | None:
        """Index of the category that waits longer than its :meth:`threshold_s` and holds ``dominant_share`` of the waiting."""
        candidates = [
            (idx, p90_wait, share)
            for idx, (p90_wait, share) in enumerate(zip(p90_waits, shares))
            if p90_wait > self.threshold_s(idx) and share >= self.dominant_share
        ]
        if not candidates:
            return None
        return max(candidates, key=lambda t: (t[2], t[1]))[0]

    def _has_dominant_starved_category(self, p90_waits: Sequence[float], shares: Sequence[float]) -> bool:
        """True if one category waits longer than its :meth:`threshold_s` and holds ``dominant_share`` of the waiting."""
        return self._dominant_starved_category_idx(p90_waits, shares) is not None
