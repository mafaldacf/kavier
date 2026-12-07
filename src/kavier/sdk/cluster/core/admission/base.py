"""Shared types, constants, pure functions, and base class for admission policies."""

from __future__ import annotations

import copy
import math
from bisect import bisect_left
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, NamedTuple

DEFAULT_MAX_GROWTH_FACTOR = -1  # max growth factor (-1 = only cluster capacity)
DEFAULT_PERCENTILE = 90.0  # percentile (0-100] of the pending queue time used by the policy
DEFAULT_BASE_THRESHOLD_S = 10.0  # starvation threshold per GPU of the category's upper bound (s)
DEFAULT_DOMINANT_SHARE = 0.75  # dominant share of total queue time (at least 75%)
DEFAULT_OVERTAKEN = 5  # starvation threshold for number of newer jobs started ahead (backfill only)
DEFAULT_ALPHA = 0.3  # balance: 0.0 = pure Jain fairness, 1.0 = max throughput gain

# name -> inclusive upper bound of GPUs; the last category must be unbounded (None). Order = ascending.
DEFAULT_CATEGORIES: dict[str, int | None] = {
    "XS": 2,
    "S": 8,
    "M": 16,
    "L": 32,
    "XL": None,
}


@dataclass(frozen=True)
class Categories:
    """Job categories by GPU count: ``names[i]`` covers ``bounds[i-1] < gpus <= bounds[i]``; the last is unbounded."""

    names: tuple[str, ...]
    bounds: tuple[int, ...]  # inclusive upper bound of every category but the last

    @classmethod
    def from_mapping(cls, spec: Mapping[str, int | None]) -> Categories:
        """Build from ``{name: max_gpus}`` in ascending order; the last entry's ``max_gpus`` must be ``None``."""
        if not isinstance(spec, Mapping) or not spec:
            raise ValueError("admission categories must be a non-empty mapping of name: max_gpus")
        names = tuple(str(name) for name in spec)
        limits = list(spec.values())
        if limits[-1] is not None:
            raise ValueError(f"the last admission category ({names[-1]!r}) must have no upper bound (null)")
        previous = 0
        for name, limit in zip(names, limits[:-1]):
            if isinstance(limit, bool) or not isinstance(limit, int) or limit <= previous:
                raise ValueError(
                    f"admission category {name!r}: max_gpus must be an integer greater than the previous "
                    f"category's ({previous}), got {limit!r}"
                )
            previous = limit
        return cls(names, tuple(limits[:-1]))  # type: ignore[arg-type]  # validated above

    def index(self, gpus: int) -> int:
        """Index of the category of a ``gpus``-GPU job."""
        return bisect_left(self.bounds, gpus)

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

    gpus: int  # the count the policy picks under its limits (growth cap, ``min_gpus``)
    jain_index: float  # Jain index of ``gpus``
    nodes: int  # nodes the policy gives the job at ``gpus``
    target: int  # the best count if nothing limited the job (only the cluster capacity)
    targets_by_fairness: list[FairnessCandidates]  # every count within the limits, best Jain index first


class Recommendation(NamedTuple):
    """A recommended size for a job, made for the GPU count ``target_gpu`` the policy picked under its limits."""

    target_gpu: int  # the policy's constrained choice (growth cap, min_gpus) the recommendation was made for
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
) -> float:
    """Jain's fairness index over the shares of all N pending jobs, including the arriving job at candidate size.

    share_j = pending_gpus_j / weight_{c(j)}
    Jain = (sum(shares))^2 / (N * sum(shares^2))
    """
    all_gpus: list[int] = []
    for item in pending_jobs:
        if isinstance(item, (tuple, list)):
            all_gpus.append(item[0])
        else:
            all_gpus.append(item)
    all_gpus.append(candidate_gpus)

    shares: list[float] = []
    for g in all_gpus:
        w = weights[categories.index(g)] if weights else 1.0
        shares.append(g / w if w > 0 else g / 1e-12)
    n = len(shares)
    if n == 0:
        return 1.0
    sum_shares = sum(shares)
    sum_squares = sum(s * s for s in shares)
    if sum_squares == 0:
        return 1.0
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
    shared_across_queues: tuple[str, ...] = ()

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
        self.categories = categories or Categories.from_mapping(DEFAULT_CATEGORIES)
        self.policy_action_enabled = False
        self.dominant_category: str | None = None
        self.dominant_category_idx: int | None = None
        self.weights: list[float] = [1.0 / len(self.categories)] * len(self.categories)
        # One independent policy per queue (VC) when the kernel runs one queue per VC (``vc_queues``);
        # filled by the kernel through :meth:`for_queue`, keyed by VC label. Empty for single-queue runs.
        self.queue_policies: dict[str, BaseAdmission] = {}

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

    def check_starvation(self, now: float, pending: Sequence[Any], is_backfill: bool = False) -> None:
        """Update the switch and weights from the pending queue times (called at every admit).

        ``pending`` is a sequence of pending jobs, either ``(gpus, submit_s)`` or ``(gpus, submit_s, overtaken)``.
        """
        p90_waits = self._p90_waits_per_category(now, pending)
        thresholds = [self.threshold_s(idx) for idx in range(len(self.categories))]

        # Epsilon-smoothed weights: weight_c = (queue_time_c + epsilon) / sum(queue_time_k + epsilon),
        # with the same epsilon (base_threshold_s) for every category
        epsilon = self.base_threshold_s
        smoothed = [w + epsilon for w in p90_waits]
        sum_smoothed = sum(smoothed)
        self.weights = [s / sum_smoothed if sum_smoothed > 0 else 1.0 / len(self.categories) for s in smoothed]

        total_wait = sum(p90_waits)
        queue_time_shares = [w / total_wait if total_wait > 0 else 0.0 for w in p90_waits]

        # Overtaken percentile per category (backfill only)
        overtaken_per_cat = self._overtaken_per_category(pending) if is_backfill else [0.0] * len(self.categories)

        starved_indices = [
            idx
            for idx in range(len(self.categories))
            if p90_waits[idx] > thresholds[idx]
            and (not is_backfill or overtaken_per_cat[idx] >= self.trigger_overtaken)
            and queue_time_shares[idx] >= self.dominant_share
        ]

        if starved_indices:
            self.policy_action_enabled = True
            self.dominant_category_idx = starved_indices[0]
            self.dominant_category = self.categories.names[starved_indices[0]]
        else:
            self.policy_action_enabled = False
            self.dominant_category_idx = None
            self.dominant_category = None

    def _p90_waits_per_category(self, now: float, pending: Sequence[Any]) -> list[float]:
        """``percentile`` of the queue time (``now - submit_s``) of the pending jobs of each category (0 if none wait)."""
        waits: list[list[float]] = [[] for _ in self.categories.names]
        for item in pending:
            gpus = item[0]
            submit_s = item[1]
            waits[self.categories.index(gpus)].append(now - submit_s)
        return [percentile(category_waits, self.percentile) for category_waits in waits]

    def _overtaken_per_category(self, pending: Sequence[Any]) -> list[float]:
        """``percentile`` of overtaken count of the pending jobs of each category (0 if none wait or not tracked)."""
        skipped: list[list[float]] = [[] for _ in self.categories.names]
        for item in pending:
            if len(item) > 2:
                gpus = item[0]
                skipped_val = float(item[2])
                skipped[self.categories.index(gpus)].append(skipped_val)
        return [percentile(cat_skipped, self.percentile) if cat_skipped else 0.0 for cat_skipped in skipped]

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