"""Admission policies for cluster job scheduling.

Stdlib-only (the kernels in :mod:`kavier.sdk.cluster.core.engine` import it).

*Categories.* Jobs are grouped by GPU count into configurable categories (:class:`Categories`). The
default is XS (1-2), S (3-8), M (9-16), L (17-32) and XL (> 32).

*Weights* (Part 1). Every ``period_s`` the policy takes the p90 of the accumulated queue time
(``now - submit_s``) of the pending jobs of each category. When a category's p90 exceeds ``threshold_s``
and its share of the summed p90 queue time is at least ``DOMINANT_SHARE`` (50%), the policy switches
``policy_action_enabled`` on (and off again once no category does), records that dominant starved
category, and sets each category's weight to its share of the summed p90 queue time, so the category that
waits the most weighs the most. A category with no waiting job has weight 0.

*Job Resize Policy* (:class:`AdmissionPolicyJobResize`, ``job-resize``). On every job arrival, while
``policy_action_enabled`` is on, the job's GPU count is replaced by the candidate ``g`` (``floor .. 2x`` the
original) that maximises the weighted Jain index of the per-category GPU allocation of the cluster
(pending + running) plus the job at ``g``. Duration scales inversely with GPU count (``new = old * old_gpus /
new_gpus``, rounded to whole seconds).

*Halt Policy* (:class:`AdmissionPolicyJobHalt`, ``job-halt``). While ``policy_action_enabled`` is on, newly
submitted jobs whose category is different from the dominant starved category are halted (held back from
entering the queue) until ``policy_action_enabled`` becomes false again.
"""

from __future__ import annotations

import math
from bisect import bisect_left
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import NamedTuple

MAX_GROWTH_FACTOR = -1  # a job may at most double its GPUs
# When True and the best count (``target_gpu``) is above what the growth limit allows, the job grows to the
# most it may (the count closest to the target) instead of the best count it can reach by the Jain index.
GROW_TO_CEILING_WHEN_CAPPED = True
# Treat the dominant starved category's weight as a floor rather than an equilibrium: its x_c is not penalized
# for exceeding the target.
ONE_SIDED_DOMINANT_PENALTY = True
DEFAULT_THRESHOLD_S = 5 * 60.0  # p90 queue time that switches the policy on
DOMINANT_SHARE = 0.75  # ...and the share of the summed p90 queue time that category must hold
DEFAULT_PERIOD_S = 5.0  # how often the weights are refreshed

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

    def __len__(self) -> int:
        return len(self.names)


class Resize(NamedTuple):
    """One admission decision that changed a job: GPUs and duration before and after."""

    orig_gpus: int
    orig_duration_s: float
    new_gpus: int
    new_duration_s: float


def p90(values: Sequence[float]) -> float:
    """Nearest-rank 90th percentile (``0.0`` for an empty sequence)."""
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[math.ceil(0.9 * len(ordered)) - 1]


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
    return sum(shares) ** 2 / (len(shares) * squares)


def _scaled_duration_s(duration_s: float, old_gpus: int, new_gpus: int) -> float:
    """Duration of a job resized from ``old_gpus`` to ``new_gpus``.

    Linear scaling (GPU-time conserved up to rounding), rounded to whole seconds; a job never drops to 0s.
    """
    return float(max(1, round(duration_s * old_gpus / new_gpus)))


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

    def __init__(
        self,
        threshold_s: float = DEFAULT_THRESHOLD_S,
        period_s: float = DEFAULT_PERIOD_S,
        categories: Categories | None = None,
    ) -> None:
        if threshold_s <= 0:
            raise ValueError(f"threshold_s must be > 0, got {threshold_s}")
        if period_s <= 0:
            raise ValueError(f"period_s must be > 0, got {period_s}")
        self.threshold_s = threshold_s
        self.period_s = period_s
        self.categories = categories or Categories.from_mapping(DEFAULT_CATEGORIES)
        self.policy_action_enabled = False
        self.dominant_category: str | None = None
        self.dominant_category_idx: int | None = None
        self.weights: list[float] = [1.0] * len(self.categories)
        self._last_refresh_s: float | None = None

    def refresh(self, now: float, pending: Sequence[tuple[int, float]]) -> None:
        """Periodic step: update the switch and weights from the pending queue times.

        ``pending`` is ``(gpus, submit_s)`` of every pending job. Does nothing when less than
        ``period_s`` has passed since the last refresh.
        """
        if self._last_refresh_s is not None and now - self._last_refresh_s < self.period_s:
            return
        self._last_refresh_s = now
        p90_waits = self._p90_waits_per_category(now, pending)
        total = sum(p90_waits)
        shares = [w / total if total > 0 else 0.0 for w in p90_waits]
        starved_idx = self._dominant_starved_category_idx(p90_waits, shares)
        if starved_idx is not None:
            self.policy_action_enabled = True
            self.dominant_category_idx = starved_idx
            self.dominant_category = self.categories.names[starved_idx]
            self.weights = shares
        else:
            self.policy_action_enabled = False
            self.dominant_category_idx = None
            self.dominant_category = None
            if total > 0:
                self.weights = shares

    def _p90_waits_per_category(self, now: float, pending: Sequence[tuple[int, float]]) -> list[float]:
        """p90 of the queue time (``now - submit_s``) of the pending jobs of each category (0 if none wait)."""
        waits: list[list[float]] = [[] for _ in self.categories.names]
        for gpus, submit_s in pending:
            waits[self.categories.index(gpus)].append(now - submit_s)
        return [p90(category_waits) for category_waits in waits]

    def _dominant_starved_category_idx(self, p90_waits: Sequence[float], shares: Sequence[float]) -> int | None:
        """Index of the category that waits longer than ``threshold_s`` and holds ``DOMINANT_SHARE`` of the waiting."""
        candidates = [
            (idx, p90_wait, share)
            for idx, (p90_wait, share) in enumerate(zip(p90_waits, shares))
            if p90_wait > self.threshold_s and share >= DOMINANT_SHARE
        ]
        if not candidates:
            return None
        return max(candidates, key=lambda t: (t[2], t[1]))[0]

    def _has_dominant_starved_category(self, p90_waits: Sequence[float], shares: Sequence[float]) -> bool:
        """True if one category waits longer than ``threshold_s`` and holds ``DOMINANT_SHARE`` of the waiting."""
        return self._dominant_starved_category_idx(p90_waits, shares) is not None


class AdmissionPolicyJobResize(BaseAdmission):
    """Job resize admission policy (job-resize): re-sizes each newly-submitted job to keep GPU allocation fair."""

    def __init__(
        self,
        threshold_s: float = DEFAULT_THRESHOLD_S,
        period_s: float = DEFAULT_PERIOD_S,
        categories: Categories | None = None,
        min_gpus: Mapping[int, int] | None = None,
        cluster_capacity_gpus: int | None = None,
    ) -> None:
        super().__init__(threshold_s=threshold_s, period_s=period_s, categories=categories)
        self.min_gpus: Mapping[int, int] = min_gpus or {}  # job idx -> fewest GPUs that avoid OOM (known jobs only)
        # total GPUs of the cluster: a job never grows beyond it (None = no limit)
        self.cluster_capacity_gpus = cluster_capacity_gpus
        self.resizes: dict[int, Resize] = {}  # job idx -> its resize (only jobs that were changed)
        # job idx -> {candidate GPU count: weighted Jain index} for every count considered (only resized jobs)
        self.jain_index_before: dict[int, float] = {}  # job idx -> index with the job at its original GPU count
        self.jain_index: dict[int, float] = {}  # job idx -> index with the job at its new GPU count
        # job idx -> {category name: weight} that index was computed with (only resized jobs)
        self.jain_weights: dict[int, dict[str, float]] = {}  # only the categories with weight > 0
        self.target_gpus: dict[int, int] = {}  # job idx -> best GPU count with no limit at all (resized jobs)
        self.capped_reasons: dict[int, str] = {}  # job idx -> what kept the job from its target (resized jobs)

    def admit(
        self,
        now: float,
        idx: int,
        gpus: int,
        duration_s: float,
        pending: Sequence[tuple[int, float]],
        running: Sequence[int],
        feasible: Callable[[int], bool],
    ) -> tuple[int, float]:
        """Return the ``(gpus, duration_s)`` the job ``idx`` arriving at ``now`` should run with.

        ``pending`` is ``(gpus, submit_s)`` of the jobs already queued, ``running`` the GPU count of
        each running job. ``feasible`` is accepted for the callers' sake but ignored: the cluster size and
        the job's VC quota do not cap the choice. A changed job is recorded in :attr:`resizes`. A job with
        an entry in :attr:`min_gpus` is never shrunk below it; one without may shrink down to 1 GPU. With
        ``GROW_TO_CEILING_WHEN_CAPPED`` a job whose best count (``target_gpu``) is above what the growth limit
        allows gets the most it may grow to.
        """
        self.refresh(now, pending)
        if not self.policy_action_enabled:
            return gpus, duration_s
        base = self._allocated_per_category(pending, running)
        target = self._target_gpus(gpus, base)
        ceiling = self._ceiling(gpus)
        if GROW_TO_CEILING_WHEN_CAPPED and gpus < ceiling < target:  # growth limit stops it: get as close as allowed
            best, best_score = ceiling, self._jain_with(base, ceiling)
        else:
            best, best_score = self._best_gpus(idx, gpus, base)
        if best == gpus:
            return gpus, duration_s
        new_duration_s = _scaled_duration_s(duration_s, gpus, best)
        self.resizes[idx] = Resize(gpus, duration_s, best, new_duration_s)
        self.jain_index_before[idx] = self._jain_with(base, gpus)
        self.jain_index[idx] = best_score
        self.jain_weights[idx] = {name: w for name, w in zip(self.categories.names, self.weights) if w > 0}
        self.target_gpus[idx] = target
        self.capped_reasons[idx] = self._capped_reason(idx, gpus, target)
        return best, new_duration_s

    def _allocated_per_category(self, pending: Sequence[tuple[int, float]], running: Sequence[int]) -> list[float]:
        """GPUs allocated to each category by the pending jobs (``(gpus, submit_s)``) and the running jobs."""
        allocated = [0.0] * len(self.categories)
        for pending_gpus, _ in pending:
            allocated[self.categories.index(pending_gpus)] += pending_gpus
        for running_gpus in running:
            allocated[self.categories.index(running_gpus)] += running_gpus
        return allocated

    def _jain_with(self, base: Sequence[float], gpus: int) -> float:
        """Weighted Jain index of ``base`` (the per-category allocation without the job) plus a ``gpus``-GPU job."""
        allocated = list(base)
        allocated[self.categories.index(gpus)] += gpus
        one_sided = max(range(len(self.weights)), key=self.weights.__getitem__) if ONE_SIDED_DOMINANT_PENALTY else None
        return weighted_jain(allocated, self.weights, one_sided)

    def _best_gpus(self, idx: int, gpus: int, base: Sequence[float]) -> tuple[int, float]:
        """The GPU count in ``floor .. 2x gpus`` that maximises the weighted Jain index of ``base`` plus the job.

        ``base`` is the per-category allocation without the job. Ties keep the count closest to the original
        ``gpus``. Also returns the Jain index of the chosen count.
        """
        floor = self._floor(idx, gpus)
        return self._pick(gpus, base, range(floor, self._ceiling(gpus) + 1))

    def _ceiling(self, gpus: int) -> int:
        """Most GPUs a ``gpus``-GPU job may grow to: ``MAX_GROWTH_FACTOR`` times, within the cluster capacity.

        With ``MAX_GROWTH_FACTOR == -1`` there is no growth limit and only the cluster capacity bounds it.
        """
        if MAX_GROWTH_FACTOR == -1:
            if self.cluster_capacity_gpus is None:
                raise ValueError("MAX_GROWTH_FACTOR = -1 (no growth limit) needs cluster_capacity_gpus")
            return max(gpus, self.cluster_capacity_gpus)
        ceiling = MAX_GROWTH_FACTOR * gpus
        if self.cluster_capacity_gpus is None:
            return ceiling
        return max(gpus, min(ceiling, self.cluster_capacity_gpus))

    def _floor(self, idx: int, gpus: int) -> int:
        """Fewest GPUs job ``idx`` may shrink to: its ``min_gpus`` (else 1), never above its request."""
        return min(gpus, max(1, self.min_gpus.get(idx, 1)))

    def _pick(self, gpus: int, base: Sequence[float], candidates: Iterable[int]) -> tuple[int, float]:
        """The candidate with the best Jain index and its score; ties keep the count closest to ``gpus``.

        Candidates in a category with weight 0 are not considered (the index ignores that category). The
        original ``gpus`` is always a candidate.
        """
        best, best_score = gpus, -1.0
        weighted = [c for c in set(candidates) if self.weights[self.categories.index(c)] > 0]
        for candidate in sorted({*weighted, gpus}):
            score = self._jain_with(base, candidate)
            if score > best_score + 1e-12 or (
                abs(score - best_score) <= 1e-12 and abs(candidate - gpus) < abs(best - gpus)
            ):
                best, best_score = candidate, score
        return best, best_score

    def _target_gpus(self, gpus: int, base: Sequence[float]) -> int:
        """The best GPU count if nothing limited the job: no growth cap, no ``min_gpus`` floor.

        GPU counts are powers of 2 and only the cluster capacity bounds them, so try every power of 2 up to
        the capacity and pick the one with the best fairness index.
        """
        if self.cluster_capacity_gpus is None:
            raise ValueError("cluster_capacity_gpus must be set")
        if gpus > self.cluster_capacity_gpus:
            raise ValueError(f"job GPUs ({gpus}) exceed cluster capacity ({self.cluster_capacity_gpus})")
        # All powers of 2 up to the capacity, e.g. capacity 100 (7 bits) -> {1, 2, 4, 8, 16, 32, 64}.
        # ``1 << e`` is 2**e; ``bit_length()`` is floor(log2(capacity)) + 1, so ``range`` stops at the largest
        # power of 2 that still fits in the capacity.
        candidates = {1 << e for e in range(self.cluster_capacity_gpus.bit_length())}
        return self._pick(gpus, base, candidates)[0]

    def _capped_reason(self, idx: int, gpus: int, target: int) -> str:
        """Why job ``idx`` did not get ``target`` GPUs: the first limit it breaks, else ``"none"``."""
        if target < self._floor(idx, gpus):
            return "min_gpus"
        if MAX_GROWTH_FACTOR != -1 and target > MAX_GROWTH_FACTOR * gpus:
            return "growth_limit"
        return "none"


class AdmissionPolicyJobHalt(BaseAdmission):
    """Job halt admission policy (job-halt): halts newly-submitted jobs whose category is different
    from the dominant starved category while policy_action_enabled is True.
    """

    def __init__(
        self,
        threshold_s: float = DEFAULT_THRESHOLD_S,
        period_s: float = DEFAULT_PERIOD_S,
        categories: Categories | None = None,
    ) -> None:
        super().__init__(threshold_s=threshold_s, period_s=period_s, categories=categories)
        self.halted_indices: set[int] = set()  # indices of all jobs that were halted
        self.halted_queue: list[tuple] = []  # jobs currently held back from entering the queue
        self.halted_at_s: dict[int, float] = {}  # job idx -> when it was halted (only halted jobs)
        self.halted_by: dict[int, str] = {}  # job idx -> dominant starved category at that moment (halted jobs)
        self.released_at_s: dict[int, float] = {}  # job idx -> when it was released to the queue (halted jobs)

    def should_halt(self, idx: int, gpus: int) -> bool:
        """True if the job should be halted instead of entering the queue."""
        if not self.policy_action_enabled or self.dominant_category is None:
            return False
        job_category = self.categories.name(gpus)
        return job_category != self.dominant_category

    def halt(self, row: tuple, now: float) -> None:
        """Record and buffer a job halted at ``now``."""
        self.halted_indices.add(row[0])
        self.halted_at_s[row[0]] = now
        self.halted_by[row[0]] = self.dominant_category or ""
        self.halted_queue.append(row)

    def release_halted(self, now: float) -> list[tuple]:
        """Release all buffered halted jobs to enter the queue at ``now`` (none while the policy action is enabled)."""
        if self.policy_action_enabled:
            return []
        released = list(self.halted_queue)
        for row in released:
            self.released_at_s[row[0]] = now
        self.halted_queue.clear()
        return released

    def admit(
        self,
        now: float,
        idx: int,
        gpus: int,
        duration_s: float,
        pending: Sequence[tuple[int, float]],
        running: Sequence[int],
        feasible: Callable[[int], bool],
    ) -> tuple[int, float]:
        """Admit method for AdmissionPolicyJobHalt (jobs are not resized)."""
        self.refresh(now, pending)
        return gpus, duration_s


# Aliases for backward compatibility
JobResizeAdmission = AdmissionPolicyJobResize
HaltAdmission = AdmissionPolicyJobHalt
JainFairnessAdmission = AdmissionPolicyJobResize
