"""Admission policies for cluster job scheduling.

Stdlib-only (the kernels in :mod:`kavier.sdk.cluster.core.engine` import it).

*Categories.* Jobs are grouped by GPU count into configurable categories (:class:`Categories`). The
default is XS (1-2), S (3-8), M (9-16), L (17-32) and XL (> 32).

*Weights* (Part 1). On every job arrival the policy takes the ``percentile`` (``DEFAULT_PERCENTILE``, p90) of the
accumulated queue time (``now - submit_s``) of the pending jobs of each category. When a category's percentile
exceeds its threshold (``base_threshold_s`` times its upper GPU bound, so it grows with the job size) and its
share of the summed percentile queue time is at least ``DEFAULT_DOMINANT_SHARE``
(75%), the policy switches ``policy_action_enabled`` on (and off again once no category does), records that
dominant starved category, and sets each category's weight to its share of the summed percentile queue time, so
the category that waits the most weighs the most. A category with no waiting job has weight 0.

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
from typing import Any, Literal, NamedTuple

DEFAULT_MAX_GROWTH_FACTOR = -1  # a job may at most double its GPUs
# When True and the best count (``target_gpu``) is above what the growth limit allows, the job grows to the
# most it may (the count closest to the target) instead of the best count it can reach by the Jain index.
DEFAULT_GROW_TO_CEILING_WHEN_CAPPED = True
# Treat the dominant starved category's weight as a floor rather than an equilibrium: its x_c is not penalized
# for exceeding the target.
DEFAULT_ONE_SIDED_DOMINANT_PENALTY = True
DEFAULT_PERCENTILE = 90.0  # percentile (0-100] of the pending queue time used by the policy
DEFAULT_BASE_THRESHOLD_S = 10.0  # percentile queue time that switches the policy on for the smallest category
DEFAULT_DOMINANT_SHARE = 0.75  # ...and the share of the summed percentile queue time that category must hold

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
class FairnessSpec:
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
    targets_by_fairness: list[FairnessSpec]  # every count within the limits, best Jain index first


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
    return sum(shares) ** 2 / (len(shares) * squares)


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

    def nodes_after_admit(self, idx: int, nodes: int, gpus: int, node_capacities: Sequence[int]) -> int:
        """Node count of job ``idx`` that asked for ``nodes`` and now runs with ``gpus`` GPUs."""
        return resized_nodes(nodes, gpus, node_capacities)

    def __init__(
        self,
        base_threshold_s: float = DEFAULT_BASE_THRESHOLD_S,
        categories: Categories | None = None,
        dominant_share: float | None = None,
        percentile: float | None = None,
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
        self.categories = categories or Categories.from_mapping(DEFAULT_CATEGORIES)
        self.policy_action_enabled = False
        self.dominant_category: str | None = None
        self.dominant_category_idx: int | None = None
        self.weights: list[float] = [1.0] * len(self.categories)

    def check_starvation(self, now: float, pending: Sequence[tuple[int, float]]) -> None:
        """Update the switch and weights from the pending queue times (called at every admit).

        ``pending`` is ``(gpus, submit_s)`` of every pending job.
        """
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
        """``percentile`` of the queue time (``now - submit_s``) of the pending jobs of each category (0 if none wait)."""
        waits: list[list[float]] = [[] for _ in self.categories.names]
        for gpus, submit_s in pending:
            waits[self.categories.index(gpus)].append(now - submit_s)
        return [percentile(category_waits, self.percentile) for category_waits in waits]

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


class AdmissionPolicyJobResize(BaseAdmission):
    """Job resize admission policy (job-resize): re-sizes each newly-submitted job to keep GPU allocation fair."""

    def __init__(
        self,
        base_threshold_s: float = DEFAULT_BASE_THRESHOLD_S,
        categories: Categories | None = None,
        min_gpus: Mapping[int, int] | None = None,
        cluster_capacity_gpus: int | None = None,
        file_recommendations: Mapping[int, Any] | None = None,
        service_recommend_fn: Callable[[Any], Any] | None = None,
        job_specs: Mapping[int, Mapping[str, Any]] | None = None,
        node_capacities: Sequence[int] | None = None,
        recommendations: Mapping[int, Any] | None = None,
        recommend: Callable[[Any], Any] | None = None,
        recommend_fn: Callable[[Any], Any] | None = None,
        dominant_share: float | None = None,
        max_growth_factor: int | None = None,
        grow_to_ceiling_when_capped: bool | None = None,
        one_sided_dominant_penalty: bool | None = None,
        percentile: float | None = None,
    ) -> None:
        super().__init__(
            base_threshold_s=base_threshold_s,
            categories=categories,
            dominant_share=dominant_share,
            percentile=percentile,
        )
        # None = the module default (the matching ``DEFAULT_*`` constant)
        self.max_growth_factor = DEFAULT_MAX_GROWTH_FACTOR if max_growth_factor is None else max_growth_factor
        if self.max_growth_factor != -1 and self.max_growth_factor < 1:
            raise ValueError(f"max_growth_factor must be -1 (no limit) or >= 1, got {self.max_growth_factor}")
        self.grow_to_ceiling_when_capped = (
            DEFAULT_GROW_TO_CEILING_WHEN_CAPPED if grow_to_ceiling_when_capped is None else grow_to_ceiling_when_capped
        )
        self.one_sided_dominant_penalty = (
            DEFAULT_ONE_SIDED_DOMINANT_PENALTY if one_sided_dominant_penalty is None else one_sided_dominant_penalty
        )
        self.min_gpus: Mapping[int, int] = min_gpus or {}  # job idx -> fewest GPUs that avoid OOM (known jobs only)
        # Offline recommendations map loaded from CSV (job_idx -> Recommendation)
        self.file_recommendations: Mapping[int, Any] = file_recommendations or recommendations or {}
        # Online dynamic recommendation callback (Request -> Recommendation | None)
        self.service_recommend_fn: Callable[[Any], Any] | None = service_recommend_fn or recommend_fn or recommend
        self.job_specs: Mapping[int, Mapping[str, Any]] = job_specs or {}
        self.node_capacities: tuple[int, ...] = tuple(node_capacities) if node_capacities else ()
        # idx of the jobs that were resized with a recommendation (for the details JSON)
        self.recommendation_used: set[int] = set()
        # idx of the jobs the policy wanted to resize but skipped because the service had no recommendation
        self.resize_skipped: set[int] = set()
        self.recommended_nodes: dict[int, int] = {}  # job idx -> recommended node count (used recommendations only)
        self.recommendation_source: dict[int, str] = {}  # job idx -> none | file | service | fallback
        self.recommendation_fallback_reason: dict[int, str] = {}  # job idx -> fallback reason
        self.recommendation_linear_estimates: dict[int, float] = {}  # job idx -> service's linear estimate
        # total GPUs of the cluster: a job never grows beyond it (None = no limit)
        self.cluster_capacity_gpus = cluster_capacity_gpus
        self.resizes: dict[int, Resize] = {}  # job idx -> its resize (only jobs that were changed)
        # job idx -> {candidate GPU count: weighted Jain index} for every count considered (only resized jobs)
        self.jain_index_before: dict[int, float] = {}  # job idx -> index with the job at its original GPU count
        self.jain_index: dict[int, float] = {}  # job idx -> index with the job at its new GPU count
        # job idx -> {category name: weight} that index was computed with (only resized jobs)
        self.jain_weights: dict[int, dict[str, float]] = {}  # only the categories with weight > 0
        self.target_gpus: dict[int, int] = {}  # job idx -> best GPU count with no limit at all (resized jobs)
        self.best_gpus: dict[int, int] = {}  # job idx -> GPU count the policy picked under its limits (resized jobs)
        self.best_nodes: dict[int, int] = {}  # job idx -> nodes the policy gives the job at ``best_gpus`` (resized jobs)
        # job idx -> every option the policy considered, best Jain index first
        self.targets_by_fairness: dict[int, list[FairnessSpec]] = {}
        self.capped_reasons: dict[int, str] = {}  # job idx -> what kept the job from its target (resized jobs)
        self._request_memo: dict[Any, tuple[Any, str | None]] = {}

    @property
    def recommendations(self) -> Mapping[int, Any]:
        return self.file_recommendations

    @recommendations.setter
    def recommendations(self, value: Mapping[int, Any]) -> None:
        self.file_recommendations = value or {}

    @property
    def recommend(self) -> Callable[[Any], Any] | None:
        return self.service_recommend_fn

    @recommend.setter
    def recommend(self, value: Callable[[Any], Any] | None) -> None:
        self.service_recommend_fn = value

    @property
    def recommend_fn(self) -> Callable[[Any], Any] | None:
        return self.service_recommend_fn

    @recommend_fn.setter
    def recommend_fn(self, value: Callable[[Any], Any] | None) -> None:
        self.service_recommend_fn = value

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
        ``DEFAULT_GROW_TO_CEILING_WHEN_CAPPED`` a job whose best count (``target_gpu``) is above what the growth limit
        allows gets the most it may grow to.
        """
        self.check_starvation(now, pending)
        if not self.policy_action_enabled:
            return gpus, duration_s
        base = self._allocated_per_category(pending, running)
        fairest = self._fairest_gpus_within_limits(idx, gpus, base)
        if fairest.gpus == gpus:
            return gpus, duration_s
        best, best_score = fairest.gpus, fairest.jain_index  # may be replaced below by a recommendation

        recommended, source, fallback_reason = self._resolve_recommendation(
            idx, gpus, duration_s, best, fairest.targets_by_fairness
        )
        # The service was consulted but returned no recommendation: skip the resize and record it.
        skipped = recommended is None and source == "fallback"

        if recommended is not None:
            best, new_duration_s, best_score = self.get_recommended_resource_config(recommended, gpus, duration_s, base)
        elif not skipped:
            new_duration_s = compute_scaled_duration_s(duration_s, gpus, best)

        if not skipped and best == gpus:  # the recommendation is the submitted size: nothing changes
            return gpus, duration_s
        self.target_gpus[idx] = fairest.target
        self.best_gpus[idx] = fairest.gpus
        self.best_nodes[idx] = fairest.nodes
        self.targets_by_fairness[idx] = fairest.targets_by_fairness
        if skipped:
            self.resize_skipped.add(idx)
            self.recommendation_source[idx] = source
            self.recommendation_fallback_reason[idx] = fallback_reason
            self.jain_index_before[idx] = self._jain_with(base, gpus)
            self.jain_weights[idx] = {name: w for name, w in zip(self.categories.names, self.weights) if w > 0}
            return gpus, duration_s
        self._record_resize(
            idx,
            Resize(gpus, duration_s, best, new_duration_s),
            base,
            best_score,
            recommended,
            source=source,
            fallback_reason=fallback_reason,
        )
        return best, new_duration_s

    def _resolve_recommendation(
        self,
        idx: int,
        gpus: int,
        duration_s: float,
        best: int,
        targets_by_fairness: Sequence[FairnessSpec] = (),
    ) -> tuple[Any | None, str, str]:
        """Obtain a recommendation from the service or offline file: (rec, source, fallback_reason)."""
        if self.service_recommend_fn is not None:
            rec, fb_reason = self._service_recommendation(idx, gpus, duration_s, best, targets_by_fairness)
            if rec is not None:
                return rec, "service", ""
            return None, "fallback", fb_reason or "no-recommendation"

        if self.file_recommendations:
            rec = self._file_recommendation(idx)
            if rec is not None:
                return rec, "file", ""

        return None, "none", ""

    def _service_recommendation(
        self,
        idx: int,
        orig_gpus: int,
        duration_s: float,
        best: int,
        targets_by_fairness: Sequence[FairnessSpec] = (),
    ) -> tuple[Any | None, str | None]:
        from kavier.sdk.cluster.core.recommender import RecommendationRequest

        spec = self.job_specs.get(idx, {})
        orig_nodes = int(spec.get("nodes", 1))
        direction: Literal["up", "down"] = "up" if best > orig_gpus else "down"
        job_id = str(spec.get("job_id", idx))
        meta = spec.get("metadata", {})

        training_meta: dict[str, Any] = {}
        if "metadata.model_name" in meta and meta["metadata.model_name"] not in (None, ""):
            training_meta["model_name"] = meta["metadata.model_name"]
        if "metadata.method" in meta and meta["metadata.method"] not in (None, ""):
            training_meta["method"] = meta["metadata.method"]
        if "metadata.tokens_per_sample" in meta and meta["metadata.tokens_per_sample"] not in (None, ""):
            training_meta["tokens_per_sample"] = int(float(meta["metadata.tokens_per_sample"]))
        if "metadata.batch_size" in meta and meta["metadata.batch_size"] not in (None, ""):
            training_meta["batch_size"] = int(float(meta["metadata.batch_size"]))
        if "metadata.per_device_batch_size" in meta and meta["metadata.per_device_batch_size"] not in (None, ""):
            training_meta["per_device_batch_size"] = int(float(meta["metadata.per_device_batch_size"]))

        train_runtime_raw = meta.get("metadata.train_runtime")
        train_runtime_s: float | None = None
        if train_runtime_raw not in (None, ""):
            val = float(train_runtime_raw)
            if not math.isnan(val):
                train_runtime_s = val

        training_time_raw = meta.get("metadata.training_time_seconds")  # absent in Philly/Acme/old traces
        training_time_s: float | None = None
        if training_time_raw not in (None, ""):
            val = float(training_time_raw)
            if math.isfinite(val):
                training_time_s = val

        capacities = self.node_capacities or ([self.cluster_capacity_gpus] if self.cluster_capacity_gpus else [best])
        target_gpus = best
        target_nodes = self.nodes_after_admit(idx, orig_nodes, best, capacities)

        request = RecommendationRequest(
            job_id=job_id,
            direction=direction,
            training=training_meta,
            orig_gpus=orig_gpus,
            orig_nodes=orig_nodes,
            target_gpus=target_gpus,
            target_nodes=target_nodes,
            train_runtime_s=train_runtime_s,
            duration_s=duration_s,
            training_time_s=training_time_s,
            cluster_capacity_gpus=self.cluster_capacity_gpus,
            targets_by_fairness=tuple(targets_by_fairness),
        )

        memo_key = (
            request.job_id,
            request.direction,
            request.orig_gpus,
            request.orig_nodes,
            request.duration_s,
            request.train_runtime_s,
            request.training_time_s,
            request.target_gpus,
            request.target_nodes,
            request.targets_by_fairness,
            tuple(sorted((k, v) for k, v in request.training.items() if v is not None)),
        )

        if memo_key in self._request_memo:
            return self._request_memo[memo_key]

        assert self.service_recommend_fn is not None
        rec = self.service_recommend_fn(request)
        fallback_reason: str | None = None
        client_obj = getattr(self.service_recommend_fn, "__self__", self.service_recommend_fn)
        if hasattr(client_obj, "last_fallback_reason"):
            fallback_reason = getattr(client_obj, "last_fallback_reason")

        if rec is not None and self.cluster_capacity_gpus is not None and rec.gpus > self.cluster_capacity_gpus:
            rec = None

        self._request_memo[memo_key] = (rec, fallback_reason)
        return rec, fallback_reason

    def _fairest_gpus_within_limits(self, idx: int, gpus: int, base: Sequence[float]) -> FairestGpus:
        """The GPU count the policy picks for job ``idx`` within its limits, with the options behind that choice.

        ``base`` is the per-category allocation without the job. The options are every count in
        ``floor .. ceiling`` ordered by the weighted Jain index of ``base`` plus the job, and the best of them is
        the choice. The ``target`` is the best count with no limit at all: GPU counts are powers of 2 and only the
        cluster capacity bounds them. With ``grow_to_ceiling_when_capped``, a ``target`` above the growth limit
        makes the choice the most the job may grow to instead.
        """
        if self.cluster_capacity_gpus is None:
            raise ValueError("cluster_capacity_gpus must be set")
        if gpus > self.cluster_capacity_gpus:
            raise ValueError(f"job GPUs ({gpus}) exceed cluster capacity ({self.cluster_capacity_gpus})")
        # All powers of 2 up to the capacity, e.g. capacity 100 (7 bits) -> {1, 2, 4, 8, 16, 32, 64}.
        # ``1 << e`` is 2**e; ``bit_length()`` is floor(log2(capacity)) + 1, so ``range`` stops at the largest
        # power of 2 that still fits in the capacity.
        powers_of_2 = (1 << e for e in range(self.cluster_capacity_gpus.bit_length()))
        target = self._rank_by_jain(gpus, base, powers_of_2)[0][0]

        ceiling = self._ceiling(gpus)
        scored = self._rank_by_jain(gpus, base, range(self._floor(idx, gpus), ceiling + 1))
        spec_nodes = int(self.job_specs.get(idx, {}).get("nodes", 1))
        capacities = self.node_capacities or [self.cluster_capacity_gpus]
        targets = [
            FairnessSpec(option, resized_nodes(spec_nodes, option, capacities), score) for option, score in scored
        ]
        best, best_nodes, best_score = targets[0].gpus, targets[0].nodes, targets[0].jain_index
        if self.grow_to_ceiling_when_capped and gpus < ceiling < target:
            # growth limit stops it: get as close as allowed
            best, best_nodes = ceiling, resized_nodes(spec_nodes, ceiling, capacities)
            best_score = self._jain_with(base, ceiling)
        return FairestGpus(best, best_score, best_nodes, target, targets)

    def get_recommended_resource_config(
        self, recommendation: Any, gpus: int, duration_s: float, base: Sequence[float]
    ) -> tuple[int, float, float]:
        """``(gpus, duration_s, Jain index)`` of a job run as recommended (blank duration: rescaled linearly)."""
        new_gpus = recommendation.gpus
        new_duration_s = recommendation.duration_s
        if new_duration_s is None:
            new_duration_s = compute_scaled_duration_s(duration_s, gpus, new_gpus)
        return new_gpus, new_duration_s, self._jain_with(base, new_gpus)

    def _record_resize(
        self,
        idx: int,
        resize: Resize,
        base: Sequence[float],
        jain_index: float,
        recommended: Any | None,
        source: str = "none",
        fallback_reason: str = "",
    ) -> None:
        """Remember how and why job ``idx`` was resized (for the job records and the details JSON)."""
        self.resizes[idx] = resize
        self.jain_index_before[idx] = self._jain_with(base, resize.orig_gpus)
        self.jain_index[idx] = jain_index
        self.jain_weights[idx] = {name: w for name, w in zip(self.categories.names, self.weights) if w > 0}
        self.recommendation_source[idx] = source
        if fallback_reason:
            self.recommendation_fallback_reason[idx] = fallback_reason
        if recommended is None:
            self.capped_reasons[idx] = self._capped_reason(idx, resize.orig_gpus, self.target_gpus[idx])
            return
        self.capped_reasons[idx] = "recommended"
        self.recommendation_used.add(idx)
        if hasattr(recommended, "nodes") and recommended.nodes is not None:
            self.recommended_nodes[idx] = recommended.nodes
        if hasattr(recommended, "est_duration_linear_s") and recommended.est_duration_linear_s is not None:
            self.recommendation_linear_estimates[idx] = recommended.est_duration_linear_s

    def nodes_after_admit(self, idx: int, nodes: int, gpus: int, node_capacities: Sequence[int]) -> int:
        """The recommended node count of job ``idx`` if it is valid for ``gpus``, else the policy's own rule.

        Valid: at most ``gpus`` nodes, at most the nodes of the cluster, and the even split of ``gpus`` fits them.
        """
        recommended = self.recommended_nodes.get(idx)
        if recommended is not None and recommended <= min(gpus, len(node_capacities)):
            if _fits_evenly(gpus, sorted(node_capacities, reverse=True)[:recommended]):
                return recommended
        return resized_nodes(nodes, gpus, node_capacities)

    def _file_recommendation(self, idx: int) -> Recommendation | None:
        """The offline recommendation of job ``idx`` if it fits the cluster."""
        recommendation = self.file_recommendations.get(idx)
        if recommendation is None:
            return None
        if self.cluster_capacity_gpus is not None and recommendation.gpus > self.cluster_capacity_gpus:
            return None  # cannot run: keep the policy's own size
        return recommendation

    _recommended = _file_recommendation  # alias for backwards compatibility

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
        dominant = max(range(len(self.weights)), key=self.weights.__getitem__)
        one_sided = dominant if self.one_sided_dominant_penalty else None
        return weighted_jain(allocated, self.weights, one_sided)

    def _ceiling(self, gpus: int) -> int:
        """Most GPUs a ``gpus``-GPU job may grow to: ``max_growth_factor`` times, within the cluster capacity.

        With ``max_growth_factor == -1`` there is no growth limit and only the cluster capacity bounds it.
        """
        if self.max_growth_factor == -1:
            if self.cluster_capacity_gpus is None:
                raise ValueError("max_growth_factor = -1 (no growth limit) needs cluster_capacity_gpus")
            return max(gpus, self.cluster_capacity_gpus)
        ceiling = self.max_growth_factor * gpus
        if self.cluster_capacity_gpus is None:
            return ceiling
        return max(gpus, min(ceiling, self.cluster_capacity_gpus))

    def _floor(self, idx: int, gpus: int) -> int:
        """Fewest GPUs job ``idx`` may shrink to: its ``min_gpus`` (else 1), never above its request."""
        return min(gpus, max(1, self.min_gpus.get(idx, 1)))

    def _rank_by_jain(self, gpus: int, base: Sequence[float], candidates: Iterable[int]) -> list[tuple[int, float]]:
        """``(gpus, Jain index)`` of each candidate, best index first; ties keep the count closest to ``gpus``.

        Candidates in a category with weight 0 are not considered (the index ignores that category). The
        original ``gpus`` is always a candidate.
        """
        weighted = {c for c in candidates if self.weights[self.categories.index(c)] > 0}
        scored = [(candidate, self._jain_with(base, candidate)) for candidate in weighted | {gpus}]
        return sorted(scored, key=lambda item: (-round(item[1], 12), abs(item[0] - gpus), item[0]))

    def _capped_reason(self, idx: int, gpus: int, target: int) -> str:
        """Why job ``idx`` did not get ``target`` GPUs: the first limit it breaks, else ``"none"``."""
        if target < self._floor(idx, gpus):
            return "min_gpus"
        if self.max_growth_factor != -1 and target > self.max_growth_factor * gpus:
            return "growth_limit"
        return "none"


class AdmissionPolicyJobHalt(BaseAdmission):
    """Job halt admission policy (job-halt): halts newly-submitted jobs whose category is different
    from the dominant starved category while policy_action_enabled is True.
    """

    def __init__(
        self,
        base_threshold_s: float = DEFAULT_BASE_THRESHOLD_S,
        categories: Categories | None = None,
        dominant_share: float | None = None,
        percentile: float | None = None,
    ) -> None:
        super().__init__(
            base_threshold_s=base_threshold_s,
            categories=categories,
            dominant_share=dominant_share,
            percentile=percentile,
        )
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
        self.check_starvation(now, pending)
        return gpus, duration_s


# Aliases for backward compatibility
JobResizeAdmission = AdmissionPolicyJobResize
HaltAdmission = AdmissionPolicyJobHalt
JainFairnessAdmission = AdmissionPolicyJobResize
