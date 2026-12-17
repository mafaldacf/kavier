"""Fair-GPU admission policy."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from kavier.sdk.cluster.core.admission.base import (
    DEFAULT_MAX_GROWTH_FACTOR,
    BaseAdmission,
    Categories,
    FairnessCandidates,
    FairestGpus,
    Resize,
    _fits_evenly,
    compute_scaled_duration_s,
    resized_nodes,
    weighted_jain_per_job,
)
from kavier.sdk.cluster.core.admission.base import DEFAULT_BASE_THRESHOLD_S

# Total GPU counts the throughput model predicts. Above the largest one the service extrapolates: those sizes keep
# doubling (64, 128, ...) and are only kept when they are whole nodes (multiples of the node size, DEFAULT_NODE_GPUS
# without node capacities).
MODEL_GPU_COUNTS = (1, 2, 4, 8, 16, 32)
DEFAULT_NODE_GPUS = 8

# Trace columns the recommendation service needs to estimate the throughput of a job
TRAINING_COLUMNS = ("metadata.model_name", "metadata.method", "metadata.tokens_per_sample", "metadata.batch_size")


class AdmissionPolicyFairGPU(BaseAdmission):
    """Fair-GPU admission policy (fair-gpu): re-sizes each newly-submitted job to balance fairness and throughput."""

    # True: ``admit`` never applies a resize-down (the job keeps its original config); for subclasses that handle those jobs elsewhere
    disallow_resize_down = False

    # Per-job records read after the run: shared by the per-VC copies (see ``BaseAdmission.for_queue``)
    shared_across_queues = (
        "recommendation_used", "resize_skipped", "recommended_nodes", "recommendation_source",
        "recommendation_fallback_reason", "recommendation_linear_estimates", "resizes", "jain_index_before",
        "jain_index", "jain_weights", "queue_job_gpus", "target_gpus", "best_gpus", "best_nodes",
        "capped_reasons", "candidate_throughput", "candidate_orig_throughput", "new_throughput",
    )

    def __init__(
        self,
        base_threshold_s: float = DEFAULT_BASE_THRESHOLD_S,
        categories: Categories | None = None,
        min_gpus: Mapping[int, int] | None = None,
        cluster_capacity_gpus: int | None = None,
        service_recommend_fn: Callable[[Any], Any] | None = None,
        job_specs: Mapping[int, Mapping[str, Any]] | None = None,
        node_capacities: Sequence[int] | None = None,
        recommend: Callable[[Any], Any] | None = None,
        recommend_fn: Callable[[Any], Any] | None = None,
        dominant_share: float | None = None,
        max_growth_factor: int | None = None,
        percentile: float | None = None,
        trigger_overtaken: int | None = None,
        trigger_hol_blocked_jobs: int | None = None,
        allow_shrink: bool = True,
    ) -> None:
        super().__init__(
            base_threshold_s=base_threshold_s,
            categories=categories,
            dominant_share=dominant_share,
            percentile=percentile,
            trigger_overtaken=trigger_overtaken,
            trigger_hol_blocked_jobs=trigger_hol_blocked_jobs,
        )
        self.allow_shrink = allow_shrink  # False: a job never gets fewer GPUs than it asked for
        # None = the module default (the matching ``DEFAULT_*`` constant)
        self.max_growth_factor = DEFAULT_MAX_GROWTH_FACTOR if max_growth_factor is None else max_growth_factor
        if self.max_growth_factor != -1 and self.max_growth_factor < 1:
            raise ValueError(f"max_growth_factor must be -1 (no limit) or >= 1, got {self.max_growth_factor}")
        self.min_gpus: Mapping[int, int] = min_gpus or {}  # job idx -> fewest GPUs that avoid OOM (known jobs only)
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
        # job idx -> (job_id, GPUs, seconds waited until the admission, jobs overtaken | jobs HOL-blocked behind it under FCFS) of the
        # queued jobs (queue order, without the job itself) at its admission (resized jobs)
        self.queue_job_gpus: dict[int, list[tuple[str, int, float, int]]] = {}
        self.target_gpus: dict[int, int] = {}  # job idx -> best GPU count with no limit at all (resized jobs)
        self.best_gpus: dict[int, int] = {}  # job idx -> GPU count the policy picked under its limits (resized jobs)
        self.best_nodes: dict[int, int] = {}  # job idx -> nodes the policy gives the job at ``best_gpus`` (resized jobs)
        self.capped_reasons: dict[int, str] = {}  # job idx -> what kept the job from its target (resized jobs)
        self._request_memo: dict[Any, tuple[Any | None, str, str]] = {}
        # fewest / most GPUs requested across all jobs: bounds the candidate sizes sent to the service (None = unknown)
        requested_gpus = [int(s["gpus"]) for s in self.job_specs.values() if s.get("gpus") is not None]
        self.observed_gpu_range: tuple[int, int] | None = (min(requested_gpus), max(requested_gpus)) if requested_gpus else None
        # job idx -> (GPU count the service chose, its throughput): sent as ``new_throughput`` to ``/duration``
        self.candidate_throughput: dict[int, tuple[int, float | None]] = {}
        # job idx -> throughput of the job's original size, from the same /recommend answer: sent as ``orig_throughput``
        # to ``/duration`` (None = unknown)
        self.candidate_orig_throughput: dict[int, float | None] = {}
        # job idx -> why /recommend gave no size for the job, in its latest sizing only (e.g. "no-valid-size")
        self._no_size_reason: dict[int, str] = {}
        # job idx -> throughput (samples/s) the service gave for the job's new GPU count (resized jobs, when known)
        self.new_throughput: dict[int, float] = {}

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
        pending: Sequence[tuple],
        running: Sequence[int],
        feasible: Callable[[int], bool],
        is_backfill: bool = False,
    ) -> tuple[int, float]:
        """Return the ``(gpus, duration_s)`` the job ``idx`` arriving at ``now`` should run with.

        ``pending`` is ``(gpus, submit_s[, overtaken])`` of the jobs already queued, ``running`` the GPU count of
        each running job. ``feasible`` is accepted for the callers' sake but ignored: the cluster size and
        the job's VC quota do not cap the choice. A changed job is recorded in :attr:`resizes`. A job with
        an entry in :attr:`min_gpus` is never shrunk below it; one without may shrink down to 1 GPU.
        A job with 0 GPUs, of 0 seconds or with empty training metadata is never resized (see :meth:`_skips_service`).
        """
        if is_backfill:
            self.check_starvation(now, pending)
        else:
            self.check_hol_blocking(now, pending)
        if not self.policy_action_enabled:
            return gpus, duration_s
        if self._skips_service(idx, gpus):  # no reason to resize it, or unknown throughput: let it pass unchanged
            return gpus, duration_s
        fairest = self._fairest_gpus_within_limits(idx, gpus, pending)
        no_size_reason = self._no_size_reason.get(idx)
        if no_size_reason is not None:  # /recommend gave no size: the job keeps what it asked for (recorded as skipped)
            self._record_skip(idx, gpus, fairest, pending, now, is_backfill, no_size_reason)
            return gpus, duration_s
        if fairest.gpus == gpus:
            return gpus, duration_s
        best, best_score = fairest.gpus, fairest.jain_index  # may be replaced below by a recommendation

        recommended, source, fallback_reason = self._query_recommender_service(idx, gpus, duration_s, best)
        # The service was consulted but returned no recommendation: skip the resize and record it.
        skipped = recommended is None and source == "fallback"

        if recommended is not None:
            best, new_duration_s, best_score = self.get_recommended_resource_config(recommended, gpus, duration_s, pending)
        elif not skipped:
            new_duration_s = compute_scaled_duration_s(duration_s, gpus, best)

        if not skipped and best == gpus:  # the recommendation is the submitted size: nothing changes
            return gpus, duration_s
        if self.disallow_resize_down and not skipped and best < gpus:  # mix-fair-gpu-hold: a shrink is held instead
            return gpus, duration_s
        if skipped:
            self._record_skip(idx, gpus, fairest, pending, now, is_backfill, fallback_reason, source)
            return gpus, duration_s
        self.target_gpus[idx] = fairest.target
        self.best_gpus[idx] = fairest.gpus
        self.best_nodes[idx] = fairest.nodes
        self._record_resize(
            idx,
            Resize(gpus, duration_s, best, new_duration_s),
            pending,
            now,
            best_score,
            recommended,
            source=source,
            fallback_reason=fallback_reason,
            is_backfill=is_backfill,
        )
        return best, new_duration_s

    def _skips_service(self, idx: int, gpus: int) -> bool:
        """True if the recommendation service is never asked about job ``idx``.

        Either a new size changes nothing for the job (see :meth:`_is_zero_sized`), or its training metadata is empty,
        so its throughput is unknown.
        """
        return self._is_zero_sized(idx, gpus) or self._has_empty_training_metadata(idx)

    def _is_zero_sized(self, idx: int, gpus: int) -> bool:
        """True if job ``idx`` has 0 GPUs (CPU only) or takes 0 seconds (e.g. it failed at start).

        Such a job uses no GPU time, so resizing it or holding it back does not help the waiting jobs.
        """
        return gpus == 0 or self.job_specs.get(idx, {}).get("duration_s") == 0

    def _has_empty_training_metadata(self, idx: int) -> bool:
        """True if the trace has the training columns but all of them are empty for job ``idx``.

        For example, a job of an external trace without a match in the IBM trace. False for a trace without these
        columns, and for a job with only some of them empty (the service client reports the missing one).
        """
        meta = self.job_specs.get(idx, {}).get("metadata") or {}
        values = [meta[column] for column in TRAINING_COLUMNS if column in meta]
        return bool(values) and all(value in (None, "") for value in values)

    @staticmethod
    def _training_meta(meta: Mapping[str, Any]) -> dict[str, Any]:
        """The ``training`` section of a recommendation request, from the job's ``metadata.*`` columns."""
        training_meta: dict[str, Any] = {}
        for key in ("model_name", "method"):
            if meta.get(f"metadata.{key}") not in (None, ""):
                training_meta[key] = meta[f"metadata.{key}"]
        for key in ("tokens_per_sample", "batch_size", "per_device_batch_size"):
            if meta.get(f"metadata.{key}") not in (None, ""):
                training_meta[key] = int(float(meta[f"metadata.{key}"]))
        return training_meta

    def _query_recommender_service(
        self,
        idx: int,
        orig_gpus: int,
        duration_s: float,
        best: int,
    ) -> tuple[Any | None, str, str]:
        """Query the recommendation service and return ``(rec, source, fallback_reason)``.

        Returns ``("none", "")`` when no service is configured or the job skips it (see :meth:`_skips_service`),
        ``("service", "")`` on success, or ``("fallback", reason)`` when the service returns no recommendation.
        """
        if self.service_recommend_fn is None or self._skips_service(idx, orig_gpus):
            return None, "none", ""

        from kavier.sdk.cluster.core.recommender import RecommendationRequest

        spec = self.job_specs.get(idx, {})
        orig_nodes = int(spec.get("nodes", 1))
        job_id = str(spec.get("job_id", idx))
        meta = spec.get("metadata", {})

        training_meta = self._training_meta(meta)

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
        # Send both or neither: the new duration scales with their ratio, so both must come from the same answer
        new_throughput = self._service_throughput(idx, best)
        orig_throughput = self._service_orig_throughput(idx) if new_throughput is not None else None

        request = RecommendationRequest(
            job_id=job_id,
            training=training_meta,
            orig_gpus=orig_gpus,
            orig_nodes=orig_nodes,
            target_gpus=target_gpus,
            target_nodes=target_nodes,
            train_runtime_s=train_runtime_s,
            duration_s=duration_s,
            training_time_s=training_time_s,
            new_throughput=new_throughput,
            orig_throughput=orig_throughput,
        )

        memo_key = (
            request.job_id,
            request.orig_gpus,
            request.orig_nodes,
            request.duration_s,
            request.train_runtime_s,
            request.training_time_s,
            request.target_gpus,
            request.target_nodes,
            request.new_throughput,
            request.orig_throughput,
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

        result: tuple[Any | None, str, str] = (
            (rec, "service", "") if rec is not None
            else (None, "fallback", fallback_reason or "no-recommendation")
        )
        self._request_memo[memo_key] = result
        return result

    def argmax_fairness_and_throughput(
        self,
        idx: int,
        gpus: int,
        candidates: Sequence[int],
        pending: Sequence[Any],
        use_service: bool = False,
    ) -> tuple[int, list[FairnessCandidates]]:
        """The GPU size the policy picks among ``candidates``, and every candidate (the pick first).

        With ``use_service`` the recommendation service picks it (``POST /recommend``: it knows the throughputs and
        applies its own tolerance). Without the service (or when it has no answer) the fairest size wins.
        """
        spec_nodes = int(self.job_specs.get(idx, {}).get("nodes", 1))
        capacities = self.node_capacities or ([self.cluster_capacity_gpus] if self.cluster_capacity_gpus else [gpus])

        jain_scores = {g: self._jain_with(pending, g) for g in candidates}
        scored = [(g, jain_scores[g]) for g in candidates]
        scored.sort(key=lambda s: (-round(s[1], 12), abs(s[0] - gpus), s[0]))

        ask_service = use_service and not self._skips_service(idx, gpus)
        chosen = self._service_best_candidate(idx, jain_scores, len(capacities), gpus) if ask_service else None
        if chosen is not None and chosen in jain_scores:
            scored.sort(key=lambda s: s[0] != chosen)  # stable: the service's pick first
        target = scored[0][0]
        targets = [
            FairnessCandidates(option, self.nodes_after_admit(idx, spec_nodes, option, capacities), jain_scores[option])
            for option, _ in scored
        ]
        return target, targets

    def _service_client(self) -> Any | None:
        """The recommendation client, when the service can choose among candidates."""
        client = getattr(self.service_recommend_fn, "__self__", self.service_recommend_fn)
        return client if hasattr(client, "best_candidate") else None

    def _service_best_candidate(
        self, idx: int, jain_scores: Mapping[int, float], max_nodes: int, orig_gpus: int | None = None
    ) -> int | None:
        """GPU count the service picks among ``jain_scores`` (``POST /recommend``); None when it is not asked.

        ``orig_gpus`` is the job's requested size: the service drops the candidates with a worse Jain index than it.
        When the service is asked but gives no size (no valid one, or no answer), the job keeps ``orig_gpus``, never a
        size the service did not check (e.g. one below the job's minimum GPUs). The reason goes to ``_no_size_reason``.
        """
        from kavier.sdk.cluster.core.recommender import CandidatesRequest

        client = self._service_client()
        spec = self.job_specs.get(idx, {})
        training = self._training_meta(spec.get("metadata", {}))
        if client is None or not jain_scores or not {"model_name", "method", "tokens_per_sample", "batch_size"} <= training.keys():
            return None
        best = client.best_candidate(
            CandidatesRequest(
                job_id=str(spec.get("job_id", idx)),
                training=training,
                candidates=tuple(jain_scores.items()),
                max_nodes=max_nodes,
                orig_gpus=orig_gpus,
            )
        )
        if best is None:
            if orig_gpus is None:
                return None
            self._no_size_reason[idx] = getattr(client, "last_fallback_reason", None) or "no-valid-size"
            return orig_gpus
        self.candidate_throughput[idx] = (best.gpus, best.throughput)
        self.candidate_orig_throughput[idx] = best.orig_throughput
        return best.gpus

    def _service_throughput(self, idx: int, gpus: int) -> float | None:
        """Throughput the service gave for ``gpus`` GPUs of job ``idx`` when it chose that size."""
        gpus_and_throughput = self.candidate_throughput.get(idx)
        return gpus_and_throughput[1] if gpus_and_throughput and gpus_and_throughput[0] == gpus else None

    def _service_orig_throughput(self, idx: int) -> float | None:
        """Throughput the service gave for the original size of job ``idx`` in its latest answer (None: unknown)."""
        value = self.candidate_orig_throughput.get(idx)
        return value if value is not None and value > 0 else None

    def _candidate_gpus(self, gpus: int, low: int, high: int) -> list[int]:
        """The sizes within ``[low, high]`` the policy weighs for a ``gpus``-GPU job.

        Without a recommendation service that can choose among candidates, every size (there is no throughput model to
        restrict them). With it: the model's GPU counts (powers of two), the powers of two above the largest of them that
        are whole nodes (64, 128, ...), and the requested size itself (so the job can always keep what it asked for).
        Sizes in between (e.g. 14 or 40 GPUs) are left out: the model would give them the throughput of the next smaller
        size (or a straight-line extrapolation above it), so the job would hold more GPUs for little or no real gain.
        The sizes sent to the service also stay between the fewest and the most GPUs requested by any job.
        """
        if self._service_client() is None:
            return list(range(low, high + 1))
        if self.observed_gpu_range is not None:
            low, high = max(low, self.observed_gpu_range[0]), min(high, self.observed_gpu_range[1])
        node_gpus = max(self.node_capacities, default=DEFAULT_NODE_GPUS)
        above_model = []
        g = MODEL_GPU_COUNTS[-1] * 2
        while g <= high:
            if g % node_gpus == 0:
                above_model.append(g)
            g *= 2
        sizes = {g for g in (*MODEL_GPU_COUNTS, *above_model) if low <= g <= high}
        sizes.add(gpus)
        return sorted(sizes)

    def _fairest_gpus_within_limits(self, idx: int, gpus: int, pending: Sequence[Any]) -> FairestGpus:
        """The GPU count the policy picks for job ``idx`` within its limits, with the options behind that choice."""
        if self.cluster_capacity_gpus is None:
            raise ValueError("cluster_capacity_gpus must be set")
        if gpus > self.cluster_capacity_gpus:
            raise ValueError(f"job GPUs ({gpus}) exceed cluster capacity ({self.cluster_capacity_gpus})")
        self._no_size_reason.pop(idx, None)  # set again below if the service gives no size this time

        floor = self._floor(idx, gpus)
        ceiling = self._ceiling(gpus)

        if self.max_growth_factor == -1:
            target, targets = self.argmax_fairness_and_throughput(
                idx, gpus, self._candidate_gpus(gpus, floor, ceiling), pending, use_service=True
            )
            best, best_nodes, best_score = targets[0].gpus, targets[0].nodes, targets[0].jain_index
            return FairestGpus(best, best_score, best_nodes, target, targets)

        target, _ = self.argmax_fairness_and_throughput(
            idx, gpus, self._candidate_gpus(gpus, 1, self.cluster_capacity_gpus), pending
        )
        _, targets = self.argmax_fairness_and_throughput(
            idx, gpus, self._candidate_gpus(gpus, floor, ceiling), pending, use_service=True
        )
        best, best_nodes, best_score = targets[0].gpus, targets[0].nodes, targets[0].jain_index
        return FairestGpus(best, best_score, best_nodes, target, targets)

    def get_recommended_resource_config(
        self, recommendation: Any, gpus: int, duration_s: float, pending: Sequence[Any]
    ) -> tuple[int, float, float]:
        """``(gpus, duration_s, Jain index)`` of a job run as recommended (blank duration: rescaled linearly)."""
        new_gpus = recommendation.gpus
        new_duration_s = recommendation.duration_s
        if new_duration_s is None:
            new_duration_s = compute_scaled_duration_s(duration_s, gpus, new_gpus)
        return new_gpus, new_duration_s, self._jain_with(pending, new_gpus)

    def _record_skip(
        self,
        idx: int,
        gpus: int,
        fairest: FairestGpus,
        pending: Sequence[Any],
        now: float,
        is_backfill: bool,
        reason: str,
        source: str = "fallback",
    ) -> None:
        """Remember that job ``idx`` kept its ``gpus`` because the service had no answer (for the details JSON)."""
        self.target_gpus[idx] = fairest.target
        self.best_gpus[idx] = fairest.gpus
        self.best_nodes[idx] = fairest.nodes
        self.resize_skipped.add(idx)
        self.recommendation_source[idx] = source
        self.recommendation_fallback_reason[idx] = reason
        self.jain_index_before[idx] = self._jain_with(pending, gpus)
        self.jain_weights[idx] = {name: w for name, w in zip(self.categories.names, self.weights) if w > 0}
        self.queue_job_gpus[idx] = self._queue_snapshot(now, pending, is_backfill)

    def _record_resize(
        self,
        idx: int,
        resize: Resize,
        pending: Sequence[Any],
        now: float,
        jain_index: float,
        recommended: Any | None,
        source: str = "none",
        fallback_reason: str = "",
        is_backfill: bool = True,
    ) -> None:
        """Remember how and why job ``idx`` was resized (for the job records and the details JSON)."""
        self.resizes[idx] = resize
        # A later sizing of the job (e.g. after it was held) may succeed where an earlier one was skipped
        self.resize_skipped.discard(idx)
        self.recommendation_fallback_reason.pop(idx, None)
        self.jain_index_before[idx] = self._jain_with(pending, resize.orig_gpus)
        self.jain_index[idx] = self._jain_with(pending, resize.new_gpus)
        self.jain_weights[idx] = {name: w for name, w in zip(self.categories.names, self.weights) if w > 0}
        self.queue_job_gpus[idx] = self._queue_snapshot(now, pending, is_backfill)
        new_throughput = self._service_throughput(idx, resize.new_gpus)
        if new_throughput is not None:
            self.new_throughput[idx] = new_throughput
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

    def _queue_snapshot(
        self, now: float, pending: Sequence[tuple], is_backfill: bool = True
    ) -> list[tuple[str, int, float, int]]:
        """``(job_id, GPUs, seconds waited until now, jobs overtaken)`` of each queued job, in queue order.

        Under FCFS (``is_backfill=False``) nothing is overtaken, so the last field is instead the number of jobs
        head-of-line blocked by the job (queued behind it).
        """
        snapshot = []
        for pos, item in enumerate(pending):
            gpus = item[0]
            wait = now - item[1]
            if is_backfill:
                overtaken = item[2] if len(item) > 2 else 0
            else:
                overtaken = len(pending) - 1 - pos
            job_id_val = item[3] if len(item) > 3 else ""
            if self.job_specs and job_id_val in self.job_specs:
                job_id = str(self.job_specs[job_id_val].get("job_id", job_id_val))
            else:
                job_id = str(job_id_val)
            snapshot.append((job_id, gpus, wait, overtaken))
        return snapshot

    def _allocated_per_category(self, pending: Sequence[tuple], running: Sequence[int]) -> list[float]:
        """GPUs allocated to each category by the pending jobs (``(gpus, submit_s, ...)``) and the running jobs."""
        allocated = [0.0] * len(self.categories)
        for item in pending:
            pending_gpus = item[0]
            allocated[self.categories.index(pending_gpus)] += pending_gpus
        for running_gpus in running:
            allocated[self.categories.index(running_gpus)] += running_gpus
        return allocated

    def _jain_with(self, pending: Sequence[Any], gpus: int) -> float:
        """Per-job weighted Jain index of ``pending`` plus a ``gpus``-GPU job."""
        return weighted_jain_per_job(pending, gpus, self.weights, self.categories)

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
        """Fewest GPUs job ``idx`` may shrink to: its ``min_gpus`` (else 1), never above its request.

        Without ``allow_shrink`` it is the request itself: the job is only ever kept or grown.
        """
        if not self.allow_shrink:
            return gpus
        return min(gpus, max(1, self.min_gpus.get(idx, 1)))

    def _capped_reason(self, idx: int, gpus: int, target: int) -> str:
        """Why job ``idx`` did not get ``target`` GPUs: the first limit it breaks, else ``"none"``."""
        if target < self._floor(idx, gpus):
            return "min_gpus"
        if self.max_growth_factor != -1 and target > self.max_growth_factor * gpus:
            return "growth_limit"
        return "none"


# Alias
FairGPUAdmission = AdmissionPolicyFairGPU