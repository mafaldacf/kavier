"""Fair-GPU Wait OOM-Floor-Only admission policies: fair-gpu-wait (or fair-gpu-wait-perjobs) asking the recommender
for the job's minimum GPUs and its new duration, but not for its size."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from kavier.sdk.cluster.core.admission.base import FairestGpus, Resize
from kavier.sdk.cluster.core.admission.fair_gpu import AdmissionPolicyFairGPU
from kavier.sdk.cluster.core.admission.fair_gpu_jobcount import AdmissionPolicyFairGPUJobCount

# Inputs of the min-GPU recommender. A job's minimum depends only on these training fields.
MIN_GPUS_FIELDS = ("model_name", "method", "tokens_per_sample", "batch_size")


class _MinGpusRequestFailed(Exception):
    """The ``/min-gpus`` request failed (with ``on_error="fallback"``). ``reason`` is the client's fallback reason."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class AdmissionPolicyFairGPUOOMOnly(AdmissionPolicyFairGPU):
    """Fair-GPU Wait OOM-Floor-Only (fair-gpu-wait-oom-floor-only): resizes to the fairest size that fits in memory.

    Same candidate sizes as fair-gpu-wait (see ``_candidate_gpus``), but the recommendation service never picks
    the size (no ``POST /recommend``). It only gives the fewest GPUs the job needs to avoid OOM (``POST /min-gpus``,
    the min-GPU recommender). The sizes below it are dropped, the job's own size included, as ``/recommend`` does.
    The fairest size left wins. Its duration comes from ``POST /duration``, as in fair-gpu-wait, so a resized job
    scales as the throughput estimates say. It is rescaled linearly only when the service has no estimate.

    The job keeps its size, recorded as skipped, when no size is left (``no-valid-size``) or a request fails. No
    size is dropped when the min-GPU recommender has no answer, the training fields are incomplete or there is no
    service (fair-gpu-wait skips ``/recommend`` in the same cases).
    """

    shared_across_queues = ("min_gpus",)  # added to the parents' (see ``BaseAdmission.for_queue``)

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.min_gpus: dict[int, int | None] = {}  # job idx -> fewest GPUs to avoid OOM (None: unknown), sized jobs
        self._min_gpus_memo: dict[tuple[Any, ...], int | None] = {}  # training fields -> fewest GPUs

    def _service_client(self) -> Any | None:
        return None  # the service never chooses among the candidates (no /recommend)

    def _fairest_gpus_within_limits(
        self, idx: int, gpus: int, pending: Sequence[Any], feasible: Callable[[int], bool] | None = None
    ) -> FairestGpus:
        """fair-gpu-wait's pick for job ``idx``, among the sizes at or above its minimum GPUs.

        The minimum is stored in ``min_gpus[idx]``, where ``_floor`` reads it to drop the smaller sizes.
        """
        try:
            self.min_gpus[idx] = self._job_min_gpus(idx)
        except _MinGpusRequestFailed as failure:
            # Never give the job a size that was not checked. admit keeps it unchanged and records the skip.
            self.min_gpus[idx] = None
            self._no_size_reason[idx] = failure.reason
            return self._keep_requested_size(idx, gpus, pending)
        return super()._fairest_gpus_within_limits(idx, gpus, pending, feasible)

    def _job_min_gpus(self, idx: int) -> int | None:
        """Fewest GPUs job ``idx`` needs to avoid OOM, or None when it is unknown.

        It is unknown without a service, without all the training fields, or when the min-GPU recommender has no
        answer. fair-gpu-wait skips ``/recommend`` in the same cases. Raises ``_MinGpusRequestFailed`` when the
        request fails.
        """
        client = self._min_gpus_client()
        training = self._min_gpus_training(idx)
        if client is None or training is None:
            return None
        key = tuple(training[field] for field in MIN_GPUS_FIELDS)
        if key not in self._min_gpus_memo:  # the minimum depends only on the training fields
            self._min_gpus_memo[key] = self._request_min_gpus(client, idx, training)
        return self._min_gpus_memo[key]

    def _min_gpus_client(self) -> Any | None:
        """The recommendation client, when it can give the minimum GPUs of a job."""
        client = getattr(self.service_recommend_fn, "__self__", self.service_recommend_fn)
        return client if hasattr(client, "min_gpus") else None

    def _min_gpus_training(self, idx: int) -> dict[str, Any] | None:
        """The training fields of job ``idx`` that the min-GPU recommender needs, or None when one is missing."""
        training = self._training_meta(self.job_specs.get(idx, {}).get("metadata", {}))
        if not set(MIN_GPUS_FIELDS) <= training.keys():
            return None
        return {field: training[field] for field in MIN_GPUS_FIELDS}

    def _request_min_gpus(self, client: Any, idx: int, training: dict[str, Any]) -> int | None:
        """Ask the service for the minimum GPUs of job ``idx`` (``POST /min-gpus``).

        Returns None when the min-GPU recommender has no answer. Raises ``_MinGpusRequestFailed`` when the request
        fails, so the failure is not memoized and the next job with the same training asks again.
        """
        from kavier.sdk.cluster.core.recommender import MinGpusRequest

        job_id = str(self.job_specs.get(idx, {}).get("job_id", idx))
        answer = client.min_gpus(MinGpusRequest(job_id=job_id, training=training))
        if answer is None:
            raise _MinGpusRequestFailed(getattr(client, "last_fallback_reason", None) or "no-min-gpus")
        return answer.gpus

    def _floor(self, idx: int, gpus: int) -> int:
        """Fewest GPUs job ``idx`` may get: fair-gpu-wait's floor, raised to the job's minimum GPUs."""
        return max(super()._floor(idx, gpus), self.min_gpus.get(idx) or 1)

    def _capped_reason(self, idx: int, gpus: int, target: int) -> str:
        """``below_min_gpus`` when the fairest size would run out of memory, else fair-gpu-wait's reason."""
        minimum = self.min_gpus.get(idx)
        if minimum is not None and target < minimum:
            return "below_min_gpus"
        return super()._capped_reason(idx, gpus, target)

    def _record_resize(self, idx: int, resize: Resize, *args: Any, **kwargs: Any) -> None:
        """fair-gpu-wait's record, keeping the fairness cap reason.

        The service gave the minimum GPUs and the duration, but never the size, so the reason is never ``recommended``.
        """
        super()._record_resize(idx, resize, *args, **kwargs)
        self.capped_reasons[idx] = self._capped_reason(idx, resize.orig_gpus, self.target_gpus[idx])


class AdmissionPolicyFairGPUJobCountOOMOnly(AdmissionPolicyFairGPUJobCount, AdmissionPolicyFairGPUOOMOnly):
    """Fair-GPU Wait Per-Jobs OOM-Floor-Only (fair-gpu-wait-perjobs-oom-floor-only).

    fair-gpu-wait-oom-floor-only with the category weights of fair-gpu-wait-perjobs (queue time share divided by the
    share of pending jobs). The weights come from ``AdmissionPolicyFairGPUJobCount`` and the minimum-GPU floor from
    ``AdmissionPolicyFairGPUOOMOnly``.
    """


# Aliases
FairGPUOOMOnlyAdmission = AdmissionPolicyFairGPUOOMOnly
FairGPUJobCountOOMOnlyAdmission = AdmissionPolicyFairGPUJobCountOOMOnly
