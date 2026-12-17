"""Fair-GPU No-Recommender admission policy: fair-gpu that does not let the recommender pick the size."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from kavier.sdk.cluster.core.admission.fair_gpu import AdmissionPolicyFairGPU


class AdmissionPolicyFairGPUNoRecommender(AdmissionPolicyFairGPU):
    """Fair-GPU No-Recommender (fair-gpu-no-recommender): resizes to the size with the best fairness index.

    Same as fair-gpu, but the recommendation service never picks the size (no ``POST /recommend``). Among the same
    candidate sizes as fair-gpu (see ``_candidate_gpus``), the one with the best (Jain) fairness index wins.
    The service is still asked for the estimated duration of the job at that size (``POST /duration``). Without a
    service the duration is rescaled linearly.
    """

    def _service_client(self) -> Any | None:
        return None  # the service does not choose among the candidates, so the fairest one wins

    def _query_recommender_service(
        self, idx: int, orig_gpus: int, duration_s: float, best: int
    ) -> tuple[Any | None, str, str]:
        """The service's duration estimate for ``best`` GPUs, as a recommendation that keeps the fairest size ``best``."""
        rec, source, fallback_reason = super()._query_recommender_service(idx, orig_gpus, duration_s, best)
        if rec is not None and rec.gpus != best:
            rec = replace(rec, gpus=best, nodes=None)  # only the duration is taken from the service
        return rec, source, fallback_reason


# Aliases
FairGPUNoRecommenderAdmission = AdmissionPolicyFairGPUNoRecommender
