"""Fair-GPU Wait Per-Jobs admission policies: fair-gpu-wait whose category weights also penalise crowded ones."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from kavier.sdk.cluster.core.admission.fair_gpu import AdmissionPolicyFairGPU


class AdmissionPolicyFairGPUJobCount(AdmissionPolicyFairGPU):
    """Fair-GPU Wait Per-Jobs (fair-gpu-wait-perjobs): fair-gpu-wait, with the category weights also based on job count.

    fair-gpu-wait weighs a category by its share of the (epsilon-smoothed) percentile queue time of the pending
    jobs. Here that queue time share is divided by the category's share of the pending jobs, so a category with many
    jobs in the queue is penalised::

        weight_c      = wait_share_c / count_share_c
        wait_share_c  = (percentile_wait_c + epsilon) / (total_percentile_wait + K * epsilon)   (K = categories)
        count_share_c = pending_jobs_c / total_pending_jobs

    A category without pending jobs has no count share: it keeps its queue time share (fair-gpu-wait's weight).
    Everything else (starvation trigger, candidate sizes, resizing) is fair-gpu-wait's.
    """

    count_share_power = 1  # power of the count share in the weight (fair-gpu-wait-perjobs-square uses 2)

    def _update_weights(self, now: float, pending: Sequence[Any]) -> list[float]:
        """Refresh the weights (wait share over job count share); returns the percentile wait per category."""
        p90_waits = super()._update_weights(now, pending)  # self.weights = queue time share per category
        counts = [0] * len(self.categories)
        index = self.categories.index
        for item in pending:
            counts[index(item[0])] += 1
        total = len(pending)
        weights = []
        for wait_share, count in zip(self.weights, counts):
            count_share = count / total if total else 0.0
            weights.append(wait_share / count_share**self.count_share_power if count_share else wait_share)
        self.weights = weights
        return p90_waits


class AdmissionPolicyFairGPUJobCountSquare(AdmissionPolicyFairGPUJobCount):
    """Fair-GPU Wait Per-Jobs Square (fair-gpu-wait-perjobs-square): fair-gpu-wait-perjobs with the count share squared.

    A category with many jobs in the queue is penalised more strongly than in fair-gpu-wait-perjobs::

        weight_c = wait_share_c / count_share_c ** 2
    """

    count_share_power = 2


# Aliases
FairGPUJobCountAdmission = AdmissionPolicyFairGPUJobCount
FairGPUJobCountSquareAdmission = AdmissionPolicyFairGPUJobCountSquare
