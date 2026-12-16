"""Fair-GPU Job-Count admission policy: fair-gpu whose category weights also penalise crowded categories."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from kavier.sdk.cluster.core.admission.fair_gpu import AdmissionPolicyFairGPU


class AdmissionPolicyFairGPUJobCount(AdmissionPolicyFairGPU):
    """Fair-GPU Job-Count (fair-gpu-jobcount): fair-gpu, with the category weights also based on the job count.

    fair-gpu weighs a category by its share of the (epsilon-smoothed) percentile queue time of the pending jobs.
    Here that queue time share is divided by the square of the category's share of the pending jobs, so a category
    with many jobs in the queue is strongly penalised::

        weight_c      = wait_share_c / count_share_c ** 2
        wait_share_c  = (percentile_wait_c + epsilon) / (total_percentile_wait + K * epsilon)   (K = categories)
        count_share_c = pending_jobs_c / total_pending_jobs

    A category without pending jobs has no count share: it keeps its queue time share (fair-gpu's weight). Everything
    else (starvation trigger, candidate sizes, resizing) is fair-gpu's.
    """

    def _update_weights(self, now: float, pending: Sequence[Any]) -> list[float]:
        """Refresh the weights (wait share over squared job count share); returns the percentile wait per category."""
        p90_waits = super()._update_weights(now, pending)  # self.weights = queue time share per category
        counts = [0] * len(self.categories)
        for item in pending:
            counts[self.categories.index(item[0])] += 1
        total = len(pending)
        weights = []
        for wait_share, count in zip(self.weights, counts):
            count_share = count / total if total else 0.0
            weights.append(wait_share / count_share ** 2 if count_share else wait_share)
        self.weights = weights
        return p90_waits


# Aliases
FairGPUJobCountAdmission = AdmissionPolicyFairGPUJobCount
