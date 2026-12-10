"""Mix Fair-GPU Hold admission policy: fair-gpu, but a resize-down holds the job instead."""

from __future__ import annotations

from kavier.sdk.cluster.core.admission.fair_share import AdmissionPolicyFairShare
from kavier.sdk.cluster.core.admission.hold import AdmissionPolicyHold


class AdmissionPolicyMixFairShareHold(AdmissionPolicyHold):
    """Mix Fair-GPU Hold (mix-fair-gpu-hold): the fair-gpu policy, but a job it would shrink is held back instead.

    While the policy action is on, every newly-submitted job is sized like fair-gpu does it. A job that fair-gpu
    would grow (or keep) enters the queue with that size. A job that fair-gpu would shrink is not resized: it is held
    back from the queue (like :class:`AdmissionPolicyHold`) with its original size until the starvation ends, and is
    then released unchanged. A job is never shrunk.

    It differs from :class:`AdmissionPolicyHold` only in that a grow is applied (``admit`` is fair-gpu's) and only a
    shrink is held.
    """

    admit = AdmissionPolicyFairShare.admit  # resizes up; ``disallow_resize_down`` keeps it from shrinking

    def _is_held(self, gpus: int, target: int) -> bool:
        return target < gpus


# Aliases
MixFairShareHoldAdmission = AdmissionPolicyMixFairShareHold
