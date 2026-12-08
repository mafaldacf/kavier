"""Mix Fair-GPU Hold admission policy: fair-gpu, but a resize-down holds the job instead."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from kavier.sdk.cluster.core.admission.fair_share import AdmissionPolicyFairShare
from kavier.sdk.cluster.core.admission.hold import AdmissionPolicyHold


class AdmissionPolicyMixFairShareHold(AdmissionPolicyFairShare, AdmissionPolicyHold):
    """Mix Fair-GPU Hold (mix-fair-gpu-hold): the fair-gpu policy, but a job it would shrink is held back instead.

    While the policy action is on, every newly-submitted job is sized like fair-gpu does it. A job that fair-gpu
    would grow (or keep) enters the queue with that size. A job that fair-gpu would shrink is not resized: it is held
    back from the queue (like :class:`AdmissionPolicyHold`) with its original size until the starvation ends, and is
    then released unchanged. A job is never shrunk.

    It is both a fair-gpu policy (``resizes`` ...) and a hold policy (``halted_indices`` ...), so the engine (``should_halt``
    / ``halt`` / ``release_halted``) and the result records treat it as both.
    """

    disallow_resize_down = True  # ``admit`` never shrinks: the jobs it would shrink are held by ``should_halt``

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._queue_at_check: Sequence[Any] = ()  # pending queue of the last starvation / HOL-blocking check

    def check_starvation(self, now: float, pending: Sequence[Any]) -> None:
        super().check_starvation(now, pending)
        self._queue_at_check = list(pending)

    def check_hol_blocking(self, now: float, pending: Sequence[Any]) -> None:
        super().check_hol_blocking(now, pending)
        self._queue_at_check = list(pending)

    def should_halt(self, idx: int, gpus: int) -> bool:
        """True if the policy action is on and fair-gpu would give job ``idx`` fewer GPUs than the ``gpus`` it asked for.

        Judged against the queue of the last :meth:`check_starvation` / :meth:`check_hol_blocking` (the jobs waiting before this arrival).
        """
        if not self.policy_action_enabled:
            return False
        duration_s = float(self.job_specs.get(idx, {}).get("duration_s", 0.0))
        return self._resize_target(idx, gpus, duration_s, self._queue_at_check) < gpus

    def _resize_target(self, idx: int, gpus: int, duration_s: float, pending: Sequence[Any]) -> int:
        """GPU count fair-gpu would run job ``idx`` with, as in :meth:`AdmissionPolicyFairShare.admit` (without recording it)."""
        best = self._fairest_gpus_within_limits(idx, gpus, pending).gpus
        if best == gpus:
            return gpus
        recommended, source, _ = self._query_recommender_service(idx, gpus, duration_s, best)
        if recommended is None and source == "fallback":  # the service had no answer: fair-gpu skips the resize
            return gpus
        return recommended.gpus if recommended is not None else best


# Aliases
MixFairShareHoldAdmission = AdmissionPolicyMixFairShareHold
