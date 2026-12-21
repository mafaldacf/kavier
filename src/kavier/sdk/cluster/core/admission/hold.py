"""Hold (job-halt) admission policy."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from kavier.sdk.cluster.core.admission.base import (
    DEFAULT_BASE_THRESHOLD_S,
    BaseAdmission,
    Categories,
)
from kavier.sdk.cluster.core.admission.fair_gpu import AdmissionPolicyFairGPU


class AdmissionPolicyHaltBase(BaseAdmission):
    """Halt mechanism shared by the hold policies: the buffer of held jobs and its records.

    Subclasses decide which arrivals are held (:meth:`should_halt`) and what the others run with (``admit``).
    """

    # Per-job records read after the run: shared by the per-VC copies (see ``BaseAdmission.for_queue``)
    shared_across_queues = ("halted_indices", "halted_at_s", "halted_by", "released_at_s")

    def __init__(
        self,
        base_threshold_s: float = DEFAULT_BASE_THRESHOLD_S,
        categories: Categories | None = None,
        dominant_share: float | None = None,
        percentile: float | None = None,
        trigger_overtaken: int | None = None,
        trigger_hol_blocked_jobs: int | None = None,
        continuous: bool = False,
    ) -> None:
        # Held jobs are released only when the policy action turns off, which never happens with ``continuous``
        if continuous:
            raise ValueError(
                "continuous does not work with the fair-gpu-hold policy: its held jobs would never be released"
            )
        super().__init__(
            base_threshold_s=base_threshold_s,
            categories=categories,
            dominant_share=dominant_share,
            percentile=percentile,
            trigger_overtaken=trigger_overtaken,
            trigger_hol_blocked_jobs=trigger_hol_blocked_jobs,
        )
        self.halted_indices: set[int] = set()  # indices of all jobs that were halted
        self.halted_queue: list[tuple] = []  # jobs currently held back from entering the queue
        self.halted_at_s: dict[int, float] = {}  # job idx -> when it was halted (only halted jobs)
        self.halted_by: dict[int, str] = {}  # job idx -> dominant starved category at that moment (halted jobs)
        self.released_at_s: dict[int, float] = {}  # job idx -> when it was released to the queue (halted jobs)

    def should_halt(self, idx: int, gpus: int) -> bool:
        """True if the job should be halted instead of entering the queue."""
        raise NotImplementedError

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


class AdmissionPolicyHold(AdmissionPolicyFairGPU, AdmissionPolicyHaltBase):
    """Hold admission policy (fair-gpu-hold / job-halt): a job fair-gpu-wait would resize is held back instead.

    While ``policy_action_enabled`` is on, each newly-submitted job is evaluated like fair-gpu-wait does it: the
    fairest size within the limits, then the recommendation service (if configured) for the size to run it with. If that
    size differs from the one the job asked for (a grow or a shrink), the job is held back from the queue with its
    original size until the starvation ends, then released unchanged. A job whose size would not change enters the
    queue as submitted. A job is never resized. A job with 0 GPUs or of 0 seconds is never held, because it uses no
    GPU time. A job with empty training metadata is judged by its fairest size only, because the service cannot
    estimate its throughput.

    It is both a fair-gpu policy (``resizes`` ...) and a hold policy (``halted_indices`` ...), so the engine
    (``should_halt`` / ``halt`` / ``release_halted``) and the result records treat it as both.
    """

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
        """True if the policy action is on and fair-gpu-wait would give job ``idx`` a size other than it asked for.

        Judged against the queue of the last :meth:`check_starvation` / :meth:`check_hol_blocking` (the jobs waiting before this arrival).
        """
        if not self.policy_action_enabled or self._is_zero_sized(idx, gpus):
            return False
        duration_s = float(self.job_specs.get(idx, {}).get("duration_s", 0.0))
        return self._resize_target(idx, gpus, duration_s, self._queue_at_check) != gpus

    def _resize_target(self, idx: int, gpus: int, duration_s: float, pending: Sequence[Any]) -> int:
        """GPU count fair-gpu-wait would run job ``idx`` with, as in :meth:`AdmissionPolicyFairGPU.admit`.

        Nothing is recorded.
        """
        best = self._fairest_gpus_within_limits(idx, gpus, pending).gpus
        if best == gpus:
            return gpus
        recommended, source, _ = self._query_recommender_service(idx, gpus, duration_s, best)
        if recommended is None and source == "fallback":  # no answer from the service: fair-gpu-wait skips resize
            return gpus
        return recommended.gpus if recommended is not None else best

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
        """Admit method for AdmissionPolicyHold (jobs are not resized)."""
        if is_backfill:
            self.check_starvation(now, pending)
        else:
            self.check_hol_blocking(now, pending)
        return gpus, duration_s


# Aliases for backward compatibility
AdmissionPolicyJobHalt = AdmissionPolicyHold
AdmissionPolicyHalt = AdmissionPolicyHold
HoldAdmission = AdmissionPolicyHold
HaltAdmission = AdmissionPolicyHold
JobHaltAdmission = AdmissionPolicyHold
