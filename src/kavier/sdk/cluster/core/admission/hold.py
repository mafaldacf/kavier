"""Hold (job-halt) admission policy."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from kavier.sdk.cluster.core.admission.base import (
    DEFAULT_BASE_THRESHOLD_S,
    BaseAdmission,
    Categories,
)


class AdmissionPolicyHold(BaseAdmission):
    """Hold admission policy (hold / job-halt): halts newly-submitted jobs whose category is different
    from the dominant starved category while policy_action_enabled is True.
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
    ) -> None:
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
