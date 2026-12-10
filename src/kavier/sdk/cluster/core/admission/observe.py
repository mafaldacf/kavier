"""Passive admission policy (``admission="none"``): changes nothing, only records the Jain fairness index."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from kavier.sdk.cluster.core.admission.base import BaseAdmission


class AdmissionPolicyObserve(BaseAdmission):
    """Never resizes or holds a job. It refreshes the category weights like the other policies (same starvation checks)
    so the Jain index it records at each admission (``jain_trace``) is comparable with theirs."""

    def nodes_after_admit(self, idx: int, nodes: int, gpus: int, node_capacities: Sequence[int]) -> int:
        """Jobs keep the nodes they asked for."""
        return nodes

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
        """Return the job unchanged."""
        if is_backfill:
            self.check_starvation(now, pending)
        else:
            self.check_hol_blocking(now, pending)
        return gpus, duration_s
