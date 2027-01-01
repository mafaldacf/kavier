"""VC quotas that change during a run, e.g. the GPUs each VC has on each day."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import NamedTuple


class VcQuotaChange(NamedTuple):
    """From ``time_s`` on, the quota of ``vc`` is ``gpus``."""

    time_s: float
    vc: str
    gpus: int


class VcQuotaSchedule:
    """The quota of each VC over time.

    ``now`` has the quotas at the current time. :meth:`advance` updates this dict in place, so a kernel can read it like
    quotas that never change.

    ``quotas`` are the quotas at the start of the run. A VC without one has no limit, so it cannot have changes.
    """

    def __init__(self, quotas: Mapping[str, int], changes: Iterable[VcQuotaChange]) -> None:
        self._changes = sorted(changes, key=lambda change: change.time_s)  # stable: the last one wins on a tie
        unknown = sorted({change.vc for change in self._changes} - quotas.keys())
        if unknown:
            raise ValueError(f"VC(s) {unknown} have quota changes but no quota at the start")
        self._next = 0
        self._start = dict(quotas)
        self._changes_of: dict[str, list[VcQuotaChange]] = {vc: [] for vc in quotas}
        for change in self._changes:
            self._changes_of[change.vc].append(change)
        self.now: dict[str, int] = dict(quotas)

    @property
    def next_change_s(self) -> float | None:
        """When the next change happens, None when none is left."""
        return self._changes[self._next].time_s if self._next < len(self._changes) else None

    def advance(self, time_s: float) -> None:
        """Apply the changes up to ``time_s``. The time never goes back."""
        while self._next < len(self._changes) and self._changes[self._next].time_s <= time_s:
            change = self._changes[self._next]
            self.now[change.vc] = change.gpus
            self._next += 1

    def first_open_quota(self, vc: str, time_s: float) -> int:
        """The quota of ``vc`` at ``time_s``. While the VC is closed (0 GPUs), the quota it opens with later.

        0 when the VC never opens again.
        """
        quota = self._start[vc]
        for change in self._changes_of[vc]:
            if change.time_s > time_s and quota >= 1:
                break
            quota = change.gpus
        return quota
