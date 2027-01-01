"""A cluster whose number of nodes changes during a run."""

from __future__ import annotations

import bisect
import math
from collections.abc import Iterable
from itertools import accumulate
from typing import NamedTuple


class ClusterSizeChange(NamedTuple):
    """From ``time_s`` on, the cluster has ``nodes`` nodes."""

    time_s: float
    nodes: int


class _Away(NamedTuple):
    """Node ``node_id`` takes no jobs from ``removed_s`` to ``back_s``, and is empty from ``left_s`` on."""

    node_id: int
    removed_s: float
    left_s: float
    back_s: float


class _Removed:
    """A node that is being removed. It still runs ``gpus_in_use`` GPUs of jobs that started before."""

    def __init__(self, since_s: float, gpus_in_use: int) -> None:
        self.since_s = since_s
        self.gpus_in_use = gpus_in_use
        self.left_s = math.inf if gpus_in_use else since_s


class ClusterSizeSchedule:
    """The nodes of the cluster over time, all with ``node_gpus`` GPUs. Use one per run.

    ``free`` has the free GPUs of each node, for the kernel to place jobs on. It covers ``largest`` nodes, and the nodes
    that are not in the cluster have 0.

    When the cluster shrinks, running jobs always finish. The nodes with the fewest GPUs in use are removed. They take
    no new jobs and leave the cluster when their last job ends. When it grows again, nodes that still run jobs come
    back first.
    """

    def __init__(self, num_nodes: int, node_gpus: int, changes: Iterable[ClusterSizeChange]) -> None:
        self._changes = sorted(changes, key=lambda change: change.time_s)  # stable: the last one wins on a tie
        sizes = [num_nodes, *(change.nodes for change in self._changes)]
        self.smallest, self.largest = min(sizes), max(sizes)
        if self.smallest < 1:
            raise ValueError("the cluster must always have at least 1 node")
        self.node_gpus = node_gpus
        self.free = [node_gpus] * num_nodes + [0] * (self.largest - num_nodes)
        self._next = 0
        self._removed = {node_id: _Removed(-math.inf, 0) for node_id in range(num_nodes, self.largest)}
        self._away: list[_Away] = []
        # (time, change of the GPUs that exist in ``largest`` nodes but take no jobs)
        self._unusable = [(-math.inf, (self.largest - num_nodes) * node_gpus)]

    @property
    def next_change_s(self) -> float | None:
        """When the next change happens, None when none is left."""
        return self._changes[self._next].time_s if self._next < len(self._changes) else None

    def release(self, node_id: int, gpus: int, time_s: float) -> None:
        """Give back the GPUs of a job that ended. A removed node keeps them, and leaves when it is empty."""
        removed = self._removed.get(node_id)
        if removed is None:
            self.free[node_id] += gpus
            return
        removed.gpus_in_use -= gpus
        self._unusable.append((time_s, gpus))
        if removed.gpus_in_use == 0:
            removed.left_s = time_s

    def advance(self, time_s: float) -> None:
        """Apply the changes up to ``time_s``, which never goes back. First release the jobs that end at ``time_s``."""
        while self._next < len(self._changes) and self._changes[self._next].time_s <= time_s:
            difference = self._changes[self._next].nodes - (self.largest - len(self._removed))
            if difference < 0:
                in_cluster = (node_id for node_id in range(self.largest) if node_id not in self._removed)
                emptiest = sorted(in_cluster, key=lambda node_id: (-self.free[node_id], -node_id))
                for node_id in emptiest[:-difference]:
                    self._remove(node_id, time_s)
            else:
                busiest = sorted(self._removed, key=lambda node_id: (-self._removed[node_id].gpus_in_use, node_id))
                for node_id in busiest[:difference]:
                    self._bring_back(node_id, time_s)
            self._next += 1

    def _remove(self, node_id: int, time_s: float) -> None:
        self._removed[node_id] = _Removed(time_s, self.node_gpus - self.free[node_id])
        self._unusable.append((time_s, self.free[node_id]))
        self.free[node_id] = 0

    def _bring_back(self, node_id: int, time_s: float) -> None:
        removed = self._removed.pop(node_id)
        self._away.append(_Away(node_id, removed.since_s, min(removed.left_s, time_s), time_s))
        self.free[node_id] = self.node_gpus - removed.gpus_in_use
        self._unusable.append((time_s, -self.free[node_id]))

    # The methods below are for the metrics, after the run

    def away(self) -> list[_Away]:
        """Every time a node was out of the cluster. ``back_s`` is infinite when it never came back."""
        still_away = [
            _Away(node_id, removed.since_s, removed.left_s, math.inf) for node_id, removed in self._removed.items()
        ]
        return self._away + still_away

    def unusable_gpus(self) -> tuple[list[float], list[int]]:
        """Times, and the GPUs of the ``largest`` nodes that take no jobs and run none, from each time on."""
        return [time_s for time_s, _ in self._unusable], list(accumulate(gpus for _, gpus in self._unusable))

    def gpus_over_time(self, t0: float, t_end: float) -> list[tuple[float, int]]:
        """``(time_s, GPUs in the cluster from then on)`` between ``t0`` and ``t_end``.

        A removed node counts until its last job ends.
        """
        events: dict[float, int] = {}
        gpus = self.largest * self.node_gpus
        for _, _, left_s, back_s in self.away():
            for time_s, change in ((left_s, -self.node_gpus), (back_s, self.node_gpus)):
                if left_s >= back_s:  # back before it was empty, so it never left
                    continue
                if time_s <= t0:
                    gpus += change
                elif time_s < t_end:
                    events[time_s] = events.get(time_s, 0) + change
        steps = [(t0, gpus)]
        for time_s in sorted(events):
            if events[time_s]:
                steps.append((time_s, steps[-1][1] + events[time_s]))
        return steps

    def absent_s(self, t0: float, t_end: float) -> list[float]:
        """Seconds between ``t0`` and ``t_end`` that each node was not in the cluster."""
        absent = [0.0] * self.largest
        for node_id, _, left_s, back_s in self.away():
            absent[node_id] += max(0.0, min(back_s, t_end) - max(left_s, t0))
        return absent


def value_at(times: list[float], values: list[int], time_s: float) -> int:
    """The value of a step series at ``time_s``. ``times`` are sorted and start before ``time_s``."""
    return values[bisect.bisect_right(times, time_s) - 1]
