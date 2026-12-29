"""Sizes the policies weigh and pick, and the nodes and duration of a resized job."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import NamedTuple


class Resize(NamedTuple):
    """One admission decision that changed a job: GPUs and duration (None: unknown) before and after."""

    orig_gpus: int
    orig_duration_s: float | None
    new_gpus: int
    new_duration_s: float | None


@dataclass(frozen=True)
class FairnessCandidates:
    """One candidate job size weighed by the admission policy."""

    gpus: int
    nodes: int
    jain_index: float


class FairestGpus(NamedTuple):
    """The GPU counts the policy weighed for a job, ordered by the weighted Jain index they would give."""

    gpus: int  # the count the policy picks under its limits (growth cap, no shrink)
    jain_index: float  # Jain index of ``gpus``
    nodes: int  # nodes the policy gives the job at ``gpus``
    target: int  # the best count if nothing limited the job (only the cluster capacity)
    targets_by_fairness: list[FairnessCandidates]  # every count within the limits, best Jain index first


def compute_scaled_duration_s(duration_s: float, old_gpus: int, new_gpus: int) -> float:
    """Duration of a job resized from ``old_gpus`` to ``new_gpus``: ``duration_s * old_gpus / new_gpus``.

    Linear scaling (GPU-time conserved), not rounded, like the service's ``est_duration_linear_s``; a job never
    drops below 1s.
    """
    return max(1.0, duration_s * old_gpus / new_gpus)


def _fits_evenly(gpus: int, capacities: Sequence[int]) -> bool:
    """True if ``gpus`` split evenly over these nodes fits each node.

    ``capacities`` must be sorted largest first: the first ``gpus % len(capacities)`` nodes get one GPU
    more than the rest, so the biggest nodes take the biggest shares.
    """
    share, extra = divmod(gpus, len(capacities))
    return all(
        capacity >= share + (1 if position < extra else 0)
        for position, capacity in enumerate(capacities)
    )


def resized_nodes(nodes: int, gpus: int, node_capacities: Sequence[int]) -> int:
    """Node count for a job resized to ``gpus``: its requested ``nodes``, increased until the job fits.

    A consolidated job splits its GPUs evenly over that many nodes. The request is first limited to at most
    ``gpus`` nodes. When all nodes have the same size that is simply ``ceil(gpus / node_gpus)`` nodes at
    least, and at most every node. Otherwise this returns the first node count whose split fits on the
    largest nodes of the cluster, or the starting count if even all nodes are not enough.
    """
    start = max(1, min(nodes, gpus))
    if len(set(node_capacities)) == 1:  # homogeneous cluster
        return min(len(node_capacities), max(start, math.ceil(gpus / node_capacities[0])))
    largest_first = sorted(node_capacities, reverse=True)
    for count in range(start, len(largest_first) + 1):
        if _fits_evenly(gpus, largest_first[:count]):
            return count
    return start
