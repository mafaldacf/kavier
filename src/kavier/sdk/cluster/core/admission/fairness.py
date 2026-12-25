"""Percentiles and Jain's fairness index of the pending queue."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import chain
from typing import Any, NamedTuple

from kavier.sdk.cluster.core.admission.categories import Categories

DEFAULT_PERCENTILE = 90.0  # percentile (0-100] of the pending queue time used by the policy


def percentile(values: Sequence[float], pct: float = DEFAULT_PERCENTILE) -> float:
    """Nearest-rank ``pct``-th percentile, ``pct`` in (0, 100] (``0.0`` for an empty sequence)."""
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[math.ceil(pct / 100.0 * len(ordered)) - 1]


def p90(values: Sequence[float]) -> float:
    """Nearest-rank 90th percentile (``0.0`` for an empty sequence)."""
    return percentile(values, 90.0)


def weighted_jain(allocated: Sequence[float], weights: Sequence[float], one_sided: int | None = None) -> float:
    """Jain's fairness index of ``allocated[c] / weights[c]`` over the categories with ``weights[c] > 0``.

    1.0 means the allocation is proportional to the weights. Categories with weight 0 are ignored. With
    ``one_sided`` (a category index), that category's share is capped at the mean share of the other
    weighted categories, so holding more than its weight is not penalised (holding less still is).
    """
    weighted = [(c, a / w) for c, (a, w) in enumerate(zip(allocated, weights)) if w > 0]
    others = [s for c, s in weighted if c != one_sided]
    if one_sided is not None and others and len(others) < len(weighted):
        cap = sum(others) / len(others)
        shares = [min(s, cap) if c == one_sided else s for c, s in weighted]
    else:
        shares = [s for _, s in weighted]
    squares = sum(s * s for s in shares)
    if squares == 0:
        return 1.0
    return min(1.0, sum(shares) ** 2 / (len(shares) * squares))  # rounding can give 1.0000000000000002


def weighted_jain_per_job(
    pending_jobs: Sequence[Any],
    candidate_gpus: int,
    weights: Sequence[float],
    categories: Categories,
    orig_gpus: int | None = None,
) -> float:
    """Jain's fairness index over the shares of all N pending jobs, including the arriving job at candidate size.

    ``orig_gpus`` picks the category whose weight scores the arriving job (default: ``candidate_gpus``). Pass the
    requested size so every candidate is scored with the same weight, which does not jump at category borders.

    share_j = pending_gpus_j / weight_{c(j)}
    Jain = (sum(shares))^2 / (N * sum(shares^2))

    To score many candidate sizes against the same queue, call :func:`queue_shares` once and
    :func:`jain_with_candidate` per size instead: the result is the same float.
    """
    return jain_with_candidate(
        queue_shares(pending_jobs, weights, categories), candidate_gpus, weights, categories, orig_gpus
    )


class QueueShares(NamedTuple):
    """The shares of the pending jobs and their squares, in queue order."""

    shares: list[float]
    squares: list[float]


@dataclass
class JainSum:
    """Running sum and count of the per-job Jain indexes, for the average when the trace is not kept."""

    total: float = 0.0
    count: int = 0

    def add(self, jain: float) -> None:
        self.total += jain
        self.count += 1


def _job_share(gpus: int, weights: Sequence[float], categories: Categories, orig_gpus: int | None = None) -> float:
    """``gpus`` over the weight of the category of ``orig_gpus`` (default: ``gpus``).

    1.0 without weights, and a near-0 weight for weight 0.
    """
    w = weights[categories.index(gpus if orig_gpus is None else orig_gpus)] if weights else 1.0
    return gpus / w if w > 0 else gpus / 1e-12


def queue_shares(pending_jobs: Sequence[Any], weights: Sequence[float], categories: Categories) -> QueueShares:
    """The queue's part of :func:`weighted_jain_per_job`, which is the same for every candidate size.

    A pending item is ``(gpus, ...)`` or a plain GPU count.
    """
    # Jobs of the same size have the same share, so compute it once per size. ``_job_share`` keeps the float the same.
    share_of: dict[int, float] = {}
    shares = []
    for item in pending_jobs:
        gpus = item[0] if isinstance(item, (tuple, list)) else item
        share = share_of.get(gpus)
        if share is None:
            share = share_of[gpus] = _job_share(gpus, weights, categories)
        shares.append(share)
    return QueueShares(shares, [s * s for s in shares])


def jain_with_candidate(
    queue: QueueShares,
    candidate_gpus: int,
    weights: Sequence[float],
    categories: Categories,
    orig_gpus: int | None = None,
) -> float:
    """:func:`weighted_jain_per_job` from the queue's part (:func:`queue_shares`) and one candidate size."""
    share = _job_share(candidate_gpus, weights, categories, orig_gpus)
    # Built-in sum() over the same values in the same order as one list of all shares. Since Python 3.12 sum() is
    # compensated, so "sum of the queue + share" could round differently.
    sum_shares = sum(chain(queue.shares, (share,)))
    sum_squares = sum(chain(queue.squares, (share * share,)))
    if sum_squares == 0:
        return 1.0
    n = len(queue.shares) + 1
    return min(1.0, (sum_shares ** 2) / (n * sum_squares))  # rounding can give 1.0000000000000002
