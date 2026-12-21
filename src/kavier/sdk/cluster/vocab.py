"""Cluster-scheduling vocabularies: the scheduling ``Policy`` and the oversized-job ``Oversized`` mode.

``StrEnum`` members are ``str``, so ``Policy.CONSOLIDATED_FCFS == "consolidated-fcfs"`` and the public
``schedule(policy=...)`` boundary keeps accepting plain strings unchanged. These live in their own
stdlib-only module (not in ``facade.py``) because the scheduling kernel in ``core/engine.py`` needs
``Oversized`` while ``facade.py`` imports the engine — defining them in the facade would create an
import cycle.
"""

from __future__ import annotations

from enum import StrEnum


class Policy(StrEnum):
    """Scheduling discipline for :func:`kavier.sdk.cluster.schedule`.

    ``distributed-*`` spread jobs (tight-pack, ignoring each job's ``nodes`` request); ``consolidated-*``
    gang-place, honouring ``nodes`` (one replica per distinct co-located node). ``*-fcfs`` is strict
    head-of-line first-come-first-served; ``*-backfill`` is FIFO with aggressive backfill.
    """

    DISTRIBUTED_FCFS = "distributed-fcfs"
    DISTRIBUTED_BACKFILL = "distributed-backfill"
    CONSOLIDATED_FCFS = "consolidated-fcfs"
    CONSOLIDATED_BACKFILL = "consolidated-backfill"


class Oversized(StrEnum):
    """How to treat a job requesting more GPUs than the whole cluster or than its VC's quota.

    ``"cap"`` clamps the job's GPU count to the cluster total (and to its VC quota); ``"drop"``
    silently skips it; ``"strict"`` raises a :class:`ValueError` before simulation begins if any job
    exceeds capacity or its VC quota.
    """

    CAP = "cap"
    DROP = "drop"
    STRICT = "strict"


class Admission(StrEnum):
    """Admission policy applied to every newly-submitted job (see :mod:`kavier.sdk.cluster.core.admission`).

    ``"none"`` (default) leaves every job as submitted; ``"fair-gpu-wait"``
    re-sizes a job's GPU count to maximise fairness and throughput across pending jobs once the
    pending queue time of any category passes a threshold (each category is weighted by its share of the queue
    time, so categories whose jobs waited longest are favoured); ``"fair-gpu-hold"`` (formerly ``"job-halt"``) sizes jobs like
    ``"fair-gpu-wait"`` but never resizes them: a job whose size would change (grow or shrink) is held back,
    with its original size, until the starvation ends;
    ``"fair-gpu-wait-perjobs"`` is ``"fair-gpu-wait"`` whose category weights also penalise the categories with
    many pending jobs (queue time share divided by the pending job count share); ``"fair-gpu-wait-perjobs-square"``
    divides by the squared share instead;
    ``"fair-gpu-wait-oom-floor-only"`` is ``"fair-gpu-wait"`` where the recommendation service does not pick the
    size: it only gives the fewest GPUs the job needs to avoid OOM, and the job is resized to the fairest size at or
    above it (the duration is rescaled linearly). It needs the service. ``"fair-gpu-wait-perjobs-oom-floor-only"`` is
    the same with the weights of ``"fair-gpu-wait-perjobs"``.
    """

    NONE = "none"
    FAIR_GPU_WAIT = "fair-gpu-wait"
    FAIR_GPU_WAIT_PERJOBS = "fair-gpu-wait-perjobs"
    FAIR_GPU_WAIT_PERJOBS_SQUARE = "fair-gpu-wait-perjobs-square"
    FAIR_GPU_WAIT_OOM_FLOOR_ONLY = "fair-gpu-wait-oom-floor-only"
    FAIR_GPU_WAIT_PERJOBS_OOM_FLOOR_ONLY = "fair-gpu-wait-perjobs-oom-floor-only"
    FAIR_GPU_HOLD = "fair-gpu-hold"
    POLICY_JOB_HALT = "job-halt"
    POLICY_HALT = "job-halt"


class PlacementStrategy(StrEnum):
    """Node-selection strategy for consolidated placement (:func:`place_consolidated`).

    ``"pack"`` prefers the least-free node first (bin-packing / tightest-fit), filling nodes before
    moving on to fresh ones — keeps whole nodes open for large jobs. ``"spread"`` prefers the
    most-free node first, mirroring the Kubernetes ``LeastAllocated`` scorer: jobs are distributed
    evenly across nodes rather than consolidated onto as few as possible.

    Only affects the ``consolidated-*`` scheduling policies; the ``distributed-*`` policies use
    :func:`place` (tight-pack only) and are unaffected.
    """

    PACK = "pack"
    SPREAD = "spread"
