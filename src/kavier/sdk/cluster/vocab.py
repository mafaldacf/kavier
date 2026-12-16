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

    ``"none"`` (default) leaves every job as submitted; ``"fair-gpu"``
    re-sizes a job's GPU count to maximise fairness and throughput across pending jobs once the
    pending queue time of any category passes a threshold; ``"hold"`` (formerly ``"job-halt"``) sizes jobs like
    ``"fair-gpu"`` but never resizes them: a job whose size would change (grow or shrink) is held back, with its
    original size, until the starvation ends; ``"mix-fair-gpu-hold"`` is ``"fair-gpu"`` where a job
    that would be shrunk is held back (with its original size) until the starvation ends instead;
    ``"fair-gpu-jobcount"`` is ``"fair-gpu"`` whose category weights also penalise the categories with many
    pending jobs (queue time share divided by the squared pending job count share);
    ``"fair-gpu-no-recommender"`` is ``"fair-gpu"`` where the recommendation service does not pick the size: it
    resizes to the size with the best fairness index and only asks the service for the estimated duration.
    """

    NONE = "none"
    POLICY_FAIR_GPU = "fair-gpu"
    FAIR_GPU = "fair-gpu"
    FAIR_GPU_JOBCOUNT = "fair-gpu-jobcount"
    FAIR_GPU_NO_RECOMMENDER = "fair-gpu-no-recommender"
    POLICY_HOLD = "hold"
    HOLD = "hold"
    MIX_FAIR_GPU_HOLD = "mix-fair-gpu-hold"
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
