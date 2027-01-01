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
    """Admission policy applied to every newly-submitted job (see :mod:`admission_policies`).

    ``"none"`` (default) leaves every job as submitted; ``"jain-fair-thr-resize"``
    re-sizes a job's GPU count to maximise fairness and throughput across pending jobs once the
    pending queue time of any category passes a threshold (each category is weighted by its share of the queue
    time, so categories whose jobs waited longest are favoured); ``"jain-fair-hold"`` (formerly ``"job-halt"``) sizes
    jobs like ``"jain-fair-thr-resize"`` but never resizes them: a job whose size would change (grow or shrink) is held
    back, with its original size, until the starvation ends;
    ``"jain-fair-thr-resize-count-penalty"`` is ``"jain-fair-thr-resize"`` whose category weights also penalise
    the categories with many pending jobs (queue time share divided by the pending job count share);
    ``"jain-fair-thr-resize-count-penalty-square"`` divides by the squared share instead;
    ``"jain-fair-oom-resize"`` is ``"jain-fair-thr-resize"`` where the recommendation service ignores the throughputs:
    it picks the fairest size at or above the fewest GPUs the job needs to avoid OOM. The duration comes from the
    service (``POST /predictions/duration``), and is rescaled linearly only when the service has no estimate. It needs
    the service. ``"jain-fair-oom-resize-count-penalty"`` is the same
    with the weights of ``"jain-fair-thr-resize-count-penalty"``.
    ``"alpha-fair-thr-resize"`` has the same trigger and gives each arriving job the prediction-aware α-fair size
    of the recommendation service (``POST /policies/alpha-fair``): it grows one candidate size at a time while it gains
    as much log throughput per GPU as a queued job would, and takes the largest candidate within the free GPUs, up to
    the service's growth limit, when no other arrival is expected. It needs the service.
    ``"min-gpus"`` gives each arriving job the fewest GPUs that avoid OOM (``POST /predictions/min-gpus``), and
    ``"prefer-8-gpus"`` gives it 8 GPUs, or the closest size it can run with. Both ignore the queue and the trigger, and
    need the service.
    """

    NONE = "none"
    JAIN_FAIR_THR_RESIZE = "jain-fair-thr-resize"
    JAIN_FAIR_THR_RESIZE_COUNT_PENALTY = "jain-fair-thr-resize-count-penalty"
    JAIN_FAIR_THR_RESIZE_COUNT_PENALTY_SQUARE = "jain-fair-thr-resize-count-penalty-square"
    JAIN_FAIR_OOM_RESIZE = "jain-fair-oom-resize"
    JAIN_FAIR_OOM_RESIZE_COUNT_PENALTY = "jain-fair-oom-resize-count-penalty"
    JAIN_FAIR_HOLD = "jain-fair-hold"
    ALPHA_FAIR_THR_RESIZE = "alpha-fair-thr-resize"
    MIN_GPUS = "min-gpus"
    PREFER_8_GPUS = "prefer-8-gpus"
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
