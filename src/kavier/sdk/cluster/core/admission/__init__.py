"""Admission policies for cluster job scheduling.

Stdlib-only (the kernels in :mod:`kavier.sdk.cluster.core.engine` import it).

*Categories.* Jobs are grouped by GPU count into configurable categories (:class:`Categories`). The
default is XS (1-2), S (3-8), M (9-16), L (17-32) and XL (> 32).

*Weights* (Part 1). On every job arrival the policy takes the ``percentile`` (``DEFAULT_PERCENTILE``, p90) of the
accumulated queue time (``now - submit_s``) of the pending jobs of each category. Category queue-time thresholds
grow with job size (``base_threshold_s`` times upper GPU bound). Epsilon-smoothed weights ensure all candidate
sizes are evaluated. A category triggers policy action when its percentile queue time exceeds its threshold, its
queue time share is at least ``DEFAULT_DOMINANT_SHARE`` (75%), and (under backfill) its overtaken count
meets ``DEFAULT_OVERTAKEN`` (0 by default: always met).

*Fair-GPU Admission Policy* (:class:`AdmissionPolicyFairGPU`, ``fair-gpu``).
On every job arrival, while ``policy_action_enabled`` is on, candidate GPU counts are evaluated by balancing
per-job pending queue fairness (Jain's index computed over pending jobs) and normalized throughput gain.
Duration scales inversely with GPU count (or follows recommender throughput estimates).

*Fair-GPU Job-Count Policy* (:class:`AdmissionPolicyFairGPUJobCount`, ``fair-gpu-jobcount``). Fair-GPU, but the
category weight is its queue time share divided by its squared share of the pending jobs, so categories with many
jobs in the queue are penalized.

*Fair-GPU No-Recommender Policy* (:class:`AdmissionPolicyFairGPUNoRecommender`, ``fair-gpu-no-recommender``).
Fair-GPU, but the recommendation service does not pick the size: a job is resized to the size with the best fairness
index, and the service is only asked for the estimated duration at that size.

*Hold Policy* (:class:`AdmissionPolicyHold`, ``hold``, alias ``job-halt``). Sizes each job like fair-gpu (asking the
recommendation service, if any), but never resizes it: while ``policy_action_enabled`` is on, a newly submitted job
whose size would change (grow or shrink) is held back from entering the queue, with its original size, until
``policy_action_enabled`` becomes false again.

*Mix Fair-GPU Hold Policy* (:class:`AdmissionPolicyMixFairGPUHold`, ``mix-fair-gpu-hold``). Fair-GPU, but a job
that fair-gpu would shrink is held back (like ``hold``, with its original size) until ``policy_action_enabled``
becomes false again instead of being resized down. Jobs fair-gpu grows or keeps enter the queue as in fair-gpu.
"""

from kavier.sdk.cluster.core.admission.base import (
    DEFAULT_ALPHA,
    DEFAULT_BASE_THRESHOLD_S,
    DEFAULT_CATEGORIES,
    DEFAULT_DOMINANT_SHARE,
    DEFAULT_MAX_GROWTH_FACTOR,
    DEFAULT_PERCENTILE,
    DEFAULT_OVERTAKEN,
    BaseAdmission,
    Categories,
    FairnessCandidates,
    FairestGpus,
    Recommendation,
    Resize,
    _fits_evenly,
    compute_scaled_duration_s,
    p90,
    percentile,
    resized_nodes,
    weighted_jain,
    weighted_jain_per_job,
)
from kavier.sdk.cluster.core.admission.fair_gpu import (
    AdmissionPolicyFairGPU,
    FairGPUAdmission,
)
from kavier.sdk.cluster.core.admission.fair_gpu_jobcount import (
    AdmissionPolicyFairGPUJobCount,
    FairGPUJobCountAdmission,
)
from kavier.sdk.cluster.core.admission.fair_gpu_no_recommender import (
    AdmissionPolicyFairGPUNoRecommender,
    FairGPUNoRecommenderAdmission,
)
from kavier.sdk.cluster.core.admission.hold import (
    AdmissionPolicyHalt,
    AdmissionPolicyHold,
    AdmissionPolicyJobHalt,
    HaltAdmission,
    HoldAdmission,
    JobHaltAdmission,
)
from kavier.sdk.cluster.core.admission.observe import AdmissionPolicyObserve
from kavier.sdk.cluster.core.admission.mix_fair_gpu_hold import (
    AdmissionPolicyMixFairGPUHold,
    MixFairGPUHoldAdmission,
)

__all__ = [
    # constants
    "DEFAULT_ALPHA",
    "DEFAULT_BASE_THRESHOLD_S",
    "DEFAULT_CATEGORIES",
    "DEFAULT_DOMINANT_SHARE",
    "DEFAULT_MAX_GROWTH_FACTOR",
    "DEFAULT_PERCENTILE",
    "DEFAULT_OVERTAKEN",
    # types
    "BaseAdmission",
    "Categories",
    "FairnessCandidates",
    "FairestGpus",
    "Recommendation",
    "Resize",
    # functions
    "compute_scaled_duration_s",
    "p90",
    "percentile",
    "resized_nodes",
    "weighted_jain",
    "weighted_jain_per_job",
    # policies
    "AdmissionPolicyFairGPU",
    "AdmissionPolicyFairGPUJobCount",
    "AdmissionPolicyFairGPUNoRecommender",
    "AdmissionPolicyHold",
    "AdmissionPolicyMixFairGPUHold",
    "AdmissionPolicyObserve",
    # fair-gpu alias
    "FairGPUAdmission",
    # hold aliases
    "AdmissionPolicyHalt",
    "AdmissionPolicyJobHalt",
    "HaltAdmission",
    "HoldAdmission",
    "JobHaltAdmission",
    # fair-gpu-jobcount alias
    "FairGPUJobCountAdmission",
    # fair-gpu-no-recommender alias
    "FairGPUNoRecommenderAdmission",
    # mix-fair-gpu-hold alias
    "MixFairGPUHoldAdmission",
]
