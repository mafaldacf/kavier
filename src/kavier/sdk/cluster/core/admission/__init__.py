"""Admission policies for cluster job scheduling.

Stdlib-only (the kernels in :mod:`kavier.sdk.cluster.core.engine` import it).

*Categories.* Jobs are grouped by GPU count into configurable categories (:class:`Categories`). The
default is XS (1-2), S (3-8), M (9-16), L (17-32) and XL (> 32).

*Weights* (Part 1). On every job arrival the policy takes the ``percentile`` (``DEFAULT_PERCENTILE``, p90) of the
accumulated queue time (``now - submit_s``) of the pending jobs of each category. Category queue-time thresholds
grow with job size (``base_threshold_s`` times upper GPU bound). Epsilon-smoothed weights ensure all candidate
sizes are evaluated. A category triggers policy action when its percentile queue time exceeds its threshold, its
queue time share is at least ``DEFAULT_DOMINANT_SHARE`` (75%), and (under backfill) its overtaken count
meets ``DEFAULT_OVERTAKEN`` (0 by default: always met). With ``continuous`` the policy skips this trigger and acts on
every arrival (not the fair-gpu-hold policy, since it releases held jobs only when the action turns off).

*Fair-GPU Wait Admission Policy* (:class:`AdmissionPolicyFairGPU`, ``fair-gpu-wait``).
On every job arrival, while ``policy_action_enabled`` is on, candidate GPU counts are evaluated by balancing
per-job pending queue fairness (Jain's index computed over pending jobs) and normalized throughput gain.
Each category is weighted by its queue time share, so the categories whose jobs waited longest are favored.
Duration scales inversely with GPU count (or follows recommender throughput estimates). The other fair-gpu policies
build on it.

*Fair-GPU Wait Per-Jobs Policy* (:class:`AdmissionPolicyFairGPUJobCount`, ``fair-gpu-wait-perjobs``). Fair-GPU
Wait, but the category weight is its queue time share divided by its share of the pending jobs, so categories with
many jobs in the queue are penalized. :class:`AdmissionPolicyFairGPUJobCountSquare`
(``fair-gpu-wait-perjobs-square``) divides by the squared share instead, which penalizes them more strongly.

*Fair-GPU Wait OOM-Floor-Only Policy* (:class:`AdmissionPolicyFairGPUOOMOnly`, ``fair-gpu-wait-oom-floor-only``).
Fair-GPU Wait, but the recommendation service does not pick the size. It only gives the fewest GPUs the job needs to
avoid OOM (the min-GPU recommender), and the job is resized to the fairest size at or above it. The duration is
rescaled linearly. :class:`AdmissionPolicyFairGPUJobCountOOMOnly` (``fair-gpu-wait-perjobs-oom-floor-only``) does the
same with the weights of fair-gpu-wait-perjobs.

*Hold Policy* (:class:`AdmissionPolicyHold`, ``fair-gpu-hold``, alias ``job-halt``). Sizes each job like fair-gpu-wait
(asking the recommendation service, if any), but never resizes it: while ``policy_action_enabled`` is on, a newly
submitted job whose size would change (grow or shrink) is held back from entering the queue, with its original size,
until ``policy_action_enabled`` becomes false again.
"""

from kavier.sdk.cluster.core.admission.base import (
    DEFAULT_BASE_THRESHOLD_S,
    DEFAULT_CATEGORIES,
    DEFAULT_DOMINANT_SHARE,
    DEFAULT_MAX_GROWTH_FACTOR,
    DEFAULT_MAX_SHRINK_FACTOR,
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
    AdmissionPolicyFairGPUJobCountSquare,
    FairGPUJobCountAdmission,
    FairGPUJobCountSquareAdmission,
)
from kavier.sdk.cluster.core.admission.fair_gpu_oom_only import (
    AdmissionPolicyFairGPUJobCountOOMOnly,
    AdmissionPolicyFairGPUOOMOnly,
    FairGPUJobCountOOMOnlyAdmission,
    FairGPUOOMOnlyAdmission,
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

__all__ = [
    # constants
    "DEFAULT_BASE_THRESHOLD_S",
    "DEFAULT_CATEGORIES",
    "DEFAULT_DOMINANT_SHARE",
    "DEFAULT_MAX_GROWTH_FACTOR",
    "DEFAULT_MAX_SHRINK_FACTOR",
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
    "AdmissionPolicyFairGPUJobCountSquare",
    "AdmissionPolicyFairGPUOOMOnly",
    "AdmissionPolicyFairGPUJobCountOOMOnly",
    "AdmissionPolicyHold",
    "AdmissionPolicyObserve",
    # fair-gpu-wait alias
    "FairGPUAdmission",
    # hold aliases
    "AdmissionPolicyHalt",
    "AdmissionPolicyJobHalt",
    "HaltAdmission",
    "HoldAdmission",
    "JobHaltAdmission",
    # fair-gpu-wait-perjobs aliases
    "FairGPUJobCountAdmission",
    "FairGPUJobCountSquareAdmission",
    # fair-gpu-wait-oom-floor-only and fair-gpu-wait-perjobs-oom-floor-only aliases
    "FairGPUOOMOnlyAdmission",
    "FairGPUJobCountOOMOnlyAdmission",
]
