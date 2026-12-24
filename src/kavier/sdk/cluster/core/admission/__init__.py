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
every arrival (not the jain-fair-hold policy, since it releases held jobs only when the action turns off).

*jain-fair-thr-resize* (:class:`AdmissionPolicyFairGPU`).
On every job arrival, while ``policy_action_enabled`` is on, candidate GPU counts are evaluated by balancing
per-job pending queue fairness (Jain's index computed over pending jobs) and normalized throughput gain.
Each category is weighted by its queue time share, so the categories whose jobs waited longest are favored.
Duration scales inversely with GPU count (or follows recommender throughput estimates). The other jain-fair policies
build on it.

*jain-fair-thr-resize-v2* (:class:`AdmissionPolicyFairGPUJobCount`). Like
jain-fair-thr-resize, but the category weight is its queue time share divided by its share of the pending jobs, so categories with
many jobs in the queue are penalized. :class:`AdmissionPolicyFairGPUJobCountSquare`
(``jain-fair-thr-resize-v2-square``) divides by the squared share instead, which penalizes them more strongly.

*jain-fair-oom-resize* (:class:`AdmissionPolicyFairGPUOOMOnly`).
Like jain-fair-thr-resize, but the recommendation service does not pick the size. It only gives the fewest GPUs the job needs to
avoid OOM (the min-GPU recommender), and the job is resized to the fairest size at or above it. The duration is
rescaled linearly. :class:`AdmissionPolicyFairGPUJobCountOOMOnly` (``jain-fair-oom-resize-v2``) does the
same with the weights of jain-fair-thr-resize-v2.

*alpha-fair-thr-resize* (:class:`AdmissionPolicyAlphaFair`). With the trigger of jain-fair-thr-resize, each
arriving job gets the prediction-aware α-fair size (α = 1) of the recommendation service (``POST /alpha-size``). It
grows from its minimum GPUs, one candidate size at a time (those of jain-fair-thr-resize), while it gains at least as
much log throughput per GPU as the largest gain of a queued job. It keeps that size when another arrival is likely
within the mean job duration (Poisson arrivals), and takes the largest candidate within the free GPUs otherwise, up to
the service's growth limit. The policy only sends the candidates, the free GPUs, that largest gain, the recent arrivals
and the mean duration. It needs the service.

*jain-fair-hold* (:class:`AdmissionPolicyHold`, alias ``job-halt``). Sizes each job like jain-fair-thr-resize
(asking the recommendation service, if any), but never resizes it: while ``policy_action_enabled`` is on, a newly
submitted job whose size would change (grow or shrink) is held back from entering the queue, with its original size,
until ``policy_action_enabled`` becomes false again.
"""

from kavier.sdk.cluster.core.admission.alpha_fair import (
    CEILING_SET_BY,
    AdmissionPolicyAlphaFair,
)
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

# When a policy acts: once the queue contention trigger is met, or on every arriving job (``continuous``)
ACTION_ON = ("trigger", "continuous")

__all__ = [
    "ACTION_ON",
    "CEILING_SET_BY",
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
    "AdmissionPolicyAlphaFair",
    "AdmissionPolicyHold",
    "AdmissionPolicyObserve",
    # jain-fair-thr-resize alias
    "FairGPUAdmission",
    # hold aliases
    "AdmissionPolicyHalt",
    "AdmissionPolicyJobHalt",
    "HaltAdmission",
    "HoldAdmission",
    "JobHaltAdmission",
    # jain-fair-thr-resize-v2 aliases
    "FairGPUJobCountAdmission",
    "FairGPUJobCountSquareAdmission",
    # jain-fair-oom-resize and jain-fair-oom-resize-v2 aliases
    "FairGPUOOMOnlyAdmission",
    "FairGPUJobCountOOMOnlyAdmission",
]
