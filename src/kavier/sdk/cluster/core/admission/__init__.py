"""Admission policies for cluster job scheduling.

Stdlib-only (the kernels in :mod:`kavier.sdk.cluster.core.engine` import it).

*Categories.* Jobs are grouped by GPU count into configurable categories (:class:`Categories`). The
default is XS (1-2), S (3-8), M (9-16), L (17-32) and XL (> 32).

*Weights* (Part 1). On every job arrival the policy takes the ``percentile`` (``DEFAULT_PERCENTILE``, p90) of the
accumulated queue time (``now - submit_s``) of the pending jobs of each category. Category queue-time thresholds
grow with job size (``base_threshold_s`` times upper GPU bound). Epsilon-smoothed weights ensure all candidate
sizes are evaluated. A category triggers policy action when its percentile queue time exceeds its threshold, its
queue time share is at least ``DEFAULT_DOMINANT_SHARE`` (75%), and (under backfill) its overtaken count
meets ``DEFAULT_OVERTAKEN``.

*Fair-Share Admission Policy* (:class:`AdmissionPolicyFairShare`, ``fair-share``, alias ``job-resize``).
On every job arrival, while ``policy_action_enabled`` is on, candidate GPU counts are evaluated by balancing
per-job pending queue fairness (Jain's index computed over pending jobs) and normalized throughput gain.
Duration scales inversely with GPU count (or follows recommender throughput estimates).

*Hold Policy* (:class:`AdmissionPolicyHold`, ``hold``, alias ``job-halt``). While ``policy_action_enabled`` is on, newly
submitted jobs whose category is different from the dominant starved category are held back from
entering the queue until ``policy_action_enabled`` becomes false again.

*Mix Fair-Share Hold Policy* (:class:`AdmissionPolicyMixFairShareHold`, ``mix-fair-share-hold``). Fair-share, but a job
that fair-share would shrink is held back (like ``hold``, with its original size) until ``policy_action_enabled``
becomes false again instead of being resized down. Jobs fair-share grows or keeps enter the queue as in fair-share.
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
from kavier.sdk.cluster.core.admission.fair_share import (
    AdmissionPolicyFairShare,
    AdmissionPolicyJobResize,
    FairShareAdmission,
    JainFairnessAdmission,
    JobResizeAdmission,
)
from kavier.sdk.cluster.core.admission.hold import (
    AdmissionPolicyHalt,
    AdmissionPolicyHold,
    AdmissionPolicyJobHalt,
    HaltAdmission,
    HoldAdmission,
    JobHaltAdmission,
)
from kavier.sdk.cluster.core.admission.mix_fair_share_hold import (
    AdmissionPolicyMixFairShareHold,
    MixFairShareHoldAdmission,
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
    "AdmissionPolicyFairShare",
    "AdmissionPolicyHold",
    "AdmissionPolicyMixFairShareHold",
    # fair-share aliases
    "AdmissionPolicyJobResize",
    "FairShareAdmission",
    "JainFairnessAdmission",
    "JobResizeAdmission",
    # hold aliases
    "AdmissionPolicyHalt",
    "AdmissionPolicyJobHalt",
    "HaltAdmission",
    "HoldAdmission",
    "JobHaltAdmission",
    # mix-fair-share-hold alias
    "MixFairShareHoldAdmission",
]
