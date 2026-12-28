"""Admission policies for cluster job scheduling.

Stdlib-only (the kernels in :mod:`kavier.sdk.cluster.core.engine` import it).

Layout:

- ``base.py``: :class:`BaseAdmission`, with the starvation trigger and the category weights, and the default settings.
- ``categories.py``: the job categories by GPU count.
- ``fairness.py``: percentiles and the Jain index of the pending queue.
- ``resize.py``: the candidate sizes, and the nodes and duration of a resized job.
- ``policies/``: the policies, in one folder per family (``jain_fair/`` and ``alpha_fair/``).
- ``policies/resizing.py``: :class:`ResizingPolicy`, the flow shared by all the policies that size jobs.
- ``recommender/``: the HTTP client of the recommendation service.

Imports go one way only: ``policies/`` import the other modules, and ``base.py`` imports the three after it.

Policies (details in each class):

- ``none`` (:class:`Observe`): changes nothing, only records the Jain index.
- ``jain-fair-thr-resize`` (:class:`JainFairThrResize`): resizes each new job for fairness and throughput.
- ``jain-fair-thr-resize-count-penalty`` (:class:`JainFairThrResizeCountPenalty`): the same, but categories with
  many pending jobs weigh less.
- ``jain-fair-thr-resize-count-penalty-square`` (:class:`JainFairThrResizeCountPenaltySquare`): the same with a
  stronger penalty.
- ``jain-fair-oom-resize`` (:class:`JainFairOomResize`): resizes to the fairest size that fits in memory. The service
  picks it with its ``fairest`` rule, which ignores the throughputs.
- ``jain-fair-oom-resize-count-penalty`` (:class:`JainFairOomResizeCountPenalty`): the same with the weights of
  jain-fair-thr-resize-count-penalty.
- ``alpha-fair-thr-resize`` (:class:`AlphaFairThrResize`): gives each new job the α-fair size of the service.
- ``jain-fair-hold`` (:class:`JainFairHold`, alias ``job-halt``): holds back the jobs jain-fair-thr-resize would resize.
"""

from kavier.sdk.cluster.core.admission.base import (
    DEFAULT_BASE_THRESHOLD_S,
    DEFAULT_DOMINANT_SHARE,
    DEFAULT_MAX_GROWTH_FACTOR,
    DEFAULT_MAX_SHRINK_FACTOR,
    DEFAULT_OVERTAKEN,
    BaseAdmission,
)
from kavier.sdk.cluster.core.admission.categories import DEFAULT_CATEGORIES, Categories
from kavier.sdk.cluster.core.admission.fairness import (
    DEFAULT_PERCENTILE,
    p90,
    percentile,
    weighted_jain,
    weighted_jain_per_job,
)
from kavier.sdk.cluster.core.admission.policies.alpha_fair.thr_resize import CEILING_SET_BY, AlphaFairThrResize
from kavier.sdk.cluster.core.admission.policies.jain_fair.hold import JainFairHold
from kavier.sdk.cluster.core.admission.policies.jain_fair.oom_resize import (
    JainFairOomResize,
    JainFairOomResizeCountPenalty,
)
from kavier.sdk.cluster.core.admission.policies.jain_fair.thr_resize import JainFairThrResize
from kavier.sdk.cluster.core.admission.policies.jain_fair.thr_resize_count_penalty import (
    JainFairThrResizeCountPenalty,
    JainFairThrResizeCountPenaltySquare,
)
from kavier.sdk.cluster.core.admission.policies.observe import Observe
from kavier.sdk.cluster.core.admission.policies.resizing import ResizingPolicy
from kavier.sdk.cluster.core.admission.resize import (
    FairestGpus,
    FairnessCandidates,
    Resize,
    _fits_evenly,
    compute_scaled_duration_s,
    resized_nodes,
)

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
    "Resize",
    # functions
    "compute_scaled_duration_s",
    "p90",
    "percentile",
    "resized_nodes",
    "weighted_jain",
    "weighted_jain_per_job",
    # policies
    "ResizingPolicy",
    "JainFairThrResize",
    "JainFairThrResizeCountPenalty",
    "JainFairThrResizeCountPenaltySquare",
    "JainFairOomResize",
    "JainFairOomResizeCountPenalty",
    "AlphaFairThrResize",
    "JainFairHold",
    "Observe",
]
