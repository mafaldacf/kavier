"""jain-fair-oom-resize admission policies: jain-fair-thr-resize (or jain-fair-thr-resize-count-penalty) with a service
rule that ignores the throughputs."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from kavier.sdk.cluster.core.admission.policies.jain_fair.thr_resize import JainFairThrResize
from kavier.sdk.cluster.core.admission.policies.jain_fair.thr_resize_count_penalty import JainFairThrResizeCountPenalty
from kavier.sdk.cluster.core.admission.resize import Resize


class JainFairOomResize(JainFairThrResize):
    """jain-fair-oom-resize: resizes to the fairest size that fits in memory.

    Same candidate sizes and requests as jain-fair-thr-resize, but always with the service's ``fairest`` rule. The
    service drops the sizes below the fewest GPUs the job needs to avoid OOM, the job's own size included, and picks the
    fairest one left. The rule uses no throughput, so ``POST /predictions/duration`` looks up both sizes itself.

    The job keeps its size, recorded as skipped, when no size is left (``no-valid-size``) or a request fails. Without a
    service or all the training fields, the fairest size wins with no minimum, as in jain-fair-thr-resize.
    """

    shared_across_queues = ("min_gpus",)  # added to the parents' (see ``BaseAdmission.for_queue``)
    selection_rule = "fairest"

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.min_gpus: dict[int, int | None] = {}  # job idx -> fewest GPUs to avoid OOM (None: unknown), sized jobs

    def _service_best_candidate(
        self, idx: int, jain_scores: Mapping[int, float], max_nodes: int, orig_gpus: int | None = None
    ) -> int | None:
        """jain-fair-thr-resize's request, also keeping the minimum GPUs of the answer for the records."""
        chosen = super()._service_best_candidate(idx, jain_scores, max_nodes, orig_gpus)
        # None: the service was not asked, so the client still has the minimum of an earlier job
        self.min_gpus[idx] = None if chosen is None else getattr(self._service_client(), "last_min_gpus", None)
        return chosen

    def _capped_reason(self, idx: int, gpus: int, target: int) -> str:
        """``below_min_gpus`` when the fairest size would run out of memory, else jain-fair-thr-resize's reason."""
        minimum = self.min_gpus.get(idx)
        if minimum is not None and target < minimum:
            return "below_min_gpus"
        return super()._capped_reason(idx, gpus, target)

    def _record_resize(self, idx: int, resize: Resize, *args: Any, **kwargs: Any) -> None:
        """jain-fair-thr-resize's record, with the limit that kept the job from its fairest size.

        The size is always the fairest one allowed, so ``recommended`` would say nothing.
        """
        super()._record_resize(idx, resize, *args, **kwargs)
        self.capped_reasons[idx] = self._capped_reason(idx, resize.orig_gpus, self.target_gpus[idx])


class JainFairOomResizeCountPenalty(JainFairThrResizeCountPenalty, JainFairOomResize):
    """jain-fair-oom-resize-count-penalty.

    jain-fair-oom-resize with the category weights of jain-fair-thr-resize-count-penalty (queue time share divided
    by the share of pending jobs). The weights come from ``JainFairThrResizeCountPenalty`` and the rule from
    ``JainFairOomResize``.
    """
