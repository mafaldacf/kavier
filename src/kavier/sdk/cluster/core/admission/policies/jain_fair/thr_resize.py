"""jain-fair-thr-resize admission policy, also the base of the other jain-fair policies."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

from kavier.sdk.cluster.core.admission.fairness import jain_with_candidate, queue_shares
from kavier.sdk.cluster.core.admission.policies.resizing import ResizingPolicy
from kavier.sdk.cluster.core.admission.recommender.training import TRAINING_FIELDS, training_meta
from kavier.sdk.cluster.core.admission.resize import FairestGpus, FairnessCandidates


class JainFairThrResize(ResizingPolicy):
    """jain-fair-thr-resize admission policy: re-sizes each new job for fairness and throughput.

    Each category is weighted by its share of the pending queue time, so the jobs that waited longest are favored.
    """

    # Selection rule sent to the service. None: the rule of the client (--admission-selection-rule).
    selection_rule: str | None = None

    def _pick_size(
        self, idx: int, gpus: int, pending: Sequence[Any], feasible: Callable[[int], bool] | None = None
    ) -> FairestGpus:
        """The GPU count the policy picks for job ``idx`` within its limits, with the options behind that choice.

        With ``feasible``, the sizes that can never start (see :meth:`admit`) are not weighed. The job's own size is
        always kept: the engine already made it fit.
        """
        if self.cluster_capacity_gpus is None:
            raise ValueError("cluster_capacity_gpus must be set")
        if gpus > self.cluster_capacity_gpus:
            raise ValueError(f"job GPUs ({gpus}) exceed cluster capacity ({self.cluster_capacity_gpus})")
        self._no_size_reason.pop(idx, None)  # set again below if the service gives no size this time

        candidates = self._candidate_gpus(idx, gpus)
        if feasible is not None:
            candidates = [g for g in candidates if g == gpus or feasible(g)]
        floor, ceiling = self._floor(idx, gpus), self._ceiling(gpus)
        # The job's limits (shrink and growth caps). Its own size is always within them.
        allowed = [g for g in candidates if floor <= g <= ceiling]
        if self.max_growth_factor == -1 and self.max_shrink_factor == -1:
            target, targets = self.argmax_fairness_and_throughput(idx, gpus, allowed, pending, use_service=True)
        else:
            # `target` is the size fairness alone would give without the job's limits. It is only used to record
            # what capped the job (`_capped_reason`).
            target, _ = self.argmax_fairness_and_throughput(idx, gpus, candidates, pending)
            _, targets = self.argmax_fairness_and_throughput(idx, gpus, allowed, pending, use_service=True)
        best = targets[0]
        return FairestGpus(best.gpus, best.jain_index, best.nodes, target, targets)

    def argmax_fairness_and_throughput(
        self,
        idx: int,
        orig_gpus: int,
        candidates: Sequence[int],
        pending: Sequence[Any],
        use_service: bool = False,
    ) -> tuple[int, list[FairnessCandidates]]:
        """The GPU size the policy picks among ``candidates``, and every candidate (the pick first).

        With ``use_service`` the recommendation service picks it (``POST /policies/jain-fair``: it knows the throughputs
        and applies its own tolerance). Without the service (or when it has no answer) the fairest size wins.
        """
        spec_nodes = int(self.job_specs.get(idx, {}).get("nodes", 1))
        capacities = self.node_capacities or ([self.cluster_capacity_gpus] if self.cluster_capacity_gpus else [orig_gpus])

        queue = queue_shares(pending, self.weights, self.categories)  # the same for every size: computed once
        weight_gpus = self._weight_gpus(orig_gpus)
        jain_scores = {g: jain_with_candidate(queue, g, self.weights, self.categories, weight_gpus) for g in candidates}
        scored = [(g, jain_scores[g]) for g in candidates]
        scored.sort(key=lambda s: (-round(s[1], 12), abs(s[0] - orig_gpus), s[0]))

        ask_service = use_service and not self._skips_service(idx, orig_gpus)
        chosen = self._service_best_candidate(idx, jain_scores, len(capacities), orig_gpus) if ask_service else None
        if chosen is not None and chosen in jain_scores:
            scored.sort(key=lambda s: s[0] != chosen)  # stable: the service's pick first
        target = scored[0][0]
        targets = [
            FairnessCandidates(option, self.nodes_after_admit(idx, spec_nodes, option, capacities), jain_scores[option])
            for option, _ in scored
        ]
        return target, targets

    def _service_client(self) -> Any | None:
        """The recommendation client, when the service can choose among candidates."""
        client = self._client
        return client if hasattr(client, "recommend_jain_fair") else None

    def _service_best_candidate(
        self, idx: int, jain_scores: Mapping[int, float], max_nodes: int, orig_gpus: int | None = None
    ) -> int | None:
        """GPU count the service picks among ``jain_scores`` (``POST /policies/jain-fair``); None when it is not asked.

        ``orig_gpus`` is the job's requested size: the service drops the candidates with a worse Jain index than it.
        When the service is asked but gives no size (no valid one, or no answer), the job keeps ``orig_gpus``, never a
        size the service did not check (e.g. one below the job's minimum GPUs). The reason goes to ``_no_size_reason``.
        """
        from kavier.sdk.cluster.core.admission.recommender import CandidatesRequest

        client = self._service_client()
        spec = self.job_specs.get(idx, {})
        training = training_meta(spec.get("metadata", {}))
        if client is None or not jain_scores or not set(TRAINING_FIELDS) <= training.keys():
            return None
        best = client.recommend_jain_fair(
            CandidatesRequest(
                job_id=str(spec.get("job_id", idx)),
                training=training,
                candidates=tuple(jain_scores.items()),
                max_nodes=max_nodes,
                orig_gpus=orig_gpus,
                selection_rule=self.selection_rule,
            )
        )
        if best is None:
            if orig_gpus is None:
                return None
            self._no_size_reason[idx] = getattr(client, "last_fallback_reason", None) or "no-valid-size"
            return orig_gpus
        self.candidate_throughput[idx] = (best.gpus, best.throughput)
        self.candidate_orig_throughput[idx] = best.orig_throughput
        return best.gpus

    def _ceiling(self, gpus: int) -> int:
        """Most GPUs a ``gpus``-GPU job may grow to: ``max_growth_factor`` times, within the cluster capacity.

        With ``max_growth_factor == -1`` there is no growth limit and only the cluster capacity bounds it.
        """
        if self.max_growth_factor == -1:
            if self.cluster_capacity_gpus is None:
                raise ValueError("max_growth_factor = -1 (no growth limit) needs cluster_capacity_gpus")
            return max(gpus, self.cluster_capacity_gpus)
        ceiling = self.max_growth_factor * gpus
        if self.cluster_capacity_gpus is None:
            return ceiling
        return max(gpus, min(ceiling, self.cluster_capacity_gpus))
