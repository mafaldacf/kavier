"""alpha-fair-thr-resize admission policy: the prediction-aware α-fair size of each new job.

The rule runs in the recommendation service (``POST /alpha-size``). This policy only sends what the service cannot
know, and applies the answer through the jain-fair-thr-resize flow (``/duration`` and the resize records).
"""

from __future__ import annotations

import bisect
from collections.abc import Callable, Sequence
from typing import Any

from kavier.sdk.cluster.core.admission.base import FairestGpus
from kavier.sdk.cluster.core.admission.fair_gpu import AdmissionPolicyFairGPU

# Submit times sent with each request, for the arrival rate. When all of them fall in the service's window, another
# arrival is already near certain, so sending more would not change the size.
RECENT_SUBMITS = 256
# Which jobs can set the ceiling (the bar): the largest gain, which each growth step of a new job must reach
CEILING_PENDING_RESIZED = "pending_jobs_resized_only"
CEILING_PENDING = "pending_jobs"
CEILING_PENDING_AND_RUNNING_RESIZED = "pending_and_running_jobs_resized_only"
CEILING_SET_BY = (CEILING_PENDING_RESIZED, CEILING_PENDING, CEILING_PENDING_AND_RUNNING_RESIZED)
TRAINING_FIELDS = ("model_name", "method", "tokens_per_sample", "batch_size")


class AdmissionPolicyAlphaFair(AdmissionPolicyFairGPU):
    """alpha-fair-thr-resize: sizes every new job with the service's α-fair rule (α = 1).

    The job grows from its minimum GPUs, one candidate size at a time (powers of two up to the largest request of its
    VC, and its own request), while the step gains at least as much log throughput per GPU as the largest gain of a
    queued job. If another arrival is likely within the mean job duration (Poisson arrivals), it keeps that size. If
    not, it takes the largest candidate within the free GPUs, up to the service's growth limit. See
    ``recommender/alpha_fair.py`` in the experiments repository.

    Like jain-fair-thr-resize, it sizes the arriving jobs only while the queue contention trigger is on, or every
    arriving job with ``continuous``. The request asks for no size limit. A job keeps its size when it has no
    training fields or there is no service. It also keeps it, recorded as skipped, when the request fails or the
    service has no throughput for it.

    ``ceiling_set_by`` picks the jobs that set the bar. A job counts as resized when this policy sized it, even if it
    kept its requested GPUs.

    - ``pending_jobs`` (default): every queued job with a known gain.
    - ``pending_jobs_resized_only``: the queued jobs this policy sized.
    - ``pending_and_running_jobs_resized_only``: the queued and running jobs this policy sized.
    """

    wants_running_idx = True  # the engine passes ``running_idx``: the VC quota needs to know which jobs run
    # Added to the parents'
    shared_across_queues = ("gains", "unsized_gains", "alpha_details", "_durations", "_submits")

    def __init__(self, *args: Any, ceiling_set_by: str = CEILING_PENDING, **kwargs: Any) -> None:
        if ceiling_set_by not in CEILING_SET_BY:
            raise ValueError(f"ceiling_set_by must be one of {CEILING_SET_BY}, got {ceiling_set_by!r}")
        super().__init__(*args, **kwargs)
        self.ceiling_set_by = ceiling_set_by
        self.gains: dict[int, float] = {}  # job idx -> log T(n+1) - log T(n) at the size it got (sized jobs)
        # (job idx, gpus) -> gain of a queued job this policy did not size, None when unknown (pending_jobs)
        self.unsized_gains: dict[tuple[int, int], float | None] = {}
        self.alpha_details: dict[int, dict[str, Any]] = {}  # job idx -> the service's answer (sized jobs)
        self._durations = [0.0, 0.0]  # sum and count of the admitted durations, for the mean
        self._submits = sorted(float(s["submit_s"]) for s in self.job_specs.values() if s.get("submit_s") is not None)
        self._quotas: dict[Any, int] = {}  # VC -> largest feasible size
        self._now, self._duration_s = 0.0, 0.0
        self._running: Sequence[int] = ()
        self._running_idx: Sequence[int] = ()
        self._answer: Any | None = None  # the latest answer, until admit knows the size the job got

    def admit(
        self,
        now: float,
        idx: int,
        gpus: int,
        duration_s: float,
        pending: Sequence[tuple[Any, ...]],
        running: Sequence[int],
        feasible: Callable[[int], bool],
        is_backfill: bool = False,
        running_idx: Sequence[int] = (),
    ) -> tuple[int, float]:
        """jain-fair-thr-resize's admit, with the state ``_fairest_gpus_within_limits`` needs kept aside."""
        self._now, self._duration_s, self._running, self._running_idx = now, duration_s, running, running_idx
        self._answer = None
        new_gpus, new_duration_s = super().admit(now, idx, gpus, duration_s, pending, running, feasible, is_backfill)
        answer = self._answer
        if answer is not None and answer.gpus == new_gpus and answer.gain is not None:
            self.gains[idx] = answer.gain  # kept only for the size the job really got
        if new_duration_s > 0:  # a job that takes no time (e.g. failed at start) would shorten the horizon
            self._durations[0] += new_duration_s
            self._durations[1] += 1
        return new_gpus, new_duration_s

    def _service_client(self) -> Any | None:
        return None  # the service never chooses among candidates (no /recommend)

    def _fairest_gpus_within_limits(
        self, idx: int, gpus: int, pending: Sequence[Any], feasible: Callable[[int], bool] | None = None
    ) -> FairestGpus:
        """The size ``POST /alpha-size`` gives job ``idx``, or its own ``gpus`` when it cannot be asked."""
        self._no_size_reason.pop(idx, None)  # set again below if the service gives no size this time
        client: Any = getattr(self.service_recommend_fn, "__self__", self.service_recommend_fn)
        training = self._training(idx)
        if not hasattr(client, "alpha_size") or training is None:
            return self._keep_requested_size(idx, gpus, pending)
        free = self._free_gpus(idx, pending, feasible)
        # Queued jobs wait for the same GPUs as this job, so they set the bar. Running jobs only do when asked for.
        # Asked before this job's own request, which then sets the client's fallback reason.
        gains = [self._pending_gain(client, p[3], int(p[0])) for p in pending if len(p) > 3]
        if self.ceiling_set_by == CEILING_PENDING_AND_RUNNING_RESIZED:
            gains += [self.gains.get(i) for i in self._running_idx]
        known = [gain for gain in gains if gain is not None]
        # As jain-fair-thr-resize, without the sizes that can never start
        candidates = [g for g in self._candidate_gpus(idx, gpus) if g == gpus or feasible is None or feasible(g)]
        bar = max(known) if known else None
        answer = client.alpha_size(self._request(idx, training, gpus, candidates, free, bar))
        if answer is None or answer.gpus is None:
            self._no_size_reason[idx] = getattr(client, "last_fallback_reason", None) or "no-valid-size"
            return self._keep_requested_size(idx, gpus, pending)
        self._answer = answer
        self.alpha_details[idx] = dict(answer.answer)
        # /duration then scales the duration with the same throughputs the size was chosen with
        self.candidate_throughput[idx] = (answer.gpus, answer.throughput)
        self.candidate_orig_throughput[idx] = answer.orig_throughput
        return self._keep_requested_size(idx, answer.gpus, pending)  # a pick of exactly that size

    def _training(self, idx: int) -> dict[str, Any] | None:
        """The training fields of job ``idx`` the service needs, or None when one is missing."""
        training = self._training_meta(self.job_specs.get(idx, {}).get("metadata", {}))
        if not set(TRAINING_FIELDS) <= training.keys():
            return None
        return {field: training[field] for field in TRAINING_FIELDS}

    def _request(
        self, idx: int, training: dict[str, Any], gpus: int, candidates: Sequence[int], free: int, bar: float | None
    ) -> Any:
        """The ``POST /alpha-size`` request of job ``idx`` with ``gpus`` GPUs, at the time of the current arrival."""
        from kavier.sdk.cluster.core.recommender import AlphaSizeRequest

        end = bisect.bisect_left(self._submits, self._now)  # only the jobs submitted before now
        mean_s = self._durations[0] / self._durations[1] if self._durations[1] else self._duration_s
        return AlphaSizeRequest(
            job_id=str(self.job_specs.get(idx, {}).get("job_id", idx)),
            training=training,
            orig_gpus=gpus,
            candidate_gpus=tuple(candidates),
            max_nodes=len(self.node_capacities) or 1,
            free_gpus=free,
            bar=bar,
            now_s=self._now,
            trace_start_s=self._submits[0] if self._submits else 0.0,
            recent_submits_s=tuple(self._submits[max(0, end - RECENT_SUBMITS) : end]),
            mean_duration_s=mean_s,
        )

    def _pending_gain(self, client: Any, idx: int, gpus: int) -> float | None:
        """The gain of queued job ``idx`` at its ``gpus``, None when unknown.

        The jobs this policy sized have one. With ``pending_jobs``, the service is asked once for each other
        job. With no free GPUs, it answers the job's own size (at least its minimum) and the gain there.
        """
        if idx in self.gains:
            return self.gains[idx]
        if self.ceiling_set_by != CEILING_PENDING:
            return None
        if (idx, gpus) not in self.unsized_gains:
            training = self._training(idx)
            request = self._request(idx, training, gpus, self._candidate_gpus(idx, gpus), 0, None) if training else None
            answer = client.alpha_size(request) if request is not None and gpus > 0 else None
            # Another size means the job's own one is below its minimum, where its throughput is unknown
            known = answer is not None and answer.gpus == gpus
            self.unsized_gains[(idx, gpus)] = answer.gain if known else None
        return self.unsized_gains[(idx, gpus)]

    def _free_gpus(self, idx: int, pending: Sequence[Any], feasible: Callable[[int], bool] | None) -> int:
        """GPUs neither used by a running job nor held for a pending one. With a VC quota, also within the quota left
        to the job's VC. The quota is the largest size ``feasible`` accepts."""
        capacity = self.cluster_capacity_gpus or sum(self.node_capacities)
        free = capacity - sum(self._running) - sum(int(p[0]) for p in pending)
        vc = self._vc(idx)
        if vc not in self._quotas:
            size = capacity
            while size > 0 and feasible is not None and not feasible(size):
                size -= 1
            self._quotas[vc] = size
        if self._quotas[vc] < capacity:
            used = sum(n for i, n in zip(self._running_idx, self._running) if self._vc(i) == vc)
            used += sum(int(p[0]) for p in pending if len(p) > 3 and self._vc(p[3]) == vc)
            free = min(free, self._quotas[vc] - used)
        return max(0, free)

    def _vc(self, idx: int) -> Any:
        return self.job_specs.get(idx, {}).get("vc")
