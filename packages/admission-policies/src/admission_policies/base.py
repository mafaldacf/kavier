"""Base class of the admission policies, and the defaults of their arguments."""

from __future__ import annotations

import copy
from collections.abc import Sequence
from typing import Any

from admission_policies.categories import DEFAULT_CATEGORIES, Categories
from admission_policies.fairness import DEFAULT_PERCENTILE, JainSum, percentile, weighted_jain_per_job
from admission_policies.resize import resized_nodes

DEFAULT_MAX_GROWTH_FACTOR = -1  # max growth factor (-1 = only cluster capacity)
DEFAULT_MAX_SHRINK_FACTOR = -1  # max shrink factor (-1 = down to 1 GPU)
DEFAULT_BASE_THRESHOLD_S = 10.0  # starvation threshold per GPU of the category's upper bound (s)
DEFAULT_DOMINANT_SHARE = 0.75  # dominant share of total queue time (at least 75%)
DEFAULT_OVERTAKEN = 0  # starvation threshold for number of newer jobs started ahead (backfill only)


class BaseAdmission:
    """Base class for stateful admission policies."""

    # Attribute names :meth:`for_queue` shares between the per-VC copies (and the parent) instead of copying, such as
    # clients and run totals. A subclass lists its own; :meth:`for_queue` joins those of all base classes.
    shared_across_queues: tuple[str, ...] = ("jain_trace", "jain_sum", "queue_snapshots")
    # Attribute names of the records of each job: dicts and sets keyed by job idx. They are shared like the ones above,
    # and :meth:`forget_job` clears them. A subclass lists its own here too.
    per_job_records: tuple[str, ...] = ()

    def nodes_after_admit(self, idx: int, nodes: int, gpus: int, node_capacities: Sequence[int]) -> int:
        """Node count of job ``idx`` that asked for ``nodes`` and now runs with ``gpus`` GPUs."""
        return resized_nodes(nodes, gpus, node_capacities)

    def __init__(
        self,
        base_threshold_s: float = DEFAULT_BASE_THRESHOLD_S,
        categories: Categories | None = None,
        dominant_share: float | None = None,
        percentile: float | None = None,
        trigger_overtaken: int | None = None,
        trigger_hol_blocked_jobs: int | None = None,
        continuous: bool = False,
    ) -> None:
        if base_threshold_s <= 0:
            raise ValueError(f"base_threshold_s must be > 0, got {base_threshold_s}")
        if dominant_share is None:
            dominant_share = DEFAULT_DOMINANT_SHARE
        if not 0 < dominant_share <= 1:
            raise ValueError(f"dominant_share must be in (0, 1], got {dominant_share}")
        if percentile is None:
            percentile = DEFAULT_PERCENTILE
        if not 0 < percentile <= 100:
            raise ValueError(f"percentile must be in (0, 100], got {percentile}")
        self.percentile = percentile
        self.base_threshold_s = base_threshold_s
        self.dominant_share = dominant_share
        self.trigger_overtaken = DEFAULT_OVERTAKEN if trigger_overtaken is None else trigger_overtaken
        self.trigger_hol_blocked_jobs = trigger_hol_blocked_jobs
        self.categories = categories or Categories.from_mapping(DEFAULT_CATEGORIES)
        # True: the policy acts on every arriving job, whether or not a category is starved. The weights and the
        # dominant category are still refreshed at every arrival.
        self.continuous = continuous
        self.policy_action_enabled = continuous
        self.dominant_category: str | None = None
        self.dominant_category_idx: int | None = None
        self.weights: list[float] = [1.0 / len(self.categories)] * len(self.categories)
        # One independent policy per queue (VC) when the kernel runs one queue per VC (``vc_queues``);
        # filled by the kernel through :meth:`for_queue`, keyed by VC label. Empty for single-queue runs.
        self.queue_policies: dict[str, BaseAdmission] = {}
        # One point per job that entered the queue: (time_s, job idx, queue length incl. the job, Jain index).
        # None: the points are not kept (it grows with the jobs), only ``jain_sum`` for the average.
        self.jain_trace: list[tuple[float, int, int, float]] | None = []
        self.jain_sum = JainSum()
        # False: skip the per-job records read only by the details JSON (e.g. the fair-gpu Jain indexes and weights)
        self.record_details = True
        # Queue state at each submission, filled only when set to a list (``enable_queue_snapshots``): dicts with
        # time_s, job_idx, queue (queued jobs' (category, gpus), newest first) and the job's before/after values
        self.queue_snapshots: list[dict[str, Any]] | None = None

    @property
    def queue_snapshots_enabled(self) -> bool:
        """True when the run records queue snapshots (``enable_queue_snapshots``), which can be large."""
        return self.queue_snapshots is not None

    def record_fairness(
        self, now: float, idx: int, gpus: int, queued_gpus: Sequence[int], orig_gpus: int | None = None
    ) -> None:
        """Record the per-job weighted Jain index of the queue ``queued_gpus`` plus job ``idx`` (``gpus`` GPUs) entering it at ``now``.

        ``orig_gpus`` is the job's size before the admission policy (default: ``gpus``); with queue snapshots enabled
        it is recorded together with the queue (``queued_gpus`` is oldest first) and the before/after values.
        """
        jain = weighted_jain_per_job(queued_gpus, gpus, self.weights, self.categories)
        self.jain_sum.add(jain)
        if self.jain_trace is not None:
            self.jain_trace.append((now, idx, len(queued_gpus) + 1, jain))
        if self.queue_snapshots is not None:
            orig = gpus if orig_gpus is None else orig_gpus
            jain_before = jain if orig == gpus else weighted_jain_per_job(queued_gpus, orig, self.weights, self.categories)
            self.queue_snapshots.append({
                "time_s": now,
                "job_idx": idx,
                "queue": [(self.categories.name(g), g) for g in reversed(list(queued_gpus))],
                "orig_category": self.categories.name(orig),
                "orig_gpus": orig,
                "orig_jain": jain_before,
                "new_category": self.categories.name(gpus),
                "new_gpus": gpus,
                "new_jain": jain,
            })

    def job_finished(self, duration_s: float) -> None:
        """Tell the policy that a job ended after running for ``duration_s``. Only the alpha-fair policies use it."""

    def forget_job(self, idx: int) -> None:
        """Drop the records of job ``idx``. A scheduler that runs for long calls it for each job that ended."""
        for name in self._names_in_all_classes("per_job_records"):
            records = getattr(self, name)
            if isinstance(records, set):
                records.discard(idx)
            else:
                records.pop(idx, None)

    @classmethod
    def _names_in_all_classes(cls, attribute: str) -> set[str]:
        """The names ``attribute`` lists in this class and in all its base classes."""
        return {name for base in cls.__mro__ for name in vars(base).get(attribute, ())}

    def for_queue(self, key: str) -> BaseAdmission:
        """A fresh policy for one queue (VC) of a multi-queue run: a deep copy with its own state.

        The copy has its own starvation switch, weights, dominant category and (for halt policies) halted
        queue, so one VC's starvation never halts or re-sizes another VC's jobs. ``queue_policies`` is not
        copied (the copy starts with none). Attributes that cannot be deep-copied (e.g. an HTTP client
        holding an ``SSLContext``) and those named in ``shared_across_queues`` are shared with this policy,
        not copied, so they must not hold per-queue state. So are the ``per_job_records`` (e.g. ``resizes``):
        every job belongs to exactly one queue, so all copies write into the one object the parent exposes.
        """
        memo: dict[int, Any] = {id(self.queue_policies): {}}
        shared_names = self._names_in_all_classes("shared_across_queues")
        shared_names |= self._names_in_all_classes("per_job_records")
        for name, value in vars(self).items():
            if name == "queue_policies":
                continue
            if name not in shared_names:
                try:
                    copy.deepcopy(value)
                    continue
                except Exception:  # not copyable (SSLContext, lock, socket, ...): share it
                    pass
            memo[id(value)] = value  # deepcopy returns the memoised object itself: shared, not copied
        return copy.deepcopy(self, memo)

    def check_starvation(self, now: float, pending: Sequence[Any]) -> None:
        """Backfill starvation check: update the switch and weights from the pending queue (called at every admit).

        A category is starved when its wait exceeds its threshold, it holds ``dominant_share`` of the waiting
        and its overtaken percentile reaches ``trigger_overtaken``; the dominant category is the first such one.
        ``pending`` is a sequence of ``(gpus, submit_s, overtaken)``.
        """
        self._check_dominant_category(now, pending, self._overtaken_by_per_category(pending), self.trigger_overtaken)

    def check_hol_blocking(self, now: float, pending: Sequence[Any]) -> None:
        """FCFS head-of-line blocking check: update the switch and weights from the pending queue (called at every admit).

        Same rule as :meth:`check_starvation`, with the head-of-line blocked jobs percentile (jobs queued behind
        each pending job) in place of the overtaken percentile, and ``trigger_hol_blocked_jobs`` (optional) as its
        trigger. ``pending`` is a sequence of ``(gpus, submit_s)``, in queue order.
        """
        self._check_dominant_category(now, pending, self._hol_blocked_per_category(pending), self.trigger_hol_blocked_jobs)

    def _check_dominant_category(
        self, now: float, pending: Sequence[Any], trigger_metric: Sequence[float], trigger: float | None
    ) -> None:
        """Shared starvation rule: update the switch and weights, then pick the dominant category.

        A category is starved when its percentile wait exceeds its threshold, it holds ``dominant_share`` of the
        waiting and, if ``trigger`` is defined, its ``trigger_metric`` (percentile per category) reaches it. The
        dominant category is the first such one.
        """
        p90_waits = self._update_weights(now, pending)
        total_wait = sum(p90_waits)
        starved_indices = [
            idx
            for idx in range(len(self.categories))
            if p90_waits[idx] > self.threshold_s(idx)
            and (trigger is None or trigger_metric[idx] >= trigger)
            and (p90_waits[idx] / total_wait if total_wait > 0 else 0.0) >= self.dominant_share
        ]
        self._set_dominant_category(starved_indices[0] if starved_indices else None)

    def _update_weights(self, now: float, pending: Sequence[Any]) -> list[float]:
        """Refresh the epsilon-smoothed weights from the pending queue; returns the percentile wait per category."""
        p90_waits = self._p90_waits_per_category(now, pending)
        # weight_c = (queue_time_c + epsilon) / sum(queue_time_k + epsilon), with the same epsilon
        # (base_threshold_s) for every category
        smoothed = [w + self.base_threshold_s for w in p90_waits]
        sum_smoothed = sum(smoothed)
        self.weights = [s / sum_smoothed if sum_smoothed > 0 else 1.0 / len(self.categories) for s in smoothed]
        return p90_waits

    def _set_dominant_category(self, idx: int | None) -> None:
        """Switch the policy action on for the dominant category ``idx``, or off when ``idx`` is None.

        With ``continuous`` the action stays on, and ``idx`` only records the dominant category.
        """
        self.policy_action_enabled = self.continuous or idx is not None
        self.dominant_category_idx = idx
        self.dominant_category = None if idx is None else self.categories.names[idx]

    def _p90_waits_per_category(self, now: float, pending: Sequence[Any]) -> list[float]:
        """``percentile`` of the queue time (``now - submit_s``) of the pending jobs of each category (0 if none wait)."""
        waits: list[list[float]] = [[] for _ in self.categories.names]
        index = self.categories.index
        for item in pending:
            waits[index(item[0])].append(now - item[1])
        return [percentile(category_waits, self.percentile) for category_waits in waits]

    def _overtaken_by_per_category(self, pending: Sequence[Any]) -> list[float]:
        """``percentile`` of overtaken count of the pending jobs of each category (0 if none wait or not tracked)."""
        skipped: list[list[float]] = [[] for _ in self.categories.names]
        index = self.categories.index
        for item in pending:
            if len(item) > 2:
                skipped[index(item[0])].append(float(item[2]))
        return [percentile(cat_skipped, self.percentile) if cat_skipped else 0.0 for cat_skipped in skipped]

    def _hol_blocked_per_category(self, pending: Sequence[Any]) -> list[float]:
        """``percentile`` of jobs queued behind each pending job of each category (0 if none wait)."""
        blocked: list[list[float]] = [[] for _ in self.categories.names]
        n_pending = len(pending)
        index = self.categories.index
        for i, item in enumerate(pending):
            blocked[index(item[0])].append(float(n_pending - 1 - i))
        return [percentile(cat_blocked, self.percentile) if cat_blocked else 0.0 for cat_blocked in blocked]

    def threshold_s(self, category_idx: int) -> float:
        """Queue time a category's percentile wait must exceed to count as starved.

        Grows with the job size: ``base_threshold_s`` times the category's upper GPU bound (twice the previous bound
        for the unbounded last category), so bigger jobs are allowed to wait proportionally longer.
        """
        return self.base_threshold_s * self.categories.upper_bound(category_idx)
