"""Data classes for the recommendation service API."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class RecommendationRequest:
    """A request to the recommendation service for the duration of a job the policy decided to resize."""

    job_id: str
    training: Mapping[str, Any]
    orig_gpus: int
    orig_nodes: int
    target_gpus: int  # the size the policy chose (by /policies/jain-fair): the service estimates the duration on it
    target_nodes: int
    train_runtime_s: float | None
    duration_s: float
    training_time_s: float | None = None  # metadata.training_time_seconds; None when the trace has no such column
    # throughput (samples/s) of target_gpus from /policies/jain-fair; None = not sent
    new_throughput: float | None = None
    orig_throughput: float | None = None  # throughput (samples/s) of the original resources; None = not sent


@dataclass(frozen=True)
class CandidatesRequest:
    """A request for the best size of a job among the candidates of the policy (``POST /policies/jain-fair``)."""

    job_id: str
    training: Mapping[str, Any]
    candidates: tuple[tuple[int, float], ...]  # (gpus, jain_index) of every size the policy weighs, distinct gpus
    max_nodes: int
    orig_gpus: int | None = None  # the job's original GPUs: the service drops the candidates with a worse Jain index than it
    selection_rule: str | None = None  # replaces the rule of the client for this request; None = the client's


@dataclass(frozen=True)
class MinGpusRequest:
    """A request for the fewest GPUs a job needs to avoid OOM (``POST /predictions/min-gpus``)."""

    job_id: str
    training: Mapping[str, Any]  # model_name, method, tokens_per_sample and batch_size


@dataclass(frozen=True)
class MinGpus:
    """The service's answer to a ``MinGpusRequest``."""

    gpus: int | None  # None when the min-GPU recommender has no answer for the job


@dataclass(frozen=True)
class AlphaSizeRequest:
    """A request for the prediction-aware α-fair size of a job (``POST /policies/alpha-fair``, see
    alpha-fair-thr-resize)."""

    job_id: str
    training: Mapping[str, Any]  # model_name, method, tokens_per_sample and batch_size
    orig_gpus: int
    # Sizes the job may get: powers of two up to the largest request of its VC, and its own size
    candidate_gpus: tuple[int, ...]
    max_nodes: int
    free_gpus: int  # GPUs not used by running jobs nor held for pending ones, within the job's VC quota
    bar: float | None  # largest gain of a queued job at its size (see AlphaSize.gain); None when none is known
    now_s: float
    trace_start_s: float
    recent_submits_s: tuple[float, ...]  # submit times of the latest arrivals before now_s
    mean_duration_s: float | None  # mean duration of the finished jobs (None: no job has finished)


@dataclass(frozen=True)
class AlphaSize:
    """The service's answer to an ``AlphaSizeRequest``."""

    gpus: int | None  # None when the service has no throughput for the job
    # (log T(next) - log T(gpus)) / (next - gpus), with next its next candidate: its gain while queued (None: unknown)
    gain: float | None
    throughput: float | None  # throughput of ``gpus``, sent to /predictions/duration (None: unknown)
    orig_throughput: float | None  # throughput of the original size, sent to /predictions/duration (None: unknown)
    answer: Mapping[str, Any]  # the whole answer, for the details output


@dataclass(frozen=True)
class SelectionStep:
    """The candidates left after one filter of the service's selection rule."""

    step: str  # e.g. "at_least_min_gpus", "at_least_as_fair_as_original", "efficient_enough", "picked"
    candidates: tuple[Mapping[str, Any], ...]  # as the service lists them: gpus, nodes, jain_index, throughput, ...

    @property
    def gpus(self) -> tuple[int, ...]:
        """The GPU counts of the candidates left."""
        return tuple(c["gpus"] for c in self.candidates)


@dataclass(frozen=True)
class BestCandidate:
    """The candidate size chosen by the recommendation service."""

    gpus: int
    nodes: int
    throughput: float | None
    jain_index: float
    throughput_gain: float
    selection_rule: str | None = None  # the service's rule; None when it did not say
    steps: tuple[SelectionStep, ...] = ()  # candidates left after each filter, in order; () when the service sent none
    orig_throughput: float | None = None  # throughput of the job's original size from the same query (None: unknown)


@dataclass(frozen=True)
class Recommendation:
    """A recommendation returned by the recommendation service (or loaded from file)."""

    gpus: int
    nodes: int | None = None
    duration_s: float | None = None
    est_duration_linear_s: float | None = None