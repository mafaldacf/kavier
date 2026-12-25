"""Training fields of a recommendation request, and the ``/predictions/duration`` request built from them."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from kavier.sdk.cluster.core.admission.recommender.types import RecommendationRequest

# The service needs all of them to estimate the throughput or the minimum GPUs of a job.
# The trace has one ``metadata.<field>`` column for each.
TRAINING_FIELDS = ("model_name", "method", "tokens_per_sample", "batch_size")


def training_meta(meta: Mapping[str, Any]) -> dict[str, Any]:
    """The ``training`` section of a recommendation request, from the job's ``metadata.*`` columns."""
    training: dict[str, Any] = {}
    for key in ("model_name", "method"):
        if meta.get(f"metadata.{key}") not in (None, ""):
            training[key] = meta[f"metadata.{key}"]
    for key in ("tokens_per_sample", "batch_size", "per_device_batch_size"):
        if meta.get(f"metadata.{key}") not in (None, ""):
            training[key] = int(float(meta[f"metadata.{key}"]))
    return training


def duration_request(
    job_id: str,
    meta: Mapping[str, Any],
    orig_gpus: int,
    orig_nodes: int,
    target_gpus: int,
    target_nodes: int,
    duration_s: float,
    new_throughput: float | None,
    orig_throughput: float | None,
) -> RecommendationRequest:
    """The ``POST /predictions/duration`` request of a job, with the run times from its ``metadata.*`` columns."""
    # Imported here so runs without a service do not load the HTTP client
    from kavier.sdk.cluster.core.admission.recommender import RecommendationRequest

    train_runtime_raw = meta.get("metadata.train_runtime")
    train_runtime_s: float | None = None
    if train_runtime_raw not in (None, ""):
        val = float(train_runtime_raw)
        if not math.isnan(val):
            train_runtime_s = val

    training_time_raw = meta.get("metadata.training_time_seconds")  # absent in Philly/Acme/old traces
    training_time_s: float | None = None
    if training_time_raw not in (None, ""):
        val = float(training_time_raw)
        if math.isfinite(val):
            training_time_s = val

    return RecommendationRequest(
        job_id=job_id,
        training=training_meta(meta),
        orig_gpus=orig_gpus,
        orig_nodes=orig_nodes,
        target_gpus=target_gpus,
        target_nodes=target_nodes,
        train_runtime_s=train_runtime_s,
        duration_s=duration_s,
        training_time_s=training_time_s,
        new_throughput=new_throughput,
        orig_throughput=orig_throughput,
    )
