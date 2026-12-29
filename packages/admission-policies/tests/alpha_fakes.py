"""Fake recommendation client and jobs, shared by the alpha-fair tests here and by Kavier's simulator tests."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from admission_policies import AlphaFairThrResize
from admission_policies.recommender import AlphaSize, AlphaSizeRequest, Recommendation

METADATA = {
    "metadata.model_name": "granite-3.1-8b-instruct",
    "metadata.method": "full",
    "metadata.tokens_per_sample": "20000",
    "metadata.batch_size": "8",
}


class _AlphaClient:
    """A recommendation client without HTTP.

    /policies/alpha-fair gives ``size(request)`` GPUs (None: no throughput for the job), with gain ``gpus / 10``. It
    fails when ``fails`` is set. /predictions/duration answers ``300 / gpus`` seconds, so the test tells it apart from a
    linear rescale.
    """

    def __init__(self, size: Callable[[AlphaSizeRequest], int | None], fails: bool = False) -> None:
        self.size, self.fails = size, fails
        self.requests: list[AlphaSizeRequest] = []
        self.duration_requests: list[Any] = []
        self.last_fallback_reason: str | None = None

    def recommend_alpha_fair(self, request: AlphaSizeRequest) -> AlphaSize | None:
        self.requests.append(request)
        if self.fails:  # what the client does after an error with on_error="fallback"
            self.last_fallback_reason = "unavailable"
            return None
        gpus = self.size(request)
        if gpus is None:
            return AlphaSize(None, None, None, None, {"recommended": False})
        return AlphaSize(gpus, gpus / 10, 5.0 * gpus, 20.0, {"gpus": gpus, "reason": "more-expected"})

    def recommend_jain_fair(self, request: object) -> None:
        raise AssertionError("alpha-fair-thr-resize must never call /policies/jain-fair")

    def predict_duration(self, request: Any) -> Recommendation:
        self.duration_requests.append(request)
        return Recommendation(gpus=request.target_gpus, nodes=1, duration_s=300.0 / request.target_gpus)


def _spec(submit_s: float, vc: str = "", metadata: dict[str, str] | None = None) -> dict[str, Any]:
    return {
        "job_id": f"j{submit_s:g}",
        "submit_s": submit_s,
        "gpus": 4,
        "nodes": 1,
        "duration_s": 100.0,
        "vc": vc,
        "metadata": dict(METADATA if metadata is None else metadata),
    }


def _policy(
    client: _AlphaClient | None,
    specs: dict[int, dict[str, Any]] | None = None,
    continuous: bool = True,
    ceiling_set_by: str = "pending_jobs_all",
) -> AlphaFairThrResize:
    """The policy under test. ``continuous`` by default, so a test needs no queue contention to get a size."""
    return AlphaFairThrResize(
        cluster_capacity_gpus=16,
        node_capacities=[8, 8],
        recommend=getattr(client, "predict_duration", None),
        job_specs=specs or {0: _spec(0.0), 1: _spec(10.0), 2: _spec(20.0)},
        continuous=continuous,
        ceiling_set_by=ceiling_set_by,
    )
