"""Fake recommendation clients and jobs, shared by the jain-fair tests here and by Kavier's simulator tests."""

from __future__ import annotations

import pytest

import admission_policies as admission_module
from admission_policies import base as _admission_base
from admission_policies.policies import resizing as _resizing

MAX_REQUESTED_GPUS = 64  # largest request in the hand-made scenarios (the largest candidate size)
_TRACE_SPECS = {-1: {"gpus": MAX_REQUESTED_GPUS}}  # job_specs with only that request, of a job no test admits


@pytest.fixture(autouse=True)
def _pin_policy_constants(monkeypatch: pytest.MonkeyPatch) -> None:
    """The hand-derived oracles below assume the original rules: <= 2x growth, 50% dominant share, and no
    overtaken requirement (their tiny scenarios cannot overtake 5 jobs)."""
    monkeypatch.setattr(admission_module, "DEFAULT_MAX_GROWTH_FACTOR", 2)
    monkeypatch.setattr(admission_module, "DEFAULT_DOMINANT_SHARE", 0.5)
    monkeypatch.setattr(_admission_base, "DEFAULT_MAX_GROWTH_FACTOR", 2)
    monkeypatch.setattr(_admission_base, "DEFAULT_DOMINANT_SHARE", 0.5)
    monkeypatch.setattr(_admission_base, "DEFAULT_OVERTAKEN", 0)
    monkeypatch.setattr(_resizing, "DEFAULT_MAX_GROWTH_FACTOR", 2)


def _valid_job_spec(job_id: str = "j0", orig_gpus: int = 20, orig_nodes: int = 1, duration_s: float = 100.0) -> dict:
    return {
        "job_id": job_id,
        "gpus": orig_gpus,
        "nodes": orig_nodes,
        "duration_s": duration_s,
        "metadata": {
            "metadata.model_name": "granite-3.1-8b-instruct",
            "metadata.method": "full",
            "metadata.tokens_per_sample": "20000",
            "metadata.batch_size": "8",
            "metadata.train_runtime": "50.0",
        },
    }


class _FairestClient:
    """A recommendation client without HTTP: /policies/jain-fair answers the fairest size at or above ``minimum``
    (None: no minimum), as the service's ``fairest`` rule does, or fails.

    /predictions/duration answers ``duration_s`` (None: no estimate, so the policy rescales linearly), or fails with
    ``duration_fails``."""

    def __init__(
        self, minimum: int | None, fails: bool = False, duration_s: float | None = None, duration_fails: bool = False
    ) -> None:
        self.minimum, self.fails = minimum, fails
        self.duration_s, self.duration_fails = duration_s, duration_fails
        self.requests: list = []  # /policies/jain-fair
        self.duration_requests: list = []
        self.last_fallback_reason: str | None = None
        self.last_min_gpus: int | None = None

    def recommend_jain_fair(self, request):  # noqa: ANN001, ANN201
        from admission_policies.recommender import BestCandidate

        assert request.selection_rule == "fairest"
        self.requests.append(request)
        self.last_fallback_reason = self.last_min_gpus = None
        if self.fails:  # what the client does after an error with on_error="fallback"
            self.last_fallback_reason = "unavailable"
            return None
        self.last_min_gpus = self.minimum
        kept = [(gpus, jain) for gpus, jain in request.candidates if gpus >= (self.minimum or 1)]
        if not kept:
            self.last_fallback_reason = "no-valid-size"
            return None
        gpus, jain = min(kept, key=lambda c: (-round(c[1], 12), abs(c[0] - request.orig_gpus), c[0]))
        return BestCandidate(gpus, 1, None, jain, 0.0)

    def predict_duration(self, request):  # noqa: ANN001, ANN201
        from admission_policies.recommender import Recommendation as ServiceRecommendation

        self.duration_requests.append(request)
        if self.duration_fails:
            self.last_fallback_reason = "unavailable"
            return None
        return ServiceRecommendation(gpus=request.target_gpus, nodes=1, duration_s=self.duration_s)
_EMPTY_TRAINING = {
    "metadata.model_name": "",
    "metadata.method": "",
    "metadata.tokens_per_sample": "",
    "metadata.batch_size": "",
}


def _unreachable_service():
    """The bound ``predict_duration`` of a client whose service does not exist: any request to it raises an error."""
    from admission_policies.recommender import RecommendationClient

    return RecommendationClient("http://127.0.0.1:1", timeout_s=0.5, on_error="fail").predict_duration
