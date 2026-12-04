"""Recommendation client and data classes for kavier's admission policy.

Stdlib-only HTTP client that communicates with an external recommendation service.
"""

from kavier.sdk.cluster.core.recommender.client import (
    MAX_BODY_BYTES,
    RecommendationClient,
    _validate_loopback_url,
)
from kavier.sdk.cluster.core.recommender.types import (
    BestCandidate,
    CandidatesRequest,
    Recommendation,
    RecommendationRequest,
)

__all__ = [
    "MAX_BODY_BYTES",
    "BestCandidate",
    "CandidatesRequest",
    "Recommendation",
    "RecommendationClient",
    "RecommendationRequest",
]
