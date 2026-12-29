"""Recommendation client and data classes of the admission policies.

Stdlib-only HTTP client that communicates with an external recommendation service.

The names are loaded on first use, so a run without a service does not load the HTTP client.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # type-checkers only; never imported at runtime
    from admission_policies.recommender.client import (
        MAX_BODY_BYTES as MAX_BODY_BYTES,
    )
    from admission_policies.recommender.client import (
        RecommendationClient as RecommendationClient,
    )
    from admission_policies.recommender.client import (
        _validate_loopback_url as _validate_loopback_url,
    )
    from admission_policies.recommender.types import (
        AlphaSize as AlphaSize,
    )
    from admission_policies.recommender.types import (
        AlphaSizeRequest as AlphaSizeRequest,
    )
    from admission_policies.recommender.types import (
        BestCandidate as BestCandidate,
    )
    from admission_policies.recommender.types import (
        CandidatesRequest as CandidatesRequest,
    )
    from admission_policies.recommender.types import (
        MinGpus as MinGpus,
    )
    from admission_policies.recommender.types import (
        MinGpusRequest as MinGpusRequest,
    )
    from admission_policies.recommender.types import (
        Recommendation as Recommendation,
    )
    from admission_policies.recommender.types import (
        RecommendationRequest as RecommendationRequest,
    )

_LAZY_EXPORTS = {
    "MAX_BODY_BYTES": "client",
    "RecommendationClient": "client",
    "_validate_loopback_url": "client",
    "AlphaSize": "types",
    "AlphaSizeRequest": "types",
    "BestCandidate": "types",
    "CandidatesRequest": "types",
    "MinGpus": "types",
    "MinGpusRequest": "types",
    "Recommendation": "types",
    "RecommendationRequest": "types",
}


def __getattr__(name: str) -> Any:
    if name not in _LAZY_EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(f"{__name__}.{_LAZY_EXPORTS[name]}"), name)
    globals()[name] = value  # kept, so the next access skips this function
    return value


__all__ = [
    "MAX_BODY_BYTES",
    "AlphaSize",
    "AlphaSizeRequest",
    "BestCandidate",
    "CandidatesRequest",
    "MinGpus",
    "MinGpusRequest",
    "Recommendation",
    "RecommendationClient",
    "RecommendationRequest",
]
