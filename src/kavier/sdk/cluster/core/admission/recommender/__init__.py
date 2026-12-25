"""Recommendation client and data classes for kavier's admission policy.

Stdlib-only HTTP client that communicates with an external recommendation service.

The names are loaded on first use, so a run without a service does not load the HTTP client.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from kavier._lazy import lazy_getattr

if TYPE_CHECKING:  # type-checkers only; never imported at runtime
    from kavier.sdk.cluster.core.admission.recommender.client import (
        MAX_BODY_BYTES as MAX_BODY_BYTES,
    )
    from kavier.sdk.cluster.core.admission.recommender.client import (
        RecommendationClient as RecommendationClient,
    )
    from kavier.sdk.cluster.core.admission.recommender.client import (
        _validate_loopback_url as _validate_loopback_url,
    )
    from kavier.sdk.cluster.core.admission.recommender.types import (
        AlphaSize as AlphaSize,
    )
    from kavier.sdk.cluster.core.admission.recommender.types import (
        AlphaSizeRequest as AlphaSizeRequest,
    )
    from kavier.sdk.cluster.core.admission.recommender.types import (
        BestCandidate as BestCandidate,
    )
    from kavier.sdk.cluster.core.admission.recommender.types import (
        CandidatesRequest as CandidatesRequest,
    )
    from kavier.sdk.cluster.core.admission.recommender.types import (
        MinGpus as MinGpus,
    )
    from kavier.sdk.cluster.core.admission.recommender.types import (
        MinGpusRequest as MinGpusRequest,
    )
    from kavier.sdk.cluster.core.admission.recommender.types import (
        Recommendation as Recommendation,
    )
    from kavier.sdk.cluster.core.admission.recommender.types import (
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

__getattr__ = lazy_getattr(globals(), attrs=_LAZY_EXPORTS)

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
