"""Fixtures shared by the cluster tests."""

from __future__ import annotations

import pytest

from kavier.sdk.cluster.core import engine


@pytest.fixture(autouse=True)
def _check_kept_vc_queues(monkeypatch: pytest.MonkeyPatch) -> None:
    """Compare the per-VC queues the backfill kernels keep with a fresh split of the queue, on every tick."""
    monkeypatch.setattr(engine, "CHECK_KEPT_VC_QUEUES", True)
