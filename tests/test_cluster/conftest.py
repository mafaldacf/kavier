"""Fixtures shared by the cluster tests."""

from __future__ import annotations

from importlib.util import find_spec

import pytest

HAS_ADMISSION = find_spec("admission_policies") is not None
if HAS_ADMISSION:
    from kavier.sdk.cluster.core import engine
else:  # the cluster simulator does not load without the policies
    collect_ignore_glob = ["*"]


def pytest_terminal_summary(terminalreporter: pytest.TerminalReporter) -> None:
    if not HAS_ADMISSION:
        terminalreporter.write_line("WARNING: no admission policies, so tests/test_cluster was left out")


@pytest.fixture(autouse=True)
def _check_kept_vc_queues(monkeypatch: pytest.MonkeyPatch) -> None:
    """Compare the per-VC queues the backfill kernels keep with a fresh split of the queue, on every tick."""
    monkeypatch.setattr(engine, "CHECK_KEPT_VC_QUEUES", True)
