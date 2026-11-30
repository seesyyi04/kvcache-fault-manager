# tests/conftest.py
# configuration test
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@pytest.fixture(autouse=True)
def _detection_log_in_tmp(tmp_path, monkeypatch):
    """Detectors now write a run_header on construction; keep test output out of cwd."""
    monkeypatch.setenv("DETECTION_LOG_PATH", str(tmp_path / "detection_events.jsonl"))
    monkeypatch.setenv("KVFM_RUN_ID", "test-run")
    # Sweep settings exported in the shell must not change what the tests check.
    monkeypatch.delenv("DETECTION_STATE_CHECK_INTERVAL", raising=False)
    monkeypatch.delenv("DETECTION_COVERAGE_INTERVAL", raising=False)