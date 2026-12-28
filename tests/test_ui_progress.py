"""Health counts, anomaly alerts, and inner-step progress parsing."""

from __future__ import annotations

from melos.ui_progress import anomaly_alerts, format_inner_progress, health_counts, parse_engine_progress
from melos.ui_state import make_item, make_state


def _state(items: list[dict]) -> dict:
    return make_state(
        {"name": "01-demo", "input": "/tmp/job.json", "out_dir": "/tmp/out", "hardware_profile": "auto"},
        [
            {"number": 1, "id": "validate", "label": "Validate job", "status": "passed"},
            {"number": 2, "id": "produce", "label": "Produce: render, QA, retry", "status": "running"},
            {"number": 3, "id": "verify", "label": "Verify provenance", "status": "queued"},
        ],
        items,
        "produce",
    )


def test_health_counts_and_retrying() -> None:
    items = [
        make_item("attempt-01", status="failed", attempt=1, error="PIERCING_HIGH_OCTAVE"),
        make_item("attempt-02", status="running", attempt=2),
        make_item("attempt-03", status="queued"),
    ]
    counts = health_counts(_state(items))
    assert counts["failed"] == 1
    assert counts["active"] == 1
    assert counts["retrying"] == 1
    assert counts["pending"] == 1


def test_anomaly_consecutive_failure_codes() -> None:
    items = [
        make_item("attempt-01", status="failed", attempt=1, error="VOCAL_FORMANT_MISMATCH"),
        make_item("attempt-02", status="failed", attempt=2, error="VOCAL_FORMANT_MISMATCH"),
    ]
    alerts = anomaly_alerts(_state(items))
    joined = " | ".join(alerts)
    assert "VOCAL_FORMANT_MISMATCH" in joined
    assert "consecutive" in joined


def test_parse_engine_progress() -> None:
    info = parse_engine_progress("attempt 2 seed=12 QA")
    assert info is not None
    assert info["attempt"] == 2
    text = format_inner_progress(info)
    assert "attempt 2" in text
    denoise = parse_engine_progress("[12/50] - rendering")
    assert denoise is not None
    assert denoise["step"] == 12
