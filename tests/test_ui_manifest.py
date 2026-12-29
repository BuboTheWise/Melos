"""Manifest adapter to ui-state/1."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from melos.ui_manifest import load_state
from melos.ui_state import validate_state


def _job() -> dict:
    return {
        "schema": "melos-job/1",
        "job_id": "loop-001",
        "track": "01-demo",
        "version": "v1",
        "mode": "text2music",
        "caption": "warm acoustic guitar, steady drums",
        "parts": [{"id": "main", "lyrics": "hello brave world", "duration_s": 4.0}],
        "seeds": [11],
        "target_lufs": -16.0,
    }


def _write_job(tmp_path: Path) -> Path:
    path = tmp_path / "job.json"
    path.write_text(json.dumps(_job()), encoding="utf-8")
    return path


def test_job_without_output(tmp_path: Path) -> None:
    path = _write_job(tmp_path)
    before = path.read_bytes()
    state = load_state(path, tmp_path / "job_produce")
    validate_state(state)
    assert state["project"]["name"] == "01-demo"
    assert [item["status"] for item in state["items"]] == ["queued"]
    assert state["items"][0]["id"] == "attempt-01"
    assert state["items"][0]["seed"] == 11
    assert state["steps"][0]["status"] == "passed"
    assert state["steps"][1]["status"] == "queued"
    assert path.read_bytes() == before


def test_passed_and_failed_attempts(tmp_path: Path) -> None:
    path = _write_job(tmp_path)
    out = tmp_path / "out"
    attempt = out / "attempt_01"
    attempt.mkdir(parents=True)
    (attempt / "master.wav").write_bytes(b"wav")
    (out / "release.wav").write_bytes(b"rel")
    (out / "qa_loop_report.json").write_text("{}", encoding="utf-8")
    manifest = {
        "schema": "melos-provenance/1",
        "qa": {"status": "pass"},
        "qa_loop": {"shipped_file": "release.wav"},
        "attempts": [
            {
                "attempt": 1,
                "seed": 11,
                "status": "fail",
                "failure_codes": ["PIERCING_HIGH_OCTAVE"],
                "master": "attempt_01/master.wav",
            },
            {
                "attempt": 2,
                "seed": 12,
                "status": "pass",
                "failure_codes": [],
                "master": "attempt_01/master.wav",
            },
        ],
    }
    (out / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    state = load_state(path, out)
    by_id = {item["id"]: item for item in state["items"]}
    assert by_id["attempt-01"]["status"] == "failed"
    assert "PIERCING_HIGH_OCTAVE" in (by_id["attempt-01"]["error"] or "")
    assert by_id["attempt-01"]["qa_findings"] == ["PIERCING_HIGH_OCTAVE"]
    assert by_id["attempt-02"]["status"] == "passed"
    assert state["steps"][1]["status"] == "passed"
    assert state["artifacts"]["final"]
    assert state["artifacts"]["review"]


def test_interrupted_attempt_directory(tmp_path: Path) -> None:
    path = _write_job(tmp_path)
    out = tmp_path / "out"
    adir = out / "attempt_01"
    adir.mkdir(parents=True)
    (adir / "master.wav").write_bytes(b"wav")
    state = load_state(path, out)
    assert state["items"][0]["status"] == "failed"
    assert state["items"][0]["error"] == "interrupted"
    assert state["items"][0]["artifact"]
    assert state["steps"][1]["status"] == "failed"


def test_archived_takes_and_malformed_optional_manifest(tmp_path: Path) -> None:
    path = _write_job(tmp_path)
    out = tmp_path / "out"
    hist = out / "history" / "take_01"
    hist.mkdir(parents=True)
    (hist / "manifest.json").write_text("{}", encoding="utf-8")
    (out / "manifest.json").write_text("{", encoding="utf-8")
    state = load_state(path, out)
    assert state["warnings"]
    assert state["artifacts"]["history"]
    with pytest.raises(ValueError):
        load_state(tmp_path / "missing.json")
    bad = tmp_path / "bad.json"
    bad.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError):
        load_state(bad)
