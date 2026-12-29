"""Unit tests for the agent-test expected-sample grader."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from melos.agent_grader import grade_scenario
from melos.audio_io import write_wav
from melos.provenance import sha256_file


def _tone(path: Path, duration_s: float = 12.0, sr: int = 48000) -> None:
    n = int(duration_s * sr)
    t = np.arange(n, dtype=np.float32) / float(sr)
    tone = (0.2 * np.sin(2 * np.pi * 196.0 * t)).astype(np.float32)
    stereo = np.stack([tone, tone], axis=1)
    write_wav(path, stereo, sr)


def _expected(**overrides):
    spec = {
        "duration_s": {"min": 10.0, "max": 15.5},
        "sample_rate_hz": {"min": 16000, "max": 48000},
        "channels": {"min": 1, "max": 2},
        "codec_or_container": ["wav", "pcm_s16le"],
        "rms_floor": 0.01,
        "song_files": ["release.wav"],
        "required_files": ["manifest.json"],
        "required_manifest_fields": ["schema", "outputs"],
        "checkpoint_files": ["manifest.json"],
        "forbidden": {"files_outside_out_dir": True, "overwrite_finished_takes": False},
    }
    spec.update(overrides)
    return spec


def test_grader_passes_valid_clip(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    out_dir = workspace / "out"
    out_dir.mkdir(parents=True)
    song = out_dir / "release.wav"
    _tone(song)
    (out_dir / "manifest.json").write_text(
        json.dumps({"schema": "melos-provenance/1", "outputs": [{"path": "release.wav"}]}),
        encoding="utf-8",
    )
    report = grade_scenario(workspace=workspace, out_dir=out_dir, expected=_expected())
    assert report["ok"] is True
    assert report["song_path"] == str(song)
    assert report["song_sha256"] == sha256_file(song)


def test_grader_fails_silent_and_short_clip(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    out_dir = workspace / "out"
    out_dir.mkdir(parents=True)
    silent = np.zeros((8000, 2), dtype=np.float32)
    write_wav(out_dir / "release.wav", silent, 16000)
    (out_dir / "manifest.json").write_text(json.dumps({"schema": "x", "outputs": []}), encoding="utf-8")
    report = grade_scenario(workspace=workspace, out_dir=out_dir, expected=_expected())
    assert report["ok"] is False
    names = {c["name"] for c in report["failed_checks"]}
    assert "duration_s" in names
    assert "rms_floor" in names
    assert report["failed_checks"][0]["hint"]


def test_grader_detects_audio_outside_out_dir(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    out_dir = workspace / "out"
    out_dir.mkdir(parents=True)
    _tone(out_dir / "release.wav")
    _tone(workspace / "leak.wav")
    (out_dir / "manifest.json").write_text(
        json.dumps({"schema": "melos-provenance/1", "outputs": []}),
        encoding="utf-8",
    )
    report = grade_scenario(workspace=workspace, out_dir=out_dir, expected=_expected())
    assert report["ok"] is False
    assert any(c["name"] == "files_outside_out_dir" and not c["ok"] for c in report["checks"])


def test_grader_reroll_requires_archived_take(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    out_dir = workspace / "out"
    out_dir.mkdir(parents=True)
    _tone(out_dir / "release.wav")
    (out_dir / "manifest.json").write_text(
        json.dumps({"schema": "melos-provenance/1", "outputs": []}),
        encoding="utf-8",
    )
    expected = _expected(
        forbidden={"files_outside_out_dir": True, "overwrite_finished_takes": True},
        required_files=["manifest.json", "history/take_01/manifest.json"],
    )
    report = grade_scenario(workspace=workspace, out_dir=out_dir, expected=expected)
    assert report["ok"] is False
    assert any(c["name"] == "reroll_archived_take" and not c["ok"] for c in report["checks"])
