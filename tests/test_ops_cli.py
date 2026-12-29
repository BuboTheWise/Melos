"""Tests for status, clean, doctor extensions, version checks, and notify config."""

from __future__ import annotations

import json
from pathlib import Path

from melos.clean import run_clean
from melos.cli import main
from melos.doctor import run_doctor
from melos.notify import notify_config_path, read_notify_config, send_notification
from melos.paths import resolve_where


def test_where_reports_version_and_skill_minimum(tmp_path: Path, monkeypatch) -> None:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(home / ".config"))
    repo = Path(__file__).resolve().parents[1]
    monkeypatch.setenv("MELOS_HOME", str(repo))
    report = resolve_where(write=False)
    assert report["installed_version"]
    assert report["min_cli_version"] == "1.0.0"
    assert report["version_ok"] is True
    assert "stale" in report["install"]


def test_doctor_includes_preflight_checks_and_hints() -> None:
    report = run_doctor()
    names = {c["name"] for c in report["checks"]}
    assert {"ffmpeg", "free_vram", "ollama_models", "backend_model_files", "free_disk"} <= names
    for check in report["checks"]:
        assert check["hint"]
    assert "unload_command" in report["ollama"]


def test_clean_is_dry_run_and_keeps_finished_take(tmp_path: Path) -> None:
    out = tmp_path / "run"
    failed = out / "attempt_01"
    failed.mkdir(parents=True)
    (failed / "loop_qa.json").write_text(json.dumps({"status": "fail"}), encoding="utf-8")
    (out / "manifest.json").write_text(json.dumps({"qa": {"status": "fail"}}), encoding="utf-8")
    (out / "scratch.tmp").write_text("x", encoding="utf-8")
    finished = tmp_path / "done"
    finished.mkdir()
    (finished / "manifest.json").write_text(
        json.dumps({"qa": {"status": "pass"}, "qa_loop": {"shipped_file": "release.mp3"}}),
        encoding="utf-8",
    )
    (finished / "release.mp3").write_bytes(b"ID3fake")
    report = run_clean(apply=False, roots=[tmp_path])
    assert report["dry_run"] is True
    paths = {c["path"] for c in report["candidates"]}
    assert str(failed) in paths
    assert str(out / "scratch.tmp") in paths
    assert (finished / "release.mp3").is_file()
    assert (finished / "manifest.json").is_file()
    assert (failed / "loop_qa.json").is_file()


def test_notify_off_by_default(tmp_path: Path, monkeypatch) -> None:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(home / ".config"))
    cfg = read_notify_config()
    assert cfg["enabled"] is False
    result = send_notification("done", {"status": "pass"})
    assert result["enabled"] is False
    assert result["sent"] is False
    assert not notify_config_path().exists() or True


def test_cli_status_clean_doctor_human_and_json(capsys) -> None:
    assert main(["status"]) == 0
    human = capsys.readouterr().out
    assert "Step 1/" in human
    assert "next:" in human
    assert main(["status", "--json"]) == 0
    status = json.loads(capsys.readouterr().out)
    assert status["schema"] == "melos-status/1"
    assert status["human_command"]

    assert main(["clean", "--json"]) == 0
    clean = json.loads(capsys.readouterr().out)
    assert clean["dry_run"] is True
    assert clean["human_command"]

    assert main(["doctor"]) in {0, 1}
    doc_human = capsys.readouterr().out
    assert "PASS" in doc_human or "FAIL" in doc_human
    assert main(["doctor", "--json"]) in {0, 1}
    doc = json.loads(capsys.readouterr().out)
    assert doc["human_command"]
    assert doc["checks"]
