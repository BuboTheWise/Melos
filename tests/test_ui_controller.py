"""Command mapping, detached jobs, and cancellation."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

from melos.ui_controller import Controller, build_command, job_path
from melos.ui_manifest import load_state
from tests.test_qa_loop import _job


def _write_job(tmp_path: Path) -> Path:
    path = tmp_path / "job.json"
    path.write_text(json.dumps(_job()), encoding="utf-8")
    return path


def _config(tmp_path: Path, job: Path, out: Path | None = None) -> dict:
    return {
        "input": str(job.resolve()),
        "out_dir": str((out or (tmp_path / "out")).resolve()),
        "device": "cpu",
        "max_attempts": 3,
    }


def test_build_command_mappings(tmp_path: Path) -> None:
    job = _write_job(tmp_path)
    spaced = tmp_path / "out dir"
    config = _config(tmp_path, job, spaced)
    state = load_state(job, spaced, device="cpu")
    validate = build_command(config, {**state, "active_step": "validate"}, "start")
    assert validate[:3] == [sys.executable, "-m", "melos"]
    assert "validate" in validate
    produce = build_command(config, {**state, "active_step": "produce"}, "start")
    assert "produce" in produce
    assert "--resume" not in produce
    assert "--progress-jsonl" in produce
    assert str(spaced) in produce
    try:
        build_command(config, {**state, "active_step": "verify"}, "start")
        raise AssertionError("verify without manifest should fail")
    except ValueError as exc:
        assert "No manifest exists" in str(exc)
    spaced.mkdir()
    (spaced / "manifest.json").write_text("{}", encoding="utf-8")
    resume_state = load_state(job, spaced, device="cpu")
    resume_state["active_step"] = "produce"
    resume_state["options"]["critic"] = True
    resume_state["options"]["no_separate"] = True
    resume_state["options"]["allow_best_effort"] = True
    resume = build_command(config, resume_state, "start")
    assert "--resume" in resume
    assert "--critic" in resume
    assert "--no-separate" in resume
    assert "--allow-best-effort" in resume
    reroll = build_command(config, resume_state, "reroll", ["attempt-01"])
    assert "--reroll" in reroll
    try:
        build_command(config, {**state, "active_step": "validate"}, "reroll")
        raise AssertionError("reroll on validate should fail")
    except ValueError as exc:
        assert "Step 2" in str(exc)
    verify = build_command(config, {**resume_state, "active_step": "verify"}, "start")
    assert "verify" in verify


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    stat = Path(f"/proc/{pid}/stat")
    if stat.exists():
        return stat.read_text().split(")")[-1].split()[0] != "Z"
    return True


def test_detached_job_survives_close_and_cancel_stops(tmp_path: Path, monkeypatch) -> None:
    job = _write_job(tmp_path)
    config = _config(tmp_path, job)
    Path(config["out_dir"]).mkdir()

    def fake_command(cfg, state, action, item_ids=None):
        return [sys.executable, "-c", "import time; print('tick', flush=True); time.sleep(30)"]

    monkeypatch.setattr("melos.ui_controller.build_command", fake_command)
    controller = Controller(config)
    controller.start("start")
    pid = int(controller.job["pid"])
    assert job_path(config).is_file()
    time.sleep(0.3)
    controller.poll()
    assert any("tick" in line for line in controller.logs)
    controller.close()
    assert _alive(pid)
    again = Controller(config)
    assert again.running
    assert again.worker_status()["alive"]
    again.cancel()
    deadline = time.time() + 8
    while time.time() < deadline and _alive(pid):
        time.sleep(0.1)
    assert not _alive(pid)


def test_stale_pid_marks_idle_and_preserves_takes(tmp_path: Path) -> None:
    job = _write_job(tmp_path)
    out = tmp_path / "out"
    attempt = out / "attempt_01"
    attempt.mkdir(parents=True)
    master = attempt / "master.wav"
    master.write_bytes(b"finished-take")
    (out / "manifest.json").write_text(
        json.dumps(
            {
                "schema": "melos-provenance/1",
                "qa": {"status": "running"},
                "qa_loop": {"shipped_file": None, "max_attempts": 3},
                "attempts": [
                    {
                        "attempt": 1,
                        "seed": 11,
                        "status": "fail",
                        "failure_codes": ["VOCAL_FORMANT_MISMATCH"],
                        "master": "attempt_01/master.wav",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    dead_pid = 999999
    (out / ".tui-job.json").write_text(
        json.dumps(
            {
                "pid": dead_pid,
                "command": ["python", "-m", "melos", "produce"],
                "started_at": "2026-01-01T00:00:00Z",
                "log_path": str(out / ".tui-job.log"),
                "events_path": str(tmp_path / ".melos" / "ui" / "produce.events.jsonl"),
                "start_time": "1",
            }
        ),
        encoding="utf-8",
    )
    controller = Controller(_config(tmp_path, job, out))
    assert controller.running is False
    status = controller.worker_status()
    assert status["idle"] is True
    assert status["alive"] is False
    stale = json.loads((out / ".tui-job.json").read_text(encoding="utf-8"))
    assert stale["stale"] is True
    assert stale["alive"] is False
    assert master.read_bytes() == b"finished-take"
    assert controller.state["items"][0]["status"] == "failed"
    produce = build_command(controller.config, {**controller.state, "active_step": "produce"}, "start")
    assert "--resume" in produce


def test_second_start_rejected(tmp_path: Path, monkeypatch) -> None:
    job = _write_job(tmp_path)
    config = _config(tmp_path, job)
    Path(config["out_dir"]).mkdir()
    monkeypatch.setattr(
        "melos.ui_controller.build_command",
        lambda *a, **k: [sys.executable, "-c", "import time; time.sleep(10)"],
    )
    controller = Controller(config)
    controller.start("start")
    try:
        try:
            controller.start("start")
            raise AssertionError("second start should fail")
        except ValueError as exc:
            assert "already running" in str(exc)
    finally:
        controller.cancel()


def test_cancel_stops_grandchild(tmp_path: Path, monkeypatch) -> None:
    job = _write_job(tmp_path)
    config = _config(tmp_path, job)
    Path(config["out_dir"]).mkdir()
    script = (
        "import subprocess, sys, time\n"
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'], start_new_session=True)\n"
        "print(child.pid, flush=True)\n"
        "time.sleep(30)\n"
    )
    monkeypatch.setattr(
        "melos.ui_controller.build_command",
        lambda *a, **k: [sys.executable, "-c", script],
    )
    controller = Controller(config)
    controller.start("start")
    deadline = time.time() + 5
    grandchild = None
    while time.time() < deadline and grandchild is None:
        controller.poll()
        for line in controller.logs:
            if line.strip().isdigit():
                grandchild = int(line.strip())
                break
        time.sleep(0.1)
    assert grandchild is not None
    controller.cancel()
    deadline = time.time() + 8
    while time.time() < deadline and (_alive(int(controller.job["pid"]) if controller.job else 0) or _alive(grandchild)):
        time.sleep(0.1)
    assert not _alive(grandchild)
