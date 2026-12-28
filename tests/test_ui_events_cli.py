"""Optional --progress-jsonl emission from the CLI."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from melos.cli import main
from tests.test_qa_loop import ALL_WORDS, VoiceBackend, _analyzer, _job


def _events(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_validate_and_verify_emit_run_events(tmp_path: Path, capsys) -> None:
    job_path = tmp_path / "job.json"
    job_path.write_text(json.dumps(_job()), encoding="utf-8")
    events = tmp_path / "validate.events.jsonl"
    code = main(["validate", str(job_path), "--json", "--progress-jsonl", str(events)])
    captured = capsys.readouterr()
    assert code == 0, captured.err
    json.loads(captured.out)
    payload = _events(events)
    assert payload[0]["type"] == "run_started"
    assert payload[-1]["type"] == "run_finished"
    assert payload[-1]["exit_code"] == 0

    manifest = tmp_path / "empty-manifest.json"
    manifest.write_text(json.dumps({"schema": "melos-provenance/1", "outputs": {}}), encoding="utf-8")
    verify_events = tmp_path / "verify.events.jsonl"
    code = main(["verify", str(manifest), "--json", "--progress-jsonl", str(verify_events)])
    captured = capsys.readouterr()
    payload = _events(verify_events)
    assert payload[0]["type"] == "run_started"
    assert payload[-1]["type"] == "run_finished"
    assert code in {0, 2}


def test_produce_emits_attempt_events(tmp_path: Path, capsys, monkeypatch: pytest.MonkeyPatch) -> None:
    job_path = tmp_path / "job.json"
    job_path.write_text(json.dumps(_job()), encoding="utf-8")
    import melos.qa_loop as ql

    backend = VoiceBackend(lambda n, req: "piercing" if n == 1 else "natural")
    orig = ql.run_qa_loop

    def patched(*a, **k):
        k["backend"] = backend
        k["analyzer"] = _analyzer([ALL_WORDS])
        return orig(*a, **k)

    monkeypatch.setattr("melos.cli.run_qa_loop", patched)
    events = tmp_path / "produce.events.jsonl"
    code = main(
        [
            "produce",
            str(job_path),
            "--out-dir",
            str(tmp_path / "out"),
            "--json",
            "--progress-jsonl",
            str(events),
        ]
    )
    captured = capsys.readouterr()
    assert code == 0, captured.err
    json.loads(captured.out)
    payload = _events(events)
    assert payload[0]["type"] == "run_started"
    assert payload[-1]["type"] == "run_finished"
    statuses = [e["item"]["status"] for e in payload if e["type"] == "item"]
    assert "running" in statuses
    assert "failed" in statuses
    assert "passed" in statuses


def test_progress_path_collision_interrupt_and_omit(tmp_path: Path, capsys, monkeypatch: pytest.MonkeyPatch) -> None:
    job_path = tmp_path / "job.json"
    job_path.write_text(json.dumps(_job()), encoding="utf-8")
    code = main(["validate", str(job_path), "--progress-jsonl", str(job_path)])
    captured = capsys.readouterr()
    assert code == 2
    assert "--progress-jsonl must name a separate event file" in captured.err

    events = tmp_path / "cancel.events.jsonl"
    script = (
        "import melos.cli as cli\n"
        "def boom(args):\n"
        "    raise KeyboardInterrupt\n"
        "cli._cmd_validate = boom\n"
        "try:\n"
        f"    cli.main(['validate', {str(job_path)!r}, '--progress-jsonl', {str(events)!r}])\n"
        "except KeyboardInterrupt:\n"
        "    raise SystemExit(130)\n"
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(["src", "."])
    proc = subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        capture_output=True,
        text=True,
        env=env,
        cwd=str(Path(__file__).resolve().parent.parent),
    )
    assert proc.returncode == 130, proc.stderr
    payload = _events(events)
    assert payload[-1]["type"] == "run_finished"
    assert payload[-1]["cancelled"] is True
    assert payload[-1]["exit_code"] == 130

    code = main(["validate", str(job_path), "--json"])
    assert code == 0
    assert not (tmp_path / "validate.events.jsonl").exists()
