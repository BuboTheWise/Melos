"""Unit tests for the agent-test runner with a stubbed agent transcript."""

from __future__ import annotations

import json
from pathlib import Path

from melos.agent_test import hermes_command, load_scenarios, run_battery
from melos.cli import main
from melos.mock_engine import MockToneBackend, mock_engine_enabled
from melos.engine import EngineRequest


def test_scenarios_and_expected_samples_are_present() -> None:
    scenarios = load_scenarios()
    ids = [s["id"] for s in scenarios]
    assert ids == ["01-instrumental-clip", "02-lyrics-clip", "03-reroll-take"]
    for scenario in scenarios:
        assert scenario["request"]
        assert scenario["timeout_s"] > 0
        spec = scenario["expected_spec"]
        assert spec["duration_s"]["min"] >= 10
        assert spec["rms_floor"] > 0
        assert spec["required_manifest_fields"]


def test_hermes_invocation_uses_verified_noninteractive_flags(tmp_path: Path) -> None:
    cmd = hermes_command(query_file=tmp_path / "q.txt", model="qwen2.5:9b", timeout_s=30)
    assert cmd[:2] == ["hermes", "chat"]
    for flag in ("--cli", "--oneshot", "--quiet", "--yolo", "--query-file", "--skills", "--model"):
        assert flag in cmd
    assert "melos" in cmd
    assert "qwen2.5:9b" in cmd


def test_mock_backend_writes_requested_duration(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("MELOS_ENGINE", "mock")
    assert mock_engine_enabled() is True
    out = tmp_path / "tone.wav"
    MockToneBackend().render(
        EngineRequest(mode="text2music", caption="warm pads", lyrics="", seed=7, out_wav=out, duration_s=12.0)
    )
    assert out.is_file() and out.stat().st_size > 0


def test_stub_battery_mock_backend_passes(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("MELOS_ENGINE", "mock")
    report = run_battery(
        backend="mock",
        agent="stub",
        model="stub",
        results_dir=tmp_path / "results",
        keep_workspace=True,
    )
    assert report["schema"] == "melos-agent-test/1"
    assert report["ok"] is True, json.dumps(report.get("scenarios"), indent=2)
    assert report["exit_code"] == 0
    assert report["pass_rate"] == 1.0
    assert len(report["scenarios"]) == 3
    for row in report["scenarios"]:
        assert row["status"] == "pass"
        assert row["song_path"]
        assert row["song_sha256"]
        assert Path(row["song_path"]).is_file()
        assert Path(row["song_path"]).is_relative_to(tmp_path / "results")
        assert row["duration_s"] >= 0
        assert row["output_paths"]["song"] == row["song_path"]
    reroll = next(r for r in report["scenarios"] if r["scenario"] == "03-reroll-take")
    assert (Path(reroll["out_dir"]) / "history" / "take_01" / "manifest.json").is_file()


def test_cli_agent_test_json(tmp_path: Path, monkeypatch, capsys) -> None:
    monkeypatch.setenv("MELOS_ENGINE", "mock")
    code = main(["agent-test", "--backend", "mock", "--agent", "stub", "--json"])
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert code == 0
    assert payload["ok"] is True
    assert payload["scenarios"][0]["song_sha256"]
    assert payload["exit_code"] == 0
