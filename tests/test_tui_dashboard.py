"""Headless Textual dashboard checks."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

pytest.importorskip("textual")

from melos.tui import IDLE_HINT, MelosApp
from tests.test_qa_loop import _job


def _config(tmp_path: Path) -> dict:
    job = tmp_path / "job.json"
    job.write_text(json.dumps(_job()), encoding="utf-8")
    return {
        "input": str(job.resolve()),
        "out_dir": str((tmp_path / "out").resolve()),
        "device": "cpu",
        "max_attempts": 3,
    }


def test_dashboard_widgets_health_help_and_idle(tmp_path: Path) -> None:
    config = _config(tmp_path)

    async def run() -> None:
        app = MelosApp(config)
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            assert app.query_one("#ui-header")
            assert app.query_one("#ui-steps")
            assert app.query_one("#ui-health")
            assert app.query_one("#ui-alert")
            assert app.query_one("#ui-items")
            assert app.query_one("#ui-progress")
            assert app.query_one("#ui-log")
            assert app.query_one("#ui-inspect-pane")
            health = str(app.query_one("#ui-health").render())
            assert "Passed" in health
            assert "Failed" in health
            assert "Pending" in health
            idle = str(app.query_one("#ui-idle").render())
            assert IDLE_HINT in idle
            await pilot.press("?")
            await pilot.pause()
            help_text = str(app.screen.query_one("#ui-help").render())
            assert "start/resume" in help_text.lower() or "Start or resume" in help_text
            await pilot.press("escape")
            await pilot.pause()
            await pilot.press("1")
            await pilot.pause()
            assert app.controller.state["active_step"] == "validate"
            await pilot.press("2")
            await pilot.press("space")
            await pilot.press("i")
            await pilot.pause()
            await pilot.press("escape")
            await pilot.press("l")
            await pilot.press("q")

    asyncio.run(run())


def test_anomaly_banner_and_failure_detail(tmp_path: Path) -> None:
    config = _config(tmp_path)

    async def run() -> None:
        app = MelosApp(config)
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            items = app.controller.state["items"]
            items[0]["status"] = "failed"
            items[0]["error"] = "PIERCING_HIGH_OCTAVE"
            items.append(
                {
                    "id": "attempt-02",
                    "label": "01-demo",
                    "section": "text2music",
                    "stage": "produce",
                    "status": "failed",
                    "duration_s": 4,
                    "attempt": 2,
                    "seed": 12,
                    "artifact": None,
                    "error": "PIERCING_HIGH_OCTAVE",
                }
            )
            app.refresh_view()
            alert = str(app.query_one("#ui-alert").render())
            assert "PIERCING_HIGH_OCTAVE" in alert
            assert "consecutive" in alert
            inspector = str(app.query_one("#ui-inspect-pane").render())
            assert "PIERCING_HIGH_OCTAVE" in inspector
            await pilot.press("q")

    asyncio.run(run())


def test_stale_pid_reopen_shows_idle(tmp_path: Path) -> None:
    config = _config(tmp_path)
    out = Path(config["out_dir"])
    attempt = out / "attempt_01"
    attempt.mkdir(parents=True)
    (attempt / "master.wav").write_bytes(b"take")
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
                        "failure_codes": ["PIERCING_HIGH_OCTAVE"],
                        "master": "attempt_01/master.wav",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (out / ".tui-job.json").write_text(
        json.dumps({"pid": 999999, "start_time": "1", "command": ["melos", "produce"]}),
        encoding="utf-8",
    )

    async def run() -> None:
        app = MelosApp(config)
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            assert app.controller.running is False
            assert app.controller.worker_status()["idle"] is True
            health = str(app.query_one("#ui-health").render())
            assert "Worker idle" in health
            idle = str(app.query_one("#ui-idle").render())
            assert IDLE_HINT in idle
            stale = json.loads((out / ".tui-job.json").read_text(encoding="utf-8"))
            assert stale.get("stale") is True
            await pilot.press("q")

    asyncio.run(run())


def test_narrow_layout(tmp_path: Path) -> None:
    config = _config(tmp_path)

    async def run() -> None:
        app = MelosApp(config)
        async with app.run_test(size=(80, 30)) as pilot:
            await pilot.pause()
            body = app.query_one("#ui-body")
            assert body.styles.layout.name == "vertical" or str(body.styles.layout) == "vertical"
            await pilot.press("q")

    asyncio.run(run())
