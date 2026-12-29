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


def _many_items(count: int = 40) -> list[dict]:
    items = []
    for i in range(1, count + 1):
        items.append(
            {
                "id": f"attempt-{i:02d}",
                "label": "01-demo",
                "section": "text2music",
                "stage": "produce",
                "status": "failed" if i < count else "running",
                "duration_s": 4,
                "attempt": i,
                "seed": 10 + i,
                "artifact": None,
                "error": "PIERCING_HIGH_OCTAVE" if i < count else None,
            }
        )
    return items


def test_refresh_keeps_scroll_and_cursor_past_first_page(tmp_path: Path) -> None:
    config = _config(tmp_path)

    async def run() -> None:
        app = MelosApp(config)
        async with app.run_test(size=(120, 24)) as pilot:
            await pilot.pause()
            app.controller.refresh = lambda: None  # keep injected rows across idle reloads
            app.controller.poll = lambda: None
            app.controller.state["items"] = _many_items(40)
            app.refresh_view()
            await pilot.pause()
            table = app.query_one("#ui-items")
            table.focus()
            table.move_cursor(row=30)
            await pilot.pause()
            assert table.row_count == 40
            assert table.max_scroll_y > 0
            assert table.cursor_row == 30
            selected_scroll = table.scroll_y
            assert selected_scroll > 0

            # Mouse-wheel style scroll that leaves the cursor on the selected row.
            wheel_target = max(0.0, float(selected_scroll) - 4.0)
            table.scroll_to(y=wheel_target, animate=False, force=True)
            await pilot.pause()
            before_cursor = table.cursor_row
            before_scroll = table.scroll_y
            assert before_cursor == 30
            assert before_scroll != selected_scroll or before_scroll > 0

            for tick in range(6):
                items = app.controller.state["items"]
                items[-1]["status"] = "running"
                items[-1]["error"] = f"tick {tick}"
                app.refresh_view()
                await pilot.pause()
                assert table.cursor_row == before_cursor
                assert table.scroll_y == before_scroll

            await pilot.press("down")
            await pilot.pause()
            key_cursor = table.cursor_row
            key_scroll = table.scroll_y
            for _ in range(4):
                app.refresh_view()
                await pilot.pause()
                assert table.cursor_row == key_cursor
                assert table.scroll_y == key_scroll
            await pilot.press("q")

    asyncio.run(run())


def test_inspector_shows_metric_versus_threshold(tmp_path: Path) -> None:
    config = _config(tmp_path)
    out = Path(config["out_dir"])
    attempt = out / "attempt_01"
    attempt.mkdir(parents=True)
    (attempt / "master.wav").write_bytes(b"take")
    findings = [
        "lyric recall 0.52 (fail below 0.70)",
        "loudness -18.4 LUFS (fail outside -16.0 +/- 1.5)",
    ]
    (attempt / "loop_qa.json").write_text(
        json.dumps(
            {
                "status": "fail",
                "failure_codes": ["LYRIC_RECALL_LOW", "QA_GATE_FAILED"],
                "qa_findings": findings,
                "checks": {
                    "lyrics": {"status": "fail", "coverage": 0.52, "min_coverage": 0.70},
                    "loudness": {
                        "status": "fail",
                        "integrated_lufs": -18.4,
                        "target_lufs": -16.0,
                        "tolerance_lufs": 1.5,
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    (out / "manifest.json").write_text(
        json.dumps(
            {
                "schema": "melos-provenance/1",
                "qa": {"status": "fail"},
                "qa_loop": {"shipped_file": None, "max_attempts": 3},
                "attempts": [
                    {
                        "attempt": 1,
                        "seed": 11,
                        "status": "fail",
                        "failure_codes": ["LYRIC_RECALL_LOW", "QA_GATE_FAILED"],
                        "qa_findings": findings,
                        "master": "attempt_01/master.wav",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    async def run() -> None:
        app = MelosApp(config)
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            inspector = str(app.query_one("#ui-inspect-pane").render())
            assert "lyric recall 0.52 (fail below 0.70)" in inspector
            assert "loudness -18.4 LUFS (fail outside -16.0 +/- 1.5)" in inspector
            await pilot.press("i")
            await pilot.pause()
            modal = str(app.screen.query_one("#ui-inspect").render())
            assert "lyric recall 0.52 (fail below 0.70)" in modal
            assert "loudness -18.4 LUFS (fail outside -16.0 +/- 1.5)" in modal
            await pilot.press("escape")
            await pilot.press("q")

    asyncio.run(run())


def test_inspector_tolerates_old_manifest_without_qa_findings(tmp_path: Path) -> None:
    config = _config(tmp_path)
    out = Path(config["out_dir"])
    attempt = out / "attempt_01"
    attempt.mkdir(parents=True)
    (attempt / "master.wav").write_bytes(b"take")
    (attempt / "loop_qa.json").write_text(
        json.dumps(
            {
                "status": "fail",
                "failure_codes": ["PIERCING_HIGH_OCTAVE"],
                "checks": {
                    "piercing_register": {
                        "status": "fail",
                        "above_share": 0.18,
                        "max_above_380": 0.10,
                        "median_f0_hz": 412.0,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    (out / "manifest.json").write_text(
        json.dumps(
            {
                "schema": "melos-provenance/1",
                "qa": {"status": "fail"},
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

    async def run() -> None:
        app = MelosApp(config)
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            inspector = str(app.query_one("#ui-inspect-pane").render())
            assert "register share above 380 Hz 0.18 (fail above 0.10)" in inspector
            await pilot.press("i")
            await pilot.pause()
            modal = str(app.screen.query_one("#ui-inspect").render())
            assert "register share above 380 Hz 0.18 (fail above 0.10)" in modal
            await pilot.press("escape")
            await pilot.press("q")

    asyncio.run(run())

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
