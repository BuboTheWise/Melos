"""Interactive TUI actions, detach, and take-preserving re-roll."""

from __future__ import annotations

import asyncio
import json
import os
import time
from pathlib import Path

import pytest

pytest.importorskip("textual")

from melos.qa_loop import run_qa_loop
from melos.tui import MelosApp
from tests.test_qa_loop import ALL_WORDS, VoiceBackend, _analyzer, _job


def _config(tmp_path: Path) -> dict:
    job = tmp_path / "job.json"
    job.write_text(json.dumps(_job()), encoding="utf-8")
    return {
        "input": str(job.resolve()),
        "out_dir": str((tmp_path / "out").resolve()),
        "device": "cpu",
        "max_attempts": 3,
    }


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    stat = Path(f"/proc/{pid}/stat")
    if stat.exists():
        return stat.read_text().split(")")[-1].split()[0] != "Z"
    return True


def test_option_toggles_and_unavailable_reroll(tmp_path: Path) -> None:
    config = _config(tmp_path)

    async def run() -> None:
        app = MelosApp(config)
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.press("c")
            await pilot.press("n")
            await pilot.press("b")
            await pilot.pause()
            assert app.controller.state["options"]["critic"] is True
            assert app.controller.state["options"]["no_separate"] is True
            assert app.controller.state["options"]["allow_best_effort"] is True
            await pilot.press("1")
            await pilot.press("r")
            await pilot.pause()
            message = str(app.query_one("#ui-message").render())
            assert "Step 2" in message
            await pilot.press("q")

    asyncio.run(run())


def test_quit_detaches_reattaches_and_stop_cancels(tmp_path: Path, monkeypatch) -> None:
    config = _config(tmp_path)
    Path(config["out_dir"]).mkdir()
    monkeypatch.setattr(
        "melos.ui_controller.build_command",
        lambda *a, **k: [__import__("sys").executable, "-c", "import time; time.sleep(30)"],
    )

    async def run() -> None:
        app = MelosApp(config)
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.press("s")
            await pilot.pause(0.3)
            pid = int(app.controller.job["pid"])
            await pilot.press("q")
        assert _alive(pid)
        app2 = MelosApp(config)
        async with app2.run_test(size=(120, 40)) as pilot:
            await pilot.pause(0.3)
            assert app2.controller.running
            health = str(app2.query_one("#ui-health").render())
            assert "PID" in health
            await pilot.press("x")
            await pilot.pause()
            await pilot.press("y")
            deadline = time.time() + 8
            while time.time() < deadline and _alive(pid):
                await pilot.pause(0.2)
            assert not _alive(pid)
            await pilot.press("q")

    asyncio.run(run())


def test_reroll_preserves_previous_take(tmp_path: Path) -> None:
    job_path = tmp_path / "job.json"
    job_path.write_text(json.dumps(_job()), encoding="utf-8")
    out = tmp_path / "out"
    backend = VoiceBackend(lambda n, req: "natural")
    first = run_qa_loop(job_path, out_dir=out, backend=backend, analyzer=_analyzer([ALL_WORDS]))
    assert first["ok"] is True
    shipped = out / str(first["shipped_file"])
    original = shipped.read_bytes()
    reroll_backend = VoiceBackend(lambda n, req: "natural")
    report = run_qa_loop(
        job_path,
        out_dir=out,
        backend=reroll_backend,
        analyzer=_analyzer([ALL_WORDS]),
        reroll=True,
    )
    assert report["ok"] is True
    archived = out / "history" / "take_01" / str(first["shipped_file"])
    assert archived.is_file()
    assert archived.read_bytes() == original
    assert reroll_backend.calls[0].seed == 11 + 9973
