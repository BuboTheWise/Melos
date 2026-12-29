"""melos tui CLI entry, snapshot, and missing Textual handling."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from melos.cli import main
from tests.test_qa_loop import _job


def _write_job(tmp_path: Path) -> Path:
    path = tmp_path / "job.json"
    path.write_text(json.dumps(_job()), encoding="utf-8")
    return path


def test_pyproject_tui_extra() -> None:
    if sys.version_info < (3, 11):
        return
    import tomllib

    data = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))
    assert data["project"]["optional-dependencies"]["tui"] == ["textual>=0.86,<9"]
    assert data["project"]["dependencies"] == [
        "numpy>=1.24",
        "mitos @ git+https://github.com/BuboTheWise/Mitos.git@v0.1.0",
    ]
    assert data["project"]["optional-dependencies"]["dev"] == ["pytest>=8.0"]


def test_snapshot_without_textual(tmp_path: Path, capsys, monkeypatch) -> None:
    job = _write_job(tmp_path)
    monkeypatch.setitem(sys.modules, "textual", None)
    code = main(["tui", str(job), "--out-dir", str(tmp_path / "out"), "--snapshot", "--device", "cpu"])
    captured = capsys.readouterr()
    assert code == 0, captured.err
    state = json.loads(captured.out)
    assert state["schema"] == "ui-state/1"
    assert state["app"] == "melos"
    assert state["options"]["device"] == "cpu"


def test_invalid_input_and_non_terminal(tmp_path: Path, capsys) -> None:
    code = main(["tui", str(tmp_path / "missing.json"), "--snapshot"])
    captured = capsys.readouterr()
    assert code == 2
    assert captured.err.startswith("melos tui:")
    job = _write_job(tmp_path)
    code = main(["tui", str(job), "--out-dir", str(tmp_path / "out")])
    captured = capsys.readouterr()
    assert code == 2
    assert "interactive terminal" in captured.err


def test_missing_textual_message(tmp_path: Path, capsys, monkeypatch) -> None:
    job = _write_job(tmp_path)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
    for key in list(sys.modules):
        if key == "textual" or key.startswith("textual."):
            monkeypatch.delitem(sys.modules, key, raising=False)
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "textual" or name.startswith("textual."):
            raise ImportError("missing")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    code = main(["tui", str(job)])
    captured = capsys.readouterr()
    assert code == 2
    assert captured.err.strip() == (
        'melos tui requires the optional Textual dependency. Install it from the Melos checkout with: python -m pip install -e ".[tui]"'
    )


def test_handler_launches_dashboard(tmp_path: Path, monkeypatch) -> None:
    job = _write_job(tmp_path)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
    seen = {}

    def fake_run(config):
        seen.update(config)
        return 0

    monkeypatch.setattr("melos.tui.run_app", fake_run)
    code = main(["tui", str(job), "--out-dir", str(tmp_path / "out"), "--device", "cpu", "--max-attempts", "2"])
    assert code == 0
    assert seen["device"] == "cpu"
    assert seen["max_attempts"] == 2
    assert Path(seen["input"]).is_absolute()
    assert Path(seen["out_dir"]).is_absolute()
