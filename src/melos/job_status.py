"""Report running or detached Melos jobs for humans and agents."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from melos.human_command import fish_command
from melos.paths import resolve_where
from melos.ui_controller import JOB_NAME, LOG_NAME, _pid_alive
from melos.ui_manifest import load_state

SCHEMA = "melos-status/1"


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _last_log_line(path: Path) -> str | None:
    if not path.is_file():
        return None
    try:
        lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    except OSError:
        return None
    for line in reversed(lines):
        if line.strip():
            return line.strip()
    return None


def _candidate_out_dirs() -> list[Path]:
    found: list[Path] = []
    where = resolve_where(write=False)
    roots = [Path.cwd()]
    for root in where.get("project_roots") or []:
        roots.append(Path(root))
    if where.get("tracks_dir"):
        roots.append(Path(str(where["tracks_dir"])))
    seen: set[Path] = set()
    for root in roots:
        if not root.is_dir():
            continue
        for job_file in root.rglob(JOB_NAME):
            out = job_file.parent.resolve()
            if out not in seen:
                seen.add(out)
                found.append(out)
        for log_file in root.rglob(".melos-job.log"):
            out = log_file.parent.resolve()
            if out not in seen:
                seen.add(out)
                found.append(out)
    return found


def collect_status() -> dict[str, Any]:
    jobs: list[dict[str, Any]] = []
    for out_dir in _candidate_out_dirs():
        job_file = out_dir / JOB_NAME
        rec = _read_json(job_file) or {}
        pid = int(rec.get("pid") or 0)
        alive = _pid_alive(pid, rec.get("start_time")) if pid else False
        log_path = Path(str(rec.get("log_path") or (out_dir / LOG_NAME)))
        job_path = None
        command = rec.get("command")
        if isinstance(command, list) and command:
            for token in command:
                if str(token).endswith("job.json"):
                    job_path = Path(str(token))
                    break
        if job_path is None:
            guess = out_dir.parent / "job.json"
            if guess.is_file():
                job_path = guess
        state = None
        if job_path and job_path.is_file():
            try:
                state = load_state(job_path, out_dir)
            except Exception:
                state = None
        progress = None
        eta = None
        step = None
        take = None
        track = None
        if isinstance(state, dict):
            track = state.get("track") or state.get("title")
            step = state.get("active_step")
            progress = state.get("progress")
            eta = state.get("eta_s") or state.get("eta")
            items = state.get("items") or []
            running = [it for it in items if isinstance(it, dict) and it.get("status") == "running"]
            if running:
                take = running[0].get("id")
        reattach = None
        stop = None
        if job_path:
            reattach = fish_command(["tui", str(job_path), "--out-dir", str(out_dir)])
        if pid:
            stop = f"kill {pid}"
        jobs.append(
            {
                "out_dir": str(out_dir),
                "track": track,
                "step": step,
                "take": take,
                "progress": progress,
                "eta_s": eta,
                "pid": pid or None,
                "alive": alive,
                "last_log_line": _last_log_line(log_path),
                "reattach_command": reattach,
                "stop_command": stop,
            }
        )
    running = [j for j in jobs if j.get("alive")]
    return {
        "schema": SCHEMA,
        "ok": True,
        "jobs": jobs,
        "running": len(running),
        "next_command": (running[0].get("reattach_command") if running else fish_command(["where", "--json"])),
        "steps": [
            {"step": 1, "title": "Find job records", "ok": True, "detail": f"{len(jobs)} job dir(s)"},
            {"step": 2, "title": "Check worker PIDs", "ok": True, "detail": f"{len(running)} alive"},
        ],
    }


def format_status_report(report: dict[str, Any]) -> str:
    lines = []
    steps = report.get("steps") or []
    total = len(steps) or 1
    for step in steps:
        lines.append(f"Step {step['step']}/{total}  {step['title']}")
        lines.append(f"  {'PASS' if step['ok'] else 'FAIL'}  {step['detail']}")
    lines.append("")
    lines.append(f"{'Track':<20} {'Result':<6} Detail")
    lines.append(f"{'-' * 20} {'-' * 6} {'-' * 40}")
    if not report.get("jobs"):
        lines.append(f"{'(none)':<20} {'PASS':<6} no running or detached jobs")
    for job in report.get("jobs") or []:
        status = "PASS" if job.get("alive") else "FAIL"
        detail = (
            f"pid={job.get('pid')} alive={job.get('alive')} step={job.get('step')} "
            f"take={job.get('take')} log={job.get('last_log_line')}"
        )
        lines.append(f"{str(job.get('track') or job.get('out_dir')):<20} {status:<6} {detail}")
        if job.get("reattach_command"):
            lines.append(f"  reattach: {job['reattach_command']}")
        if job.get("stop_command"):
            lines.append(f"  stop: {job['stop_command']}")
    lines.append("")
    lines.append(f"Result  PASS  running={report.get('running')}")
    lines.append(f"next: {report.get('next_command')}")
    return "\n".join(lines) + "\n"
