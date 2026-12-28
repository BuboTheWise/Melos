"""Headless command builder and disconnect-safe job controller for the TUI."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from melos.provenance import atomic_write_json
from melos.ui_manifest import load_state, previous_output_exists
from melos.ui_state import EventReader, apply_event

JOB_NAME = ".tui-job.json"
LOG_NAME = ".tui-job.log"


def _project_dir(config: dict[str, Any]) -> Path:
    return Path(config["input"]).resolve().parent


def _events_path(config: dict[str, Any], step: str) -> Path:
    return _project_dir(config) / ".melos" / "ui" / f"{step}.events.jsonl"


def job_path(config: dict[str, Any]) -> Path:
    return Path(config["out_dir"]).resolve() / JOB_NAME


def _pid_alive(pid: int, start_time: str | None = None) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    stat = Path(f"/proc/{pid}/stat")
    if not stat.exists():
        return True
    try:
        text = stat.read_text(encoding="utf-8")
        state = text.split(")")[-1].split()[0]
        if state == "Z":
            return False
        if start_time is not None:
            current = text.split(")")[-1].split()[19]
            if str(current) != str(start_time):
                return False
    except (OSError, IndexError):
        return True
    return True


def _proc_start_time(pid: int) -> str | None:
    try:
        text = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
        return text.split(")")[-1].split()[19]
    except (OSError, IndexError):
        return None


def _read_job(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return doc if isinstance(doc, dict) else None


def _produce_common(config: dict[str, Any], state: dict[str, Any]) -> list[str]:
    options = state.get("options") or {}
    argv = [
        str(Path(config["input"]).resolve()),
        "--out-dir",
        str(Path(config["out_dir"]).resolve()),
        "--device",
        str(options.get("device") or config.get("device") or "auto"),
        "--max-attempts",
        str(int(config.get("max_attempts") or 3)),
    ]
    if options.get("critic"):
        argv.append("--critic")
    if options.get("no_separate"):
        argv.append("--no-separate")
    if options.get("allow_best_effort"):
        argv.append("--allow-best-effort")
    return argv


def build_command(
    config: dict[str, Any],
    state: dict[str, Any],
    action: str,
    item_ids: list[str] | None = None,
) -> list[str]:
    step = str(state.get("active_step") or "produce")
    argv = [sys.executable, "-m", "melos"]
    events = _events_path(config, step if step in {"validate", "produce", "verify"} else "produce")

    if action == "reroll":
        if step != "produce":
            raise ValueError("Select Step 2 to re-roll this track.")
        ids = [str(x) for x in (item_ids or [])]
        known = [str(item["id"]) for item in state.get("items") or []]
        unknown = [item_id for item_id in ids if item_id not in known]
        if unknown:
            raise ValueError("Unknown take id: " + ", ".join(unknown))
        argv.extend(["produce", *_produce_common(config, state), "--reroll"])
        argv.extend(["--progress-jsonl", str(events)])
        return argv

    if action != "start":
        raise ValueError(f"unknown action: {action}")

    if step == "validate":
        argv.extend(["validate", str(Path(config["input"]).resolve()), "--json"])
        argv.extend(["--progress-jsonl", str(_events_path(config, "validate"))])
        return argv

    if step == "produce":
        argv.extend(["produce", *_produce_common(config, state)])
        if previous_output_exists(config["out_dir"]):
            argv.append("--resume")
        argv.extend(["--progress-jsonl", str(_events_path(config, "produce"))])
        return argv

    if step == "verify":
        manifest = Path(config["out_dir"]).resolve() / "manifest.json"
        if not manifest.is_file():
            raise ValueError("No manifest exists; start Step 2 first.")
        argv.extend(["verify", str(manifest), "--json"])
        argv.extend(["--progress-jsonl", str(_events_path(config, "verify"))])
        return argv

    raise ValueError(f"cannot start step {step}")


class Controller:
    def __init__(self, config: dict[str, Any]) -> None:
        self.config = dict(config)
        self.state = load_state(
            config["input"],
            config["out_dir"],
            device=str(config.get("device") or "auto"),
        )
        self.logs: deque[str] = deque(maxlen=1000)
        self.running = False
        self.attached = False
        self.proc: subprocess.Popen[Any] | None = None
        self.reader: EventReader | None = None
        self._log_offset = 0
        self._log_pending = ""
        self._descendants: dict[int, str] = {}
        self._started = 0.0
        self._finished_run: dict[str, Any] | None = None
        self._verify_status: str | None = None
        self._step = self.state.get("active_step")
        self._cancel_requested = False
        self.job: dict[str, Any] | None = None
        self.reattach()

    def worker_status(self) -> dict[str, Any]:
        job = self.job or _read_job(job_path(self.config)) or {}
        pid = int(job.get("pid") or 0)
        alive = _pid_alive(pid, job.get("start_time")) if pid else False
        return {
            "pid": pid or None,
            "alive": alive,
            "idle": not alive,
            "detached": bool(alive and self.proc is None),
        }

    def reattach(self) -> bool:
        path = job_path(self.config)
        job = _read_job(path)
        if not job:
            return False
        pid = int(job.get("pid") or 0)
        if not _pid_alive(pid, job.get("start_time")):
            self._mark_stale_job(path, job)
            return False
        self.job = job
        self.running = True
        self.attached = True
        events = Path(str(job.get("events_path") or ""))
        self.reader = EventReader(events) if events else None
        log_path = Path(str(job.get("log_path") or ""))
        if log_path.is_file():
            try:
                text = log_path.read_text(encoding="utf-8", errors="replace")
                for line in text.splitlines()[-1000:]:
                    self.logs.append(line)
                self._log_offset = log_path.stat().st_size
            except OSError:
                self._log_offset = 0
        self._started = time.monotonic()
        step = None
        command = job.get("command") or []
        if isinstance(command, list):
            for token in command:
                if token in {"validate", "produce", "qa-loop", "verify"}:
                    step = "produce" if token == "qa-loop" else str(token)
                    break
        if step:
            self._step = step
            self.state["active_step"] = step
            self.state["run"]["status"] = "running"
            self.state["run"]["step"] = step
        return True

    def _mark_stale_job(self, path: Path, job: dict[str, Any]) -> None:
        stale = dict(job)
        stale["alive"] = False
        stale["stale"] = True
        try:
            atomic_write_json(path, stale)
        except OSError:
            pass
        self.job = None
        self.running = False
        self.attached = False
        self.proc = None
        try:
            self.refresh()
        except Exception:  # noqa: BLE001
            pass

    def select_step(self, step: str) -> None:
        if self.running:
            raise ValueError("A command is already running.")
        previous_options = dict(self.state.get("options") or {})
        self.state = load_state(
            self.config["input"],
            self.config["out_dir"],
            step=step,
            device=str(previous_options.get("device") or self.config.get("device") or "auto"),
        )
        self.state["options"].update({k: previous_options[k] for k in previous_options})
        if self._verify_status and step == "verify":
            for entry in self.state.get("steps") or []:
                if entry.get("id") == "verify":
                    entry["status"] = self._verify_status
        self._step = step

    def refresh(self) -> None:
        if self.running:
            return
        previous_options = dict(self.state.get("options") or {})
        active = self.state.get("active_step") or "produce"
        self.state = load_state(
            self.config["input"],
            self.config["out_dir"],
            step=active,
            device=str(previous_options.get("device") or self.config.get("device") or "auto"),
        )
        self.state["options"].update({k: previous_options[k] for k in previous_options})
        if self._finished_run is not None:
            self.state["run"] = dict(self._finished_run)
        if self._verify_status:
            for entry in self.state.get("steps") or []:
                if entry.get("id") == "verify":
                    entry["status"] = self._verify_status

    def start(self, action: str, item_ids: list[str] | None = None) -> None:
        if self.running:
            raise ValueError("A command is already running.")
        argv = build_command(self.config, self.state, action, item_ids)
        event_step = str(self.state.get("active_step") or "produce")
        events = _events_path(self.config, event_step)
        if events.exists():
            events.unlink()
        events.parent.mkdir(parents=True, exist_ok=True)
        out_dir = Path(self.config["out_dir"]).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        log_path = out_dir / LOG_NAME
        log_path.write_text("", encoding="utf-8")
        log_handle = log_path.open("ab")
        popen_kwargs: dict[str, Any] = {
            "shell": False,
            "stdin": subprocess.DEVNULL,
            "stdout": log_handle,
            "stderr": subprocess.STDOUT,
            "env": {**os.environ, "PYTHONUNBUFFERED": "1"},
        }
        if os.name == "posix":
            popen_kwargs["start_new_session"] = True
        launch = list(argv)
        systemd = _systemd_scope_prefix()
        if systemd:
            launch = systemd + launch
        self.proc = subprocess.Popen(launch, **popen_kwargs)
        log_handle.close()
        start_time = _proc_start_time(self.proc.pid)
        self.job = {
            "pid": self.proc.pid,
            "command": argv,
            "started_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "log_path": str(log_path),
            "events_path": str(events),
            "start_time": start_time,
        }
        atomic_write_json(job_path(self.config), self.job)
        self.reader = EventReader(events)
        self.running = True
        self.attached = True
        self._cancel_requested = False
        self._log_offset = 0
        self._log_pending = ""
        self._started = time.monotonic()
        self._finished_run = None
        self._step = event_step
        if event_step == "produce":
            self._verify_status = None
        self.logs.clear()
        self.state["run"]["status"] = "running"
        self.state["run"]["step"] = event_step

    def _drain_log_file(self) -> None:
        job = self.job or {}
        log_path = Path(str(job.get("log_path") or ""))
        if not log_path.is_file():
            return
        try:
            with log_path.open("rb") as handle:
                handle.seek(self._log_offset)
                chunk = handle.read()
                self._log_offset = handle.tell()
        except OSError:
            return
        if not chunk:
            return
        text = chunk.decode("utf-8", errors="replace")
        data = self._log_pending + text
        parts = data.replace("\r", "\n").split("\n")
        self._log_pending = parts.pop()
        for line in parts:
            if line:
                self.logs.append(line)

    def _record_descendants(self) -> None:
        pid = None
        if self.proc is not None:
            pid = self.proc.pid
        elif self.job:
            pid = int(self.job.get("pid") or 0)
        if not pid:
            return
        found = _linux_descendants(pid)
        self._descendants.update(found)

    def poll(self) -> None:
        if not self.running:
            return
        self._record_descendants()
        self._drain_log_file()
        if self.reader is not None:
            for event in self.reader.poll():
                apply_event(self.state, event)
        if self.state.get("run"):
            started = self.job.get("started_at") if self.job else None
            if started:
                try:
                    t0 = datetime.strptime(started, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
                    self.state["run"]["elapsed_s"] = max(
                        0, int((datetime.now(timezone.utc) - t0).total_seconds())
                    )
                except ValueError:
                    self.state["run"]["elapsed_s"] = max(0, int(time.monotonic() - self._started))
        alive = False
        exit_code = None
        if self.proc is not None:
            exit_code = self.proc.poll()
            alive = exit_code is None
        elif self.job:
            alive = _pid_alive(int(self.job.get("pid") or 0), self.job.get("start_time"))
        if alive:
            return
        self._finalize(exit_code)

    def _finalize(self, exit_code: int | None) -> None:
        self._drain_log_file()
        if self.reader is not None:
            for event in self.reader.poll():
                apply_event(self.state, event)
        if self.proc is not None:
            try:
                self.proc.wait(timeout=1)
            except Exception:  # noqa: BLE001
                pass
            if exit_code is None:
                exit_code = self.proc.returncode
        self._kill_leftover_descendants()
        finished = dict(self.state.get("run") or {})
        if finished.get("status") == "running":
            finished["exit_code"] = 0 if exit_code == 0 else (exit_code if exit_code is not None else 1)
            finished["status"] = "passed" if finished["exit_code"] == 0 else "failed"
            finished["cancelled"] = bool(self._cancel_requested)
        self._finished_run = finished
        previous_running = [
            item["id"] for item in self.state.get("items") or [] if item.get("status") == "running"
        ]
        self.running = False
        self.attached = False
        self.proc = None
        try:
            self.refresh()
        except Exception:  # noqa: BLE001
            pass
        self.state["run"] = finished
        if self._cancel_requested:
            for item in self.state.get("items") or []:
                if item["id"] in previous_running and item.get("status") not in {"passed", "reused"}:
                    item["status"] = "failed"
                    item["error"] = "cancelled"
        step = self._step
        if step:
            for entry in self.state.get("steps") or []:
                if entry.get("id") == step:
                    entry["status"] = finished.get("status") or entry.get("status")
            if step == "verify":
                self._verify_status = str(finished.get("status") or "failed")
        job_file = job_path(self.config)
        if job_file.exists() and not self._cancel_requested:
            try:
                job = _read_job(job_file) or {}
                job["alive"] = False
                job["exit_code"] = finished.get("exit_code")
                atomic_write_json(job_file, job)
            except OSError:
                pass

    def cancel(self) -> None:
        if not self.running:
            return
        self._cancel_requested = True
        self._record_descendants()
        pid = self.proc.pid if self.proc is not None else int((self.job or {}).get("pid") or 0)
        if pid:
            _stop_tree(pid, self._descendants, self.proc)
        self.poll()
        if self.running:
            self._finalize(1)
        job_file = job_path(self.config)
        try:
            if job_file.exists():
                job_file.unlink()
        except OSError:
            pass

    def detach(self) -> None:
        """Leave the worker running and drop UI handles."""
        self.proc = None
        self.attached = False

    def close(self) -> None:
        # Disconnect-safe: closing the UI detaches instead of killing the job.
        self.detach()

    def _kill_leftover_descendants(self) -> None:
        _kill_leftover_descendants_impl(self._descendants)


def _systemd_scope_prefix() -> list[str] | None:
    if os.name != "posix":
        return None
    from shutil import which

    if not which("systemd-run"):
        return None
    try:
        proc = subprocess.run(
            ["systemd-run", "--user", "--scope", "--quiet", "true"],
            check=False,
            capture_output=True,
            timeout=2,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if proc.returncode != 0:
        return None
    return ["systemd-run", "--user", "--scope", "--quiet", "--"]


def _linux_descendants(root: int) -> dict[int, str]:
    found: dict[int, str] = {}
    proc = Path("/proc")
    if not proc.is_dir():
        return found
    children: dict[int, list[int]] = {}
    starts: dict[int, str] = {}
    for entry in proc.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            text = (entry / "stat").read_text(encoding="utf-8")
            after = text.split(")")[-1].split()
            ppid = int(after[1])
            start = after[19]
            pid = int(entry.name)
        except (OSError, IndexError, ValueError):
            continue
        children.setdefault(ppid, []).append(pid)
        starts[pid] = start
    stack = [root]
    seen = {root}
    while stack:
        current = stack.pop()
        for child in children.get(current, []):
            if child in seen:
                continue
            seen.add(child)
            found[child] = starts.get(child, "")
            stack.append(child)
    return found


def _stop_tree(pid: int, descendants: dict[int, str], proc: subprocess.Popen[Any] | None) -> None:
    def _signal(target: int, sig: int) -> None:
        try:
            os.kill(target, sig)
        except (ProcessLookupError, PermissionError, OSError):
            pass

    _signal(pid, signal.SIGINT)
    deadline = time.time() + 5
    while time.time() < deadline:
        if proc is not None and proc.poll() is not None:
            break
        if proc is None and not _pid_alive(pid):
            break
        time.sleep(0.1)
    extra = _linux_descendants(pid)
    descendants.update(extra)
    try:
        os.killpg(pid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError, OSError):
        _signal(pid, signal.SIGTERM)
    for child, start in list(descendants.items()):
        if _pid_alive(child, start or None):
            _signal(child, signal.SIGTERM)
    time.sleep(2)
    try:
        os.killpg(pid, getattr(signal, "SIGKILL", signal.SIGTERM))
    except (ProcessLookupError, PermissionError, OSError):
        _signal(pid, getattr(signal, "SIGKILL", signal.SIGTERM))
    for child, start in list(descendants.items()):
        if _pid_alive(child, start or None):
            _signal(child, getattr(signal, "SIGKILL", signal.SIGTERM))
    if proc is not None:
        try:
            proc.wait(timeout=1)
        except Exception:  # noqa: BLE001
            pass


def _kill_leftover_descendants_impl(descendants: dict[int, str]) -> None:
    for child, start in list(descendants.items()):
        if _pid_alive(child, start or None):
            try:
                os.kill(child, signal.SIGTERM)
            except (ProcessLookupError, PermissionError, OSError):
                pass
    time.sleep(0.2)
    for child, start in list(descendants.items()):
        if _pid_alive(child, start or None):
            try:
                os.kill(child, getattr(signal, "SIGKILL", signal.SIGTERM))
            except (ProcessLookupError, PermissionError, OSError):
                pass
