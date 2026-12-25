"""Non-blocking local async job queue for the Hermes Melos plugin (FR-12).

Persists job state as JSON under ~/.hermes/melos-jobs/ so Hermes chat stays
responsive during long renders. When a render completes within wait_seconds it
returns the full result with MEDIA: <path> lines; otherwise it returns job_id
immediately for polling via music_job / music_jobs / music_cancel.
"""

from __future__ import annotations

import json
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable

DEFAULT_JOBS_DIR = Path.home() / ".hermes" / "melos-jobs"
DEFAULT_WAIT_SECONDS = 120
MAX_WAIT_SECONDS = 600

JobExecutor = Callable[[dict[str, Any], threading.Event], dict[str, Any]]


def format_media_lines(paths: list[str]) -> list[str]:
    """Format Hermes public MEDIA: <path> output lines."""
    return [f"MEDIA: {p}" for p in paths if p]


class MelosJobQueue:
    """Thread-backed persistent non-blocking render queue."""

    def __init__(
        self,
        jobs_dir: str | Path | None = None,
        executor: JobExecutor | None = None,
    ) -> None:
        self.jobs_dir = Path(jobs_dir) if jobs_dir is not None else DEFAULT_JOBS_DIR
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self._executor = executor
        self._lock = threading.Lock()
        self._cancel_events: dict[str, threading.Event] = {}
        self._done_events: dict[str, threading.Event] = {}

    def _job_file(self, job_id: str) -> Path:
        safe = "".join(c for c in job_id if c.isalnum() or c in "-_")
        return self.jobs_dir / f"{safe}.json"

    def _save(self, record: dict[str, Any]) -> None:
        p = self._job_file(record["job_id"])
        p.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")

    def _load(self, job_id: str) -> dict[str, Any] | None:
        p = self._job_file(job_id)
        if not p.exists():
            return None
        return json.loads(p.read_text(encoding="utf-8"))

    def submit(
        self,
        request: dict[str, Any],
        *,
        wait_seconds: float = DEFAULT_WAIT_SECONDS,
        executor: JobExecutor | None = None,
    ) -> dict[str, Any]:
        """Queue a render job and optionally wait up to wait_seconds."""
        exec_fn = executor or self._executor
        if exec_fn is None:
            raise ValueError("No executor configured for MelosJobQueue")

        clamped_wait = max(0.0, min(float(wait_seconds), float(MAX_WAIT_SECONDS)))
        job_id = f"melos-{uuid.uuid4().hex[:10]}"
        cancel_ev = threading.Event()
        done_ev = threading.Event()
        now = time.time()

        record: dict[str, Any] = {
            "job_id": job_id,
            "status": "queued",
            "created_at": now,
            "updated_at": now,
            "request": request,
            "result": None,
            "media_lines": [],
            "error": None,
        }
        with self._lock:
            self._cancel_events[job_id] = cancel_ev
            self._done_events[job_id] = done_ev
            self._save(record)

        def _worker() -> None:
            with self._lock:
                cur = self._load(job_id) or record
                if cancel_ev.is_set():
                    cur["status"] = "cancelled"
                    cur["updated_at"] = time.time()
                    self._save(cur)
                    done_ev.set()
                    return
                cur["status"] = "running"
                cur["updated_at"] = time.time()
                self._save(cur)

            try:
                res = exec_fn(request, cancel_ev)
                with self._lock:
                    cur = self._load(job_id) or record
                    if cancel_ev.is_set():
                        cur["status"] = "cancelled"
                    else:
                        cur["status"] = "completed" if res.get("ok", True) else "failed"
                        cur["result"] = res
                        media_paths = list(res.get("media_paths") or [])
                        if not media_paths and res.get("master_wav"):
                            media_paths.append(str(res["master_wav"]))
                        cur["media_lines"] = format_media_lines(media_paths)
                        if not res.get("ok", True):
                            cur["error"] = str(res.get("error") or "render failed")
                    cur["updated_at"] = time.time()
                    self._save(cur)
            except Exception as exc:  # noqa: BLE001
                with self._lock:
                    cur = self._load(job_id) or record
                    cur["status"] = "cancelled" if cancel_ev.is_set() else "failed"
                    cur["error"] = f"{type(exc).__name__}: {exc}"
                    cur["updated_at"] = time.time()
                    self._save(cur)
            finally:
                done_ev.set()

        t = threading.Thread(target=_worker, name=f"melos-job-{job_id}", daemon=True)
        t.start()

        finished = done_ev.wait(timeout=clamped_wait)
        latest = self.get_job(job_id) or record
        latest["waited_finished"] = finished
        return latest

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            return self._load(job_id)

    def list_jobs(self, *, status: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            rows: list[dict[str, Any]] = []
            for f in sorted(self.jobs_dir.glob("*.json")):
                try:
                    rec = json.loads(f.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    continue
                if status is None or rec.get("status") == status:
                    rows.append(rec)
            rows.sort(key=lambda r: float(r.get("created_at", 0.0)), reverse=True)
            return rows

    def cancel_job(self, job_id: str) -> dict[str, Any]:
        with self._lock:
            rec = self._load(job_id)
            if rec is None:
                return {"ok": False, "job_id": job_id, "error": "job not found"}
            if rec.get("status") in {"completed", "failed", "cancelled"}:
                return {"ok": True, "job_id": job_id, "status": rec["status"], "already_terminal": True}
            ev = self._cancel_events.get(job_id)
            if ev is not None:
                ev.set()
            rec["status"] = "cancelled"
            rec["updated_at"] = time.time()
            self._save(rec)
            return {"ok": True, "job_id": job_id, "status": "cancelled"}
