"""Hermes Agent tool entrypoints for the Melos plugin.

Exposes all 8 required tools declared in plugin.yaml:
  music_render, music_validate, music_doctor, music_library,
  music_status, music_job, music_jobs, music_cancel
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any, Callable

from melos.doctor import run_doctor
from melos.provenance import verify_manifest
from melos.runner import run_job
from melos.schema import validate_job

from hermes_plugin.queue import DEFAULT_WAIT_SECONDS, MelosJobQueue, format_media_lines
from hermes_plugin.worker_bridge import WorkerBridge


def build_music_card_payload(
    *,
    audio_path: str,
    title: str,
    version: str = "v1",
    mode: str = "text2music",
    seed: int | None = None,
    qa_status: str = "pass",
    duration_s: float | None = None,
    bpm: float | None = None,
    keyscale: str | None = None,
    provenance_sha256: str | None = None,
    lyrics_sidecar: str | None = None,
    instrumental: bool = False,
) -> dict[str, Any]:
    """Build a Hermes Desktop tool-media Music Card payload (FR-10, FR-11)."""
    return {
        "type": "tool-media",
        "renderer": "melos-music-card",
        "audio_path": audio_path,
        "media_lines": format_media_lines([audio_path]),
        "title": title,
        "version": version,
        "mode": mode,
        "seed": seed,
        "qa_status": qa_status,
        "duration_s": duration_s,
        "bpm": bpm,
        "keyscale": keyscale,
        "provenance_sha256": provenance_sha256,
        "lyrics_sidecar": None if instrumental else lyrics_sidecar,
        "instrumental": instrumental,
    }


def _default_local_executor(
    request: dict[str, Any],
    cancel_ev: threading.Event,
    bridge: WorkerBridge | None = None,
) -> dict[str, Any]:
    if cancel_ev.is_set():
        return {"ok": False, "error": "cancelled"}

    # Try optional LAN GPU worker bridge first; silently fall back to local
    if bridge is not None:
        remote_res = bridge.dispatch_render(request)
        if remote_res is not None:
            return remote_res

    job_path = request["job_path"]
    out_dir = request.get("out_dir") or str(Path(job_path).with_suffix("")) + "_out"
    res = run_job(
        job_path,
        out_dir=out_dir,
        device=str(request.get("device", "auto")),
        unload_ollama=bool(request.get("unload_ollama", True)),
    )
    res.setdefault("executed_on", "local")
    res.setdefault("remote", False)
    if res.get("master_wav"):
        res.setdefault("media_paths", [str(res["master_wav"])])
    return res


def music_render(
    job_path: str,
    *,
    out_dir: str | None = None,
    device: str = "auto",
    unload_ollama: bool = True,
    wait_seconds: float = DEFAULT_WAIT_SECONDS,
    queue: MelosJobQueue | None = None,
    bridge: WorkerBridge | None = None,
    executor: Callable[[dict[str, Any], threading.Event], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Queue a Melos render; return MEDIA: lines if done within wait_seconds, else job_id."""
    q = queue or MelosJobQueue()
    wb = bridge or WorkerBridge()
    req = {
        "job_path": str(job_path),
        "out_dir": out_dir,
        "device": device,
        "unload_ollama": unload_ollama,
    }
    exec_fn = executor or (lambda r, ev: _default_local_executor(r, ev, wb))
    rec = q.submit(req, wait_seconds=wait_seconds, executor=exec_fn)

    payload: dict[str, Any] = {
        "ok": rec.get("status") != "failed",
        "job_id": rec["job_id"],
        "status": rec["status"],
        "media_lines": list(rec.get("media_lines") or []),
    }
    if rec.get("status") == "completed" and isinstance(rec.get("result"), dict):
        r = rec["result"]
        payload["executed_on"] = r.get("executed_on", "local")
        payload["remote"] = bool(r.get("remote", False))
        media_paths = list(r.get("media_paths") or [])
        if media_paths:
            payload["tool_media"] = build_music_card_payload(
                audio_path=media_paths[0],
                title=str(r.get("track") or Path(job_path).stem),
                version=str(r.get("version") or "v1"),
                mode=str(r.get("mode") or "text2music"),
                qa_status=str((r.get("qa") or {}).get("status", "pass")),
                provenance_sha256=r.get("manifest_sha256"),
                lyrics_sidecar=r.get("lyrics_sidecar"),
                instrumental=bool(r.get("instrumental", False)),
            )
    elif rec.get("error"):
        payload["error"] = rec["error"]
    return payload


def music_validate(job_path: str) -> dict[str, Any]:
    """Validate and dry-run a melos-job/1 file."""
    p = Path(job_path)
    data = json.loads(p.read_text(encoding="utf-8"))
    errors = validate_job(data)
    return {"ok": len(errors) == 0, "job": p.name, "errors": errors}


def music_doctor(install_dir: str | None = None) -> dict[str, Any]:
    """Run Melos preflight checks."""
    return run_doctor(install_dir=install_dir)


def music_library(library_dir: str | Path) -> dict[str, Any]:
    """Read-only index of local renders with QA metadata and provenance status (FR-11)."""
    root = Path(library_dir)
    if not root.exists():
        return {"ok": True, "count": 0, "items": []}

    items: list[dict[str, Any]] = []
    for manifest_path in sorted(root.rglob("manifest.json")):
        try:
            mdata = json.loads(manifest_path.read_text(encoding="utf-8"))
            vrep = verify_manifest(manifest_path, base_dir=manifest_path.parent)
        except (OSError, json.JSONDecodeError):
            continue
        outputs = mdata.get("outputs") or {}
        audio_rel = next((k for k in outputs if k.endswith((".wav", ".mp3", ".flac"))), None)
        items.append(
            {
                "track": mdata.get("track") or (mdata.get("job") or {}).get("track") or manifest_path.parent.name,
                "version": mdata.get("render") or (mdata.get("job") or {}).get("version") or "",
                "audio_file": str(manifest_path.parent / audio_rel) if audio_rel else None,
                "manifest_file": str(manifest_path),
                "provenance_ok": bool(vrep.get("ok", False)),
                "qa_status": (mdata.get("qa") or {}).get("status", "unknown"),
                "job_hash": mdata.get("job_sha256") or mdata.get("job_hash"),
            }
        )
    return {"ok": True, "count": len(items), "items": items}


def music_status(
    *,
    queue: MelosJobQueue | None = None,
    bridge: WorkerBridge | None = None,
) -> dict[str, Any]:
    """Report local backend, queue depth, and configured remote worker status."""
    q = queue or MelosJobQueue()
    wb = bridge or WorkerBridge()
    doc = run_doctor()
    jobs = q.list_jobs()
    active = [j for j in jobs if j.get("status") in {"queued", "running"}]
    return {
        "ok": True,
        "local_backend": doc.get("backend", "cpu"),
        "queue_depth": len(active),
        "total_jobs": len(jobs),
        "workers": wb.status(),
    }


def music_job(job_id: str, *, queue: MelosJobQueue | None = None) -> dict[str, Any]:
    """Inspect a single queued/running/completed render job."""
    q = queue or MelosJobQueue()
    rec = q.get_job(job_id)
    if rec is None:
        return {"ok": False, "job_id": job_id, "error": "job not found"}
    return {"ok": True, **rec}


def music_jobs(*, status: str | None = None, queue: MelosJobQueue | None = None) -> dict[str, Any]:
    """List render jobs in the local queue."""
    q = queue or MelosJobQueue()
    rows = q.list_jobs(status=status)
    return {"ok": True, "count": len(rows), "jobs": rows}


def music_cancel(job_id: str, *, queue: MelosJobQueue | None = None) -> dict[str, Any]:
    """Cancel a queued or running render job."""
    q = queue or MelosJobQueue()
    return q.cancel_job(job_id)


def register_tools() -> dict[str, Callable[..., dict[str, Any]]]:
    """Hermes plugin entrypoint returning the 8 declared tool callables."""
    return {
        "music_render": music_render,
        "music_validate": music_validate,
        "music_doctor": music_doctor,
        "music_library": music_library,
        "music_status": music_status,
        "music_job": music_job,
        "music_jobs": music_jobs,
        "music_cancel": music_cancel,
    }
