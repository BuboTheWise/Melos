"""Tests for the self-contained native Hermes Agent plugin (Issue #6)."""

from __future__ import annotations

import ast
import json
import sys
import time
from pathlib import Path

from melos.audio_io import write_wav
from melos.provenance import build_manifest, write_manifest
from melos.schema import JOB_SCHEMA

from hermes_plugin.manifest import (
    PLUGIN_DIR,
    REQUIRED_TOOLS,
    load_plugin_manifest,
    validate_plugin_manifest,
)
from hermes_plugin.queue import MelosJobQueue
from hermes_plugin.tools import (
    music_cancel,
    music_job,
    music_jobs,
    music_library,
    music_render,
    music_status,
    music_validate,
    register_tools,
)
from hermes_plugin.worker_bridge import WorkerBridge, is_allowed_worker_url


def test_plugin_yaml_schema_and_required_tools() -> None:
    manifest = load_plugin_manifest()
    errors = validate_plugin_manifest(manifest)
    assert errors == [], f"manifest errors: {errors}"
    for tool in REQUIRED_TOOLS:
        assert tool in manifest["provides_tools"]
    registered = register_tools()
    assert set(REQUIRED_TOOLS).issubset(set(registered.keys()))


def test_async_queue_wait_timeout_poll_cancel_and_media_lines(tmp_path) -> None:
    q = MelosJobQueue(jobs_dir=tmp_path / "jobs")

    # Fast job finishes within wait_seconds and emits MEDIA: <path>
    audio_out = tmp_path / "fast_master.wav"
    audio_out.write_bytes(b"RIFFdemo")

    def fast_exec(req, cancel_ev):
        return {
            "ok": True,
            "track": "01-demo",
            "version": "v1",
            "mode": "text2music",
            "master_wav": str(audio_out),
            "media_paths": [str(audio_out)],
            "qa": {"status": "pass"},
            "executed_on": "local",
            "remote": False,
        }

    res_fast = music_render(
        str(tmp_path / "job.json"),
        wait_seconds=5.0,
        queue=q,
        executor=fast_exec,
    )
    assert res_fast["ok"] is True
    assert res_fast["status"] == "completed"
    assert res_fast["media_lines"] == [f"MEDIA: {audio_out}"]
    assert res_fast["tool_media"]["type"] == "tool-media"
    assert res_fast["tool_media"]["renderer"] == "melos-music-card"

    # Slow job returns job_id immediately after wait_seconds timeout, then can be polled & cancelled
    def slow_exec(req, cancel_ev):
        for _ in range(50):
            if cancel_ev.is_set():
                return {"ok": False, "error": "cancelled"}
            time.sleep(0.05)
        return {"ok": True, "media_paths": [str(audio_out)]}

    res_slow = music_render(
        str(tmp_path / "slow_job.json"),
        wait_seconds=0.05,
        queue=q,
        executor=slow_exec,
    )
    assert res_slow["job_id"].startswith("melos-")
    assert res_slow["status"] in {"queued", "running"}

    polled = music_job(res_slow["job_id"], queue=q)
    assert polled["ok"] is True
    assert polled["job_id"] == res_slow["job_id"]

    listed = music_jobs(queue=q)
    assert listed["ok"] is True
    assert listed["count"] >= 2

    cancelled = music_cancel(res_slow["job_id"], queue=q)
    assert cancelled["ok"] is True
    assert cancelled["status"] == "cancelled"


def test_worker_bridge_local_fallback_when_absent_or_unreachable(tmp_path) -> None:
    # Missing roster -> dispatch_render returns None (fallback to local)
    wb_missing = WorkerBridge(roster_path=tmp_path / "no-workers.json")
    assert wb_missing.dispatch_render({"job_path": "job.json"}) is None
    st = music_status(queue=MelosJobQueue(jobs_dir=tmp_path / "jobs"), bridge=wb_missing)
    assert st["ok"] is True
    assert st["workers"]["roster_present"] is False

    # Unreachable LAN worker -> returns None without raising
    def failing_post(url, payload, headers, timeout_s):
        raise OSError("network unreachable")

    wb_down = WorkerBridge(worker_url="http://127.0.0.1:9999", http_post=failing_post)
    assert wb_down.dispatch_render({"job_path": "job.json"}) is None

    # Public non-HTTPS URL rejected
    assert is_allowed_worker_url("http://example.com:8080") is False
    assert is_allowed_worker_url("https://example.com/melos") is True
    assert is_allowed_worker_url("http://127.0.0.1:8080") is True


def test_music_validate_and_library_and_desktop_ui_assets(tmp_path) -> None:
    import numpy as np

    job_path = tmp_path / "job.json"
    job = {
        "schema": JOB_SCHEMA,
        "job_id": "plg-001",
        "track": "01-plugin-demo",
        "version": "v1",
        "mode": "text2music",
        "caption": "warm acoustic guitar, steady pulse",
        "parts": [{"id": "main", "lyrics": "hello world"}],
        "seeds": [1],
    }
    job_path.write_text(json.dumps(job), encoding="utf-8")
    assert music_validate(str(job_path))["ok"] is True

    # Build a verified render in library_dir
    render_dir = tmp_path / "library" / "01-plugin-demo"
    render_dir.mkdir(parents=True)
    wav = render_dir / "master.wav"
    write_wav(wav, np.zeros(1600, dtype=np.float32), 16000)
    manifest = build_manifest(
        track="01-plugin-demo",
        render="v1",
        outputs=[wav],
        base_dir=render_dir,
        job_path=job_path,
        qa_status="pass",
    )
    write_manifest(manifest, render_dir / "manifest.json")
    lib = music_library(tmp_path / "library")
    assert lib["ok"] is True
    assert lib["count"] == 1
    assert lib["items"][0]["provenance_ok"] is True

    # Verify Desktop UI assets exist
    for rel in ("ui/manifest.json", "ui/music_card.js", "ui/library_tab.js", "ui/styles.css", "SKILL.md", ".skillignore"):
        assert (PLUGIN_DIR / rel).exists(), f"missing {rel}"


def test_hermes_plugin_zero_third_party_dependencies() -> None:
    """LIC-3: hermes_plugin/ must only import Python stdlib, melos, or hermes_plugin."""
    allowed_roots = set(sys.stdlib_module_names) | {"melos", "hermes_plugin", "yaml"}
    bad_imports: list[str] = []
    for py_file in PLUGIN_DIR.rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    if root not in allowed_roots:
                        bad_imports.append(f"{py_file.name}: {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                root = node.module.split(".")[0]
                if root not in allowed_roots:
                    bad_imports.append(f"{py_file.name}: {node.module}")
    assert bad_imports == [], f"Unexpected third-party imports: {bad_imports}"
