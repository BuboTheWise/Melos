"""Verifiable provenance manifests (melos-provenance/1) with strict OPSEC hygiene.

Never writes hostnames, usernames, local home paths, or private IPs.
Exported audio is unwatermarked by default (watermark: "none").
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from melos.schema import PROVENANCE_SCHEMA


def sha256_file(path: str | Path) -> str:
    """Compute hex SHA-256 of a file in streaming chunks."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    """Compute hex SHA-256 of a UTF-8 string."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _safe_relpath(path: Path, base: Path | None) -> str:
    if base is not None:
        try:
            return path.resolve().relative_to(base.resolve()).as_posix()
        except ValueError:
            pass
    return path.name


def hardware_fingerprint(backend: str | None = None, node_class: str | None = None) -> dict[str, Any]:
    """Return a sanitized, OPSEC-clean hardware summary (never hostname/username/IP)."""
    ram_gb: float | None = None
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    ram_gb = round(kb / (1024 * 1024), 1)
                    break
    except OSError:
        pass

    return {
        "os": platform.system().lower(),
        "arch": platform.machine().lower(),
        "python": platform.python_version(),
        "cpu_cores": os.cpu_count() or 1,
        "ram_gb": ram_gb,
        "backend": backend or "cpu",
        "node_class": node_class,
    }


def build_manifest(
    *,
    track: str,
    render: str,
    outputs: list[str | Path],
    base_dir: str | Path | None = None,
    job_path: str | Path | None = None,
    caption: str | None = None,
    lyrics: str | None = None,
    seeds: list[int] | None = None,
    engine_name: str = "ace-step-1.5",
    engine_commit: str | None = None,
    checkpoint_hashes: dict[str, str] | None = None,
    qa_path: str | Path | None = None,
    qa_status: str | None = None,
    backend: str = "cpu",
    node_class: str | None = None,
) -> dict[str, Any]:
    """Build a melos-provenance/1 manifest dict."""
    base = Path(base_dir).resolve() if base_dir is not None else None
    out_entries: dict[str, dict[str, Any]] = {}
    for out in outputs:
        p = Path(out)
        key = _safe_relpath(p, base)
        out_entries[key] = {
            "sha256": sha256_file(p),
            "bytes": p.stat().st_size,
        }

    qa_block: dict[str, Any] = {"status": qa_status}
    if qa_path is not None:
        qp = Path(qa_path)
        qa_block["results_file"] = _safe_relpath(qp, base)
        qa_block["results_sha256"] = sha256_file(qp)

    manifest: dict[str, Any] = {
        "schema": PROVENANCE_SCHEMA,
        "track": track,
        "render": render,
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "watermark": "none",
        "job_sha256": sha256_file(job_path) if job_path is not None else None,
        "caption_sha256": sha256_text(caption) if caption is not None else None,
        "lyrics_sha256": sha256_text(lyrics) if lyrics is not None else None,
        "seeds": list(seeds or []),
        "engine": {
            "name": engine_name,
            "commit": engine_commit,
            "checkpoints": dict(checkpoint_hashes or {}),
        },
        "qa": qa_block,
        "outputs": out_entries,
        "hardware": hardware_fingerprint(backend=backend, node_class=node_class),
    }
    return manifest


def atomic_write_bytes(path: str | Path, data: bytes) -> Path:
    """Write bytes via temp file + fsync + rename so a power cut cannot tear the target."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")
    with tmp.open("wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, target)
    try:
        dir_fd = os.open(str(target.parent), os.O_RDONLY)
    except OSError:
        return target
    try:
        os.fsync(dir_fd)
    except OSError:
        pass
    finally:
        os.close(dir_fd)
    return target


def atomic_write_text(path: str | Path, text: str) -> Path:
    return atomic_write_bytes(path, text.encode("utf-8"))


def atomic_write_json(path: str | Path, payload: Any) -> Path:
    return atomic_write_text(path, json.dumps(payload, indent=2, default=str) + "\n")


def write_manifest(manifest: dict[str, Any], out_path: str | Path) -> Path:
    """Write a provenance manifest JSON file atomically."""
    return atomic_write_json(out_path, manifest)


def verify_manifest(
    manifest_path: str | Path,
    base_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Re-hash all outputs (and QA artifact if present) listed in a manifest."""
    mp = Path(manifest_path).resolve()
    data = json.loads(mp.read_text(encoding="utf-8"))
    root = Path(base_dir).resolve() if base_dir is not None else mp.parent

    checked: dict[str, dict[str, Any]] = {}
    missing: list[str] = []
    mismatched: list[str] = []

    def _check_one(rel_key: str, expected_sha: str | None) -> None:
        target = root / rel_key
        if not target.exists():
            missing.append(rel_key)
            checked[rel_key] = {"expected": expected_sha, "actual": None, "ok": False}
            return
        actual = sha256_file(target)
        ok = actual == expected_sha
        if not ok:
            mismatched.append(rel_key)
        checked[rel_key] = {"expected": expected_sha, "actual": actual, "ok": ok}

    for rel_key, meta in (data.get("outputs") or {}).items():
        _check_one(rel_key, meta.get("sha256"))

    qa = data.get("qa") or {}
    if qa.get("results_file") and qa.get("results_sha256"):
        _check_one(qa["results_file"], qa["results_sha256"])

    overall_ok = (not missing) and (not mismatched) and bool(checked)
    return {
        "schema": data.get("schema"),
        "ok": overall_ok,
        "checked": checked,
        "missing": missing,
        "mismatched": mismatched,
    }
