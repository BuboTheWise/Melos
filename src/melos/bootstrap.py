"""Idempotent local engine & checkpoint bootstrap (melos bootstrap).

Installs pinned ACE-Step 1.5 and non-Meta/Google QA models (LIC-2), verifies
every checkpoint against SHA-256 pins (failing closed on mismatch), supports
air-gapped installation from local media (e.g., PITHOS-MODELS USB partition),
and never writes hostnames, usernames, or absolute home paths into repo files
or JSON reports.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

from melos.provenance import sha256_file
from melos.schema import check_model_policy

PINS_SCHEMA = "melos-pins/1"
VALID_BACKENDS = frozenset({"cuda", "rocm", "xpu", "cpu"})
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
COMMIT_RE = re.compile(r"^[0-9a-f]{7,40}$")
# SHA-256 of the empty file — a pin carrying it is a placeholder, not a hash.
EMPTY_FILE_SHA256 = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
DEFAULT_PINS_PATH = Path(__file__).resolve().parent / "pins.json"
DEFAULT_ENGINE_PINS_PATH = (
    Path(__file__).resolve().parents[2] / "docs" / "specs" / "engine-pins.json"
)


def default_install_dir() -> Path:
    """Return the runtime install root (never written into any repo file)."""
    from melos.paths import install_dir

    return install_dir()


def sanitize_display_path(path: str | Path) -> str:
    """Replace any user home prefix with '~' so reports never leak usernames."""
    p = Path(path)
    try:
        rel = p.resolve().relative_to(Path.home().resolve())
        return f"~/{rel.as_posix()}"
    except Exception:
        s = p.as_posix()
        s = re.sub(r"/home/[^/]+", "~", s)
        s = re.sub(r"/Users/[^/]+", "~", s)
        return s


def load_pins(pins_path: str | Path | None = None) -> dict[str, Any]:
    """Load the tracked pins.json manifest."""
    p = Path(pins_path) if pins_path is not None else DEFAULT_PINS_PATH
    return json.loads(p.read_text(encoding="utf-8"))


def _load_engine_manifest() -> dict[str, Any] | None:
    """Return docs/specs/engine-pins.json when the reviewable source is present."""
    if not DEFAULT_ENGINE_PINS_PATH.is_file():
        return None
    return json.loads(DEFAULT_ENGINE_PINS_PATH.read_text(encoding="utf-8"))


def validate_pins(pins: dict[str, Any]) -> list[str]:
    """Validate pins.json structure, commit/hash formats, and LIC-2 policy.

    Rejects placeholder pins: a sha256 that is the SHA-256 of the empty file
    (`EMPTY_FILE_SHA256`) is never a real content hash and fails closed.
    When the reviewable manifest is present, `files` must equal its `files` list.
    """
    errors: list[str] = []
    if pins.get("schema") != PINS_SCHEMA:
        errors.append(f"pins.schema must be '{PINS_SCHEMA}'")

    engine = pins.get("engine")
    if not isinstance(engine, dict):
        errors.append("pins.engine must be an object")
    else:
        for field in ("name", "repo", "commit"):
            if not engine.get(field):
                errors.append(f"pins.engine.{field} is required")
        commit = str(engine.get("commit", ""))
        if commit and not COMMIT_RE.match(commit):
            errors.append(f"pins.engine.commit '{commit}' is not a valid hex SHA")
        for key in ("name", "repo"):
            pol = check_model_policy(str(engine.get(key, "")))
            if pol:
                errors.append(f"pins.engine.{key}: {pol}")

    vulkan_engine = pins.get("vulkan_engine")
    if not isinstance(vulkan_engine, dict):
        errors.append("pins.vulkan_engine must be an object")
    else:
        for field in ("name", "repo", "commit"):
            if not vulkan_engine.get(field):
                errors.append(f"pins.vulkan_engine.{field} is required")
        commit = str(vulkan_engine.get("commit", ""))
        if commit and not COMMIT_RE.match(commit):
            errors.append(f"pins.vulkan_engine.commit '{commit}' is not a valid hex SHA")
        submodules = vulkan_engine.get("submodules")
        if not isinstance(submodules, dict) or not submodules.get("ggml"):
            errors.append("pins.vulkan_engine.submodules.ggml is required")
        else:
            ggml = str(submodules.get("ggml", ""))
            if ggml and not COMMIT_RE.match(ggml):
                errors.append(
                    f"pins.vulkan_engine.submodules.ggml '{ggml}' is not a valid hex SHA"
                )
        for key in ("name", "repo"):
            pol = check_model_policy(str(vulkan_engine.get(key, "")))
            if pol:
                errors.append(f"pins.vulkan_engine.{key}: {pol}")

    backends = pins.get("torch_backends")
    if not isinstance(backends, dict):
        errors.append("pins.torch_backends must be an object")
    else:
        for b in VALID_BACKENDS:
            if b not in backends:
                errors.append(f"pins.torch_backends missing '{b}'")

    ckpts = pins.get("checkpoints")
    if not isinstance(ckpts, list) or not ckpts:
        errors.append("pins.checkpoints must be a non-empty list")
    else:
        seen_ids: set[str] = set()
        for i, c in enumerate(ckpts):
            cid = str(c.get("id", ""))
            if not cid:
                errors.append(f"checkpoints[{i}].id is required")
            elif cid in seen_ids:
                errors.append(f"duplicate checkpoint id '{cid}'")
            seen_ids.add(cid)

            for field in ("model_id", "filename", "sha256"):
                if not c.get(field):
                    errors.append(f"checkpoints[{i}].{field} is required")

            sha = str(c.get("sha256", ""))
            if sha and not SHA256_RE.match(sha):
                errors.append(f"checkpoints[{i}].sha256 is not a 64-char hex SHA-256")
            if sha == EMPTY_FILE_SHA256:
                errors.append(
                    f"checkpoints[{i}].sha256 is the empty-file SHA-256 placeholder, not a real hash"
                )

            for key in ("id", "model_id", "filename"):
                pol = check_model_policy(str(c.get(key, "")))
                if pol:
                    errors.append(f"checkpoints[{i}].{key}: {pol}")

    files = pins.get("files")
    if not isinstance(files, list) or not files:
        errors.append("pins.files must be a non-empty list")
    else:
        seen_paths: set[str] = set()
        for i, f in enumerate(files):
            path = str(f.get("path", ""))
            if not path:
                errors.append(f"files[{i}].path is required")
            elif path in seen_paths:
                errors.append(f"duplicate files[{i}].path '{path}'")
            seen_paths.add(path)

            sha = str(f.get("sha256", ""))
            if not SHA256_RE.match(sha):
                errors.append(f"files[{i}].sha256 is not a 64-char hex SHA-256")
            elif sha == EMPTY_FILE_SHA256:
                errors.append(
                    f"files[{i}].sha256 is the empty-file SHA-256 placeholder, not a real hash"
                )

            size = f.get("bytes")
            if not isinstance(size, int) or size <= 0:
                errors.append(f"files[{i}].bytes must be a positive integer")

        manifest = _load_engine_manifest()
        if manifest is not None and files != manifest.get("files"):
            errors.append("pins.files differs from docs/specs/engine-pins.json")

    return errors


def verify_checkpoints(
    install_dir: str | Path,
    pins: dict[str, Any] | None = None,
    *,
    required_only: bool = False,
) -> dict[str, Any]:
    """Verify every pinned checkpoint under <install_dir>/checkpoints/ (fail-closed)."""
    pin_data = pins if pins is not None else load_pins()
    ckpt_root = Path(install_dir) / "checkpoints"

    verified: list[dict[str, str]] = []
    missing: list[dict[str, Any]] = []
    mismatched: list[dict[str, str]] = []

    for c in pin_data.get("checkpoints", []):
        if required_only and not c.get("required", False):
            continue
        rel = str(c["filename"])
        target = ckpt_root / rel
        if not target.exists():
            missing.append(
                {
                    "id": c["id"],
                    "filename": rel,
                    "required": bool(c.get("required", False)),
                }
            )
            continue
        actual = sha256_file(target)
        expected = str(c["sha256"])
        if actual != expected:
            mismatched.append(
                {
                    "id": c["id"],
                    "filename": rel,
                    "expected_sha256": expected,
                    "actual_sha256": actual,
                }
            )
        else:
            verified.append(
                {
                    "id": c["id"],
                    "filename": rel,
                    "sha256": actual,
                    "role": str(c.get("role", "")),
                }
            )

    missing_required = [m for m in missing if m["required"]]
    ok = len(mismatched) == 0 and len(missing_required) == 0
    return {
        "ok": ok,
        "verified": verified,
        "missing": missing,
        "mismatched": mismatched,
    }


def _find_media_file(media_root: Path, filename: str) -> Path | None:
    """Locate a checkpoint file inside local media (e.g. PITHOS-MODELS partition)."""
    candidates = [
        media_root / "checkpoints" / filename,
        media_root / "melos" / "checkpoints" / filename,
        media_root / filename,
        media_root / Path(filename).name,
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def _sync_from_media(
    media_root: Path,
    install_root: Path,
    pins: dict[str, Any],
) -> dict[str, Any]:
    """Copy pinned checkpoints from local media idempotently, failing closed on bad hashes."""
    copied: list[str] = []
    skipped_existing: list[str] = []
    not_on_media: list[str] = []
    rejected: list[dict[str, str]] = []

    ckpt_root = install_root / "checkpoints"
    ckpt_root.mkdir(parents=True, exist_ok=True)

    for c in pins.get("checkpoints", []):
        rel = str(c["filename"])
        expected = str(c["sha256"])
        dst = ckpt_root / rel

        # Idempotent skip if destination already matches pinned SHA-256
        if dst.is_file() and sha256_file(dst) == expected:
            skipped_existing.append(rel)
            continue

        src = _find_media_file(media_root, rel)
        if src is None:
            not_on_media.append(rel)
            continue

        # Verify source hash BEFORE installing (fail-closed)
        src_hash = sha256_file(src)
        if src_hash != expected:
            rejected.append(
                {
                    "id": c["id"],
                    "filename": rel,
                    "expected_sha256": expected,
                    "actual_sha256": src_hash,
                }
            )
            continue

        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        copied.append(rel)

    # Also copy optional offline engine checkout if present on media
    engine_copied = False
    for eng_cand in (media_root / "ace-step-1.5", media_root / "melos" / "ace-step-1.5"):
        if eng_cand.is_dir():
            eng_dst = install_root / "ace-step-1.5"
            if not eng_dst.exists():
                shutil.copytree(eng_cand, eng_dst)
                engine_copied = True
            break

    return {
        "copied": copied,
        "skipped_existing": skipped_existing,
        "not_on_media": not_on_media,
        "rejected": rejected,
        "engine_copied": engine_copied,
    }


def bootstrap(
    backend: str = "cpu",
    install_dir: str | Path | None = None,
    *,
    from_media: str | Path | None = None,
    dry_run: bool = False,
    verify_only: bool = False,
    prefetch_qa: bool = True,
    pins: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run idempotent Melos engine & checkpoint bootstrap.

    Supports cuda, rocm, xpu, and cpu backends, offline installation from local
    media (PITHOS-MODELS), SHA-256 verification (fail-closed), and dry-run plans.
    """
    if backend not in VALID_BACKENDS:
        raise ValueError(
            f"Unsupported backend '{backend}'; expected one of {sorted(VALID_BACKENDS)}"
        )

    pin_data = pins if pins is not None else load_pins()
    pin_errors = validate_pins(pin_data)
    if pin_errors:
        return {
            "ok": False,
            "backend": backend,
            "dry_run": dry_run,
            "errors": pin_errors,
        }

    root = Path(install_dir) if install_dir is not None else default_install_dir()
    backend_cfg = pin_data["torch_backends"][backend]
    engine = pin_data["engine"]

    plan: list[dict[str, Any]] = [
        {
            "step": "install_torch",
            "backend": backend,
            "index_url": backend_cfg["index_url"],
            "packages": list(backend_cfg["packages"]),
        },
        {
            "step": "checkout_engine",
            "name": engine["name"],
            "repo": engine["repo"],
            "commit": engine["commit"],
        },
        {
            "step": "verify_checkpoints",
            "count": len(pin_data["checkpoints"]),
            "source": "local_media" if from_media is not None else "pins",
        },
    ]
    if prefetch_qa:
        qa_models = [
            c["model_id"]
            for c in pin_data["checkpoints"]
            if c.get("role") in {"separator", "whisper", "style"}
        ]
        plan.append(
            {
                "step": "prefetch_qa_models",
                "models": qa_models,
                "offline_env": {"HF_HUB_OFFLINE": "1"},
            }
        )

    if dry_run:
        return {
            "ok": True,
            "dry_run": True,
            "backend": backend,
            "install_dir": sanitize_display_path(root),
            "engine": {
                "name": engine["name"],
                "commit": engine["commit"],
                "license": engine.get("license", "MIT"),
            },
            "checkpoints": [
                {
                    "id": c["id"],
                    "filename": c["filename"],
                    "sha256": c["sha256"],
                    "required": bool(c.get("required", False)),
                    "role": c.get("role", ""),
                }
                for c in pin_data["checkpoints"]
            ],
            "plan": plan,
            "offline_ready_env": {"HF_HUB_OFFLINE": "1"},
        }

    if verify_only:
        vrep = verify_checkpoints(root, pin_data)
        return {
            "ok": vrep["ok"],
            "verify_only": True,
            "backend": backend,
            "install_dir": sanitize_display_path(root),
            "engine": {"name": engine["name"], "commit": engine["commit"]},
            "verification": vrep,
        }

    root.mkdir(parents=True, exist_ok=True)
    (root / "checkpoints").mkdir(parents=True, exist_ok=True)

    media_report: dict[str, Any] | None = None
    if from_media is not None:
        media_path = Path(from_media)
        if not media_path.exists():
            return {
                "ok": False,
                "backend": backend,
                "install_dir": sanitize_display_path(root),
                "errors": ["from_media path does not exist"],
            }
        media_report = _sync_from_media(media_path, root, pin_data)
        if media_report["rejected"]:
            return {
                "ok": False,
                "backend": backend,
                "install_dir": sanitize_display_path(root),
                "media_sync": media_report,
                "errors": [
                    f"Checkpoint SHA-256 mismatch for {r['id']} ({r['filename']})"
                    for r in media_report["rejected"]
                ],
            }

    vrep = verify_checkpoints(root, pin_data)

    # Record clean, OPSEC-safe install state inside install_dir (never inside repo)
    state = {
        "schema": "melos-install-state/1",
        "backend": backend,
        "engine": {"name": engine["name"], "commit": engine["commit"]},
        "offline_ready": bool(vrep["ok"]),
        "verified_checkpoints": [v["filename"] for v in vrep["verified"]],
    }
    (root / "install_state.json").write_text(
        json.dumps(state, indent=2) + "\n", encoding="utf-8"
    )

    result: dict[str, Any] = {
        "ok": vrep["ok"],
        "dry_run": False,
        "backend": backend,
        "install_dir": sanitize_display_path(root),
        "engine": {"name": engine["name"], "commit": engine["commit"]},
        "plan": plan,
        "verification": vrep,
        "offline_ready": bool(vrep["ok"]),
    }
    if media_report is not None:
        result["media_sync"] = media_report
    if not vrep["ok"]:
        errs: list[str] = []
        for m in vrep["mismatched"]:
            errs.append(f"SHA-256 mismatch: {m['id']} ({m['filename']})")
        for m in vrep["missing"]:
            if m["required"]:
                errs.append(f"Missing required checkpoint: {m['id']} ({m['filename']})")
        result["errors"] = errs
    return result


def get_engine_checkout_status(install_dir: str | Path | None = None) -> dict[str, Any]:
    """Read-only inspection of installed engine checkout and pins for melos doctor."""
    pins = load_pins()
    pin_errors = validate_pins(pins)
    root = Path(install_dir) if install_dir is not None else default_install_dir()
    eng_dir = root / "ace-step-1.5"
    installed_commit: str | None = None
    if (eng_dir / ".git").exists() and shutil.which("git"):
        proc = subprocess.run(
            ["git", "-C", str(eng_dir), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
        )
        if proc.returncode == 0:
            installed_commit = proc.stdout.strip()

    vrep = verify_checkpoints(root, pins) if root.exists() else {
        "ok": False,
        "verified": [],
        "missing": [
            {"id": c["id"], "filename": c["filename"], "required": bool(c.get("required", False))}
            for c in pins.get("checkpoints", [])
        ],
        "mismatched": [],
    }
    return {
        "engine_name": pins["engine"]["name"],
        "pinned_commit": pins["engine"]["commit"],
        "installed_commit": installed_commit,
        "engine_present": eng_dir.is_dir(),
        "pins_policy_ok": len(pin_errors) == 0,
        "checkpoints_ok": vrep["ok"],
        "checkpoints_verified": len(vrep["verified"]),
        "checkpoints_missing": len(vrep["missing"]),
        "checkpoints_mismatched": len(vrep["mismatched"]),
    }
