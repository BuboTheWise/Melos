"""Read-only environment preflight (melos doctor).

Reports Python, ffmpeg/ffprobe, installed audio/ML packages, engine pin and
checkpoint verification status, memory, offline flags, and Ollama reachability
without ever emitting hostnames, usernames, or local home paths.
"""

from __future__ import annotations

import importlib.util
import os
import platform
import shutil
import sys
from pathlib import Path
from typing import Any

import shutil as shutil_mod
import subprocess

from melos.bootstrap import default_install_dir, get_engine_checkout_status
from melos.provenance import hardware_fingerprint
from melos.vram import list_loaded_ollama_models



def _has_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def run_doctor(install_dir: str | Path | None = None) -> dict[str, Any]:
    """Run read-only preflight checks and return a clean JSON-serializable report."""
    ffmpeg = shutil.which("ffmpeg") is not None
    ffprobe = shutil.which("ffprobe") is not None

    modules = {
        "numpy": _has_module("numpy"),
        "scipy": _has_module("scipy"),
        "librosa": _has_module("librosa"),
        "soundfile": _has_module("soundfile"),
        "faster_whisper": _has_module("faster_whisper"),
        "audio_separator": _has_module("audio_separator"),
        "torch": _has_module("torch"),
        "transformers": _has_module("transformers"),
    }

    ollama_reachable, loaded_models = list_loaded_ollama_models()
    offline_env = {
        "HF_HUB_OFFLINE": os.environ.get("HF_HUB_OFFLINE", ""),
        "TRANSFORMERS_OFFLINE": os.environ.get("TRANSFORMERS_OFFLINE", ""),
    }

    engine_status = get_engine_checkout_status(install_dir=install_dir)
    root = Path(install_dir) if install_dir is not None else default_install_dir()
    disk = shutil_mod.disk_usage(str(root) if root.exists() else Path.cwd())
    free_disk_gb = round(disk.free / (1024 ** 3), 2)

    # Check that the installed engine directory exists and contains checkpoints
    # Engine must be present AND have verified checkpoints to pass
    engine_dir_exists = engine_status.get("engine_present", False)
    checkpoints_verified = engine_status.get("checkpoints_ok", False)
    has_installed_engine = engine_dir_exists and checkpoints_verified

    vram = _free_vram()
    checks = [
        {
            "name": "ffmpeg",
            "ok": bool(ffmpeg and ffprobe),
            "detail": "ffmpeg and ffprobe found" if ffmpeg and ffprobe else "ffmpeg or ffprobe missing",
            "hint": "Install ffmpeg and ffprobe, then rerun `melos doctor`.",
        },
        {
            "name": "free_vram",
            "ok": vram.get("free_gb") is None or float(vram["free_gb"]) >= 2.0,
            "detail": vram.get("detail"),
            "hint": "Unload GPU models with `ollama stop <model>` or wait for the current render to finish.",
        },
        {
            "name": "ollama_models",
            "ok": True,
            "detail": ", ".join(loaded_models) if loaded_models else "none loaded",
            "hint": "Unload with `ollama stop <model>` or let Melos send keep_alive: 0 before a heavy pass.",
            "unload_command": "ollama stop <model>" if loaded_models else None,
        },
        {
            "name": "backend_model_files",
            "ok": bool(engine_status.get("pins_policy_ok") and has_installed_engine),
            "detail": (
                f"engine_dir={engine_dir_exists} "
                f"checkpoints_ok={checkpoints_verified} "
                f"pins_policy_ok={engine_status.get('pins_policy_ok')}"
            ),
            "hint": "Run `melos bootstrap --cuda|--rocm|--cpu` to install pinned engine and checkpoint files.",
        },
        {
            "name": "free_disk",
            "ok": free_disk_gb >= 2.0,
            "detail": f"{free_disk_gb} GiB free",
            "hint": "Free disk space or run `melos clean` (dry-run) to prune failed takes and temp files.",
        },
    ]

    # The overall ok is FAIL if:
    # - ffmpeg/ffprobe missing, OR
    # - required Python modules missing, OR
    # - installed engine directory is missing, OR
    # - checkpoints are not verified/matching pins, OR
    # - pins_policy has validation errors
    # Note: ollama reachability and vram/disk checks don't gate the overall ok
    return {
        "ok": bool(
            ffmpeg
            and ffprobe
            and modules["numpy"]
            and modules["torch"]
            and modules["transformers"]
            and engine_status.get("engine_present")
            and engine_status.get("checkpoints_ok")
            and engine_status.get("pins_policy_ok")
        ),
        "python": platform.python_version(),
        "executable_name": os.path.basename(sys.executable),
        "tools": {"ffmpeg": ffmpeg, "ffprobe": ffprobe},
        "modules": modules,
        "engine_pin": engine_status,
        "hardware": hardware_fingerprint(),
        "offline_env": offline_env,
        "ollama": {
            "reachable": ollama_reachable,
            "loaded_models": loaded_models,
            "unload_command": "ollama stop <model>",
        },
        "vram": vram,
        "disk": {"free_gb": free_disk_gb, "path": "install_or_cwd"},
        "checks": checks,
        "next_command": "melos where --json",
    }


def _free_vram() -> dict[str, Any]:
    for cmd, parser in (
        (["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], "mib"),
        (["rocm-smi", "--showmeminfo", "vram"], "rocm"),
    ):
        if shutil.which(cmd[0]) is None:
            continue
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=5, check=False)
        except (OSError, subprocess.TimeoutExpired):
            continue
        if proc.returncode != 0:
            continue
        if parser == "mib":
            try:
                free_mib = float(proc.stdout.strip().splitlines()[0])
                free_gb = round(free_mib / 1024.0, 2)
                return {"free_gb": free_gb, "detail": f"{free_gb} GiB free", "source": "nvidia-smi"}
            except (ValueError, IndexError):
                continue
        return {"free_gb": None, "detail": proc.stdout.strip()[:200] or "rocm-smi reported", "source": "rocm-smi"}
    return {"free_gb": None, "detail": "no GPU memory query tool found", "source": None}


def format_doctor_report(report: dict[str, Any]) -> str:
    lines = ["Step 1/2  Core preflight", f"  {'PASS' if report.get('ok') else 'FAIL'}  python={report.get('python')}"]
    lines.append("Step 2/2  GPU, models, disk")
    checks = report.get("checks") or []
    lines.append(f"  {'PASS' if all(c.get('ok') for c in checks) else 'FAIL'}  {len(checks)} check(s)")
    lines.append("")
    lines.append(f"{'Check':<22} {'Result':<6} Detail")
    lines.append(f"{'-' * 22} {'-' * 6} {'-' * 40}")
    for check in checks:
        lines.append(f"{check['name']:<22} {'PASS' if check.get('ok') else 'FAIL':<6} {check.get('detail')}")
        if not check.get("ok") and check.get("hint"):
            lines.append(f"  hint: {check['hint']}")
        if check.get("unload_command") and (report.get("ollama") or {}).get("loaded_models"):
            lines.append(f"  unload: {check['unload_command']}")
    lines.append("")
    lines.append(f"Result  {'PASS' if report.get('ok') else 'FAIL'}")
    lines.append(f"next: {report.get('next_command')}")
    return "\n".join(lines) + "\n"
