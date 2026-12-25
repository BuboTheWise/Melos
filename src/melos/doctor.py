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

from melos.bootstrap import get_engine_checkout_status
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

    return {
        "ok": bool(ffmpeg and ffprobe and modules["numpy"] and engine_status["pins_policy_ok"]),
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
        },
    }
