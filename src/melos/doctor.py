"""Read-only environment preflight (melos doctor).

Reports Python, ffmpeg/ffprobe, installed audio/ML packages, memory, offline
flags, and Ollama reachability without ever emitting hostnames, usernames, or
local home paths.
"""

from __future__ import annotations

import importlib.util
import os
import platform
import shutil
import sys
from typing import Any

from melos.provenance import hardware_fingerprint
from melos.vram import list_loaded_ollama_models


def _has_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def run_doctor() -> dict[str, Any]:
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

    ollama_reachable, loaded_models = list_loaded_ollama_models(timeout=1.5)
    core_ready = modules["numpy"] and ffmpeg and ffprobe

    return {
        "ok": core_ready,
        "python": platform.python_version(),
        "python_ok": sys.version_info >= (3, 10),
        "tools": {
            "ffmpeg": ffmpeg,
            "ffprobe": ffprobe,
        },
        "modules": modules,
        "offline": {
            "hf_hub_offline": os.environ.get("HF_HUB_OFFLINE", "0") == "1",
        },
        "ollama_vram_handoff": {
            "reachable": ollama_reachable,
            "loaded_models": loaded_models,
        },
        "hardware": hardware_fingerprint(),
    }
