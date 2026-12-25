"""Automatic local LLM VRAM handoff for unified-memory APUs (~16 GB) and GPUs.

Before running heavy audio models (ACE-Step, stem separation, Whisper), Melos
unloads active Ollama models via keep_alive: 0 so small 16 GB systems never
OOM. When the audio pass finishes, Ollama reloads lazily on the next chat turn.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from contextlib import contextmanager
from typing import Any, Iterator

DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"


def _ollama_url(base_url: str | None = None) -> str:
    return (base_url or os.environ.get("OLLAMA_HOST") or DEFAULT_OLLAMA_URL).rstrip("/")


def list_loaded_ollama_models(
    base_url: str | None = None,
    timeout: float = 3.0,
) -> tuple[bool, list[str]]:
    """Query Ollama /api/ps and return (reachable, [model_names])."""
    url = f"{_ollama_url(base_url)}/api/ps"
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, OSError, ValueError):
        return False, []
    models = [
        str(m["name"])
        for m in payload.get("models", [])
        if isinstance(m, dict) and m.get("name")
    ]
    return True, models


def unload_ollama_models(
    base_url: str | None = None,
    models: list[str] | None = None,
    timeout: float = 5.0,
) -> dict[str, Any]:
    """Unload loaded Ollama models by sending keep_alive: 0 to /api/generate."""
    url_root = _ollama_url(base_url)
    if models is None:
        reachable, active = list_loaded_ollama_models(url_root, timeout=timeout)
        if not reachable:
            return {
                "reachable": False,
                "unloaded": [],
                "failed": [],
                "note": "Ollama endpoint not reachable; skipped VRAM handoff.",
            }
    else:
        reachable = True
        active = list(models)

    unloaded: list[str] = []
    failed: list[dict[str, str]] = []
    for name in active:
        body = json.dumps({"model": name, "keep_alive": 0}).encode("utf-8")
        req = urllib.request.Request(
            f"{url_root}/api/generate",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                resp.read()
            unloaded.append(name)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            failed.append({"model": name, "error": str(exc)})

    return {
        "reachable": reachable,
        "unloaded": unloaded,
        "failed": failed,
    }


@contextmanager
def vram_handoff(
    enabled: bool = True,
    base_url: str | None = None,
) -> Iterator[dict[str, Any]]:
    """Context manager that frees Ollama VRAM before an audio pass."""
    if enabled:
        report = unload_ollama_models(base_url=base_url)
    else:
        report = {"reachable": None, "unloaded": [], "failed": [], "skipped": True}
    yield report
