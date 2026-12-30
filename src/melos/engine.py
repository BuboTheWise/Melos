"""Pluggable ACE-Step 1.5 engine adapter (never vendored, LIC-5).

Invokes an externally bootstrapped ACE-Step 1.5 installation for text2music,
cover, and repaint tasks, or accepts an injected callable backend for offline
unit testing and custom worker bridges.
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from melos.audio_io import ffprobe_duration
from melos.bootstrap import default_install_dir, load_pins
from melos.schema import VALID_MODES

MAX_RECOMMENDED_REF_S = 30.0


@dataclass
class EngineRequest:
    """Single deterministic ACE-Step 1.5 render request."""

    mode: str
    caption: str
    lyrics: str
    seed: int
    out_wav: Path
    part_id: str = "main"
    duration_s: float | None = None
    bpm: float | None = None
    keyscale: str | None = None
    src_audio: Path | None = None
    reference_audio: Path | None = None
    audio_cover_strength: float | None = None
    inference_steps: int | None = None
    shift: float | None = None
    repainting_start: float | None = None
    repainting_end: float | None = None
    device: str = "auto"


@dataclass
class EngineResult:
    """Output of a single ACE-Step 1.5 render pass."""

    out_wav: Path
    engine_name: str = "ace-step-1.5"
    engine_commit: str | None = None
    device: str = "cpu"
    warnings: list[str] = field(default_factory=list)


class EngineBackend(Protocol):
    """Protocol implemented by ACE-Step 1.5 adapters and test mocks."""

    def render(self, request: EngineRequest) -> EngineResult: ...


def resolve_engine_backend(install_dir: str | Path | None = None) -> EngineBackend:
    """Return the mock tone backend when MELOS_ENGINE=mock, else ACE-Step."""
    from melos.mock_engine import MockToneBackend, mock_engine_enabled

    if mock_engine_enabled():
        return MockToneBackend()
    return SubprocessAceStepBackend(install_dir=install_dir)


def resolve_device(device: str = "auto") -> str:
    """Resolve 'auto' to cuda, rocm, xpu, or cpu without failing if torch is absent."""
    if device != "auto":
        return device
    if importlib.util.find_spec("torch") is None:
        return "cpu"
    import torch  # type: ignore[import-not-found]

    if torch.cuda.is_available():
        if getattr(torch.version, "hip", None):
            return "rocm"
        return "cuda"
    xpu = getattr(torch, "xpu", None)
    if xpu is not None and xpu.is_available():
        return "xpu"
    return "cpu"


def check_reference_audio_warnings(reference_audio: Path | None) -> list[str]:
    """Warn if reference_audio exceeds the recommended 30s clean-slice window."""
    if reference_audio is None or not reference_audio.is_file():
        return []
    try:
        dur = ffprobe_duration(reference_audio)
    except Exception:
        return []
    if dur > MAX_RECOMMENDED_REF_S:
        return [
            f"reference_audio '{reference_audio.name}' is {dur:.1f}s (> {MAX_RECOMMENDED_REF_S:.0f}s); "
            "trim to a clean <=30s slice for tighter timbre transfer."
        ]
    return []


class SubprocessAceStepBackend:
    """Invokes an externally bootstrapped ACE-Step 1.5 checkout via subprocess (ENG-3).

    Runs <install_dir>/ace-step-1.5/.venv/bin/python to invoke acestep_runner.py,
    which maps EngineRequest fields to the real AceStep API's GenerationParams/GenerationConfig.
    """

    def __init__(
        self,
        install_dir: str | Path | None = None,
        *,
        python_executable: str | None = None,
    ) -> None:
        self.install_dir = (
            Path(install_dir) if install_dir is not None else default_install_dir()
        )
        self.python_executable = python_executable or sys.executable
        pins = load_pins()
        self.engine_name = str(pins["engine"]["name"])
        self.engine_commit = str(pins["engine"]["commit"])

    def _find_engine_dir(self) -> Path:
        env_dir = os.environ.get("MELOS_ACESTEP_DIR")
        if env_dir:
            p = Path(env_dir).expanduser()
            if p.is_dir():
                return p
        cand = self.install_dir / "ace-step-1.5"
        if cand.is_dir():
            return cand
        raise RuntimeError(
            "ACE-Step 1.5 installation not found. Run 'melos bootstrap --cuda|--rocm|--xpu|--cpu' "
            "or set MELOS_ACESTEP_DIR."
        )

    def render(self, request: EngineRequest) -> EngineResult:
        if request.mode not in VALID_MODES:
            raise ValueError(f"Unsupported render mode '{request.mode}'")

        warnings = check_reference_audio_warnings(request.reference_audio)
        eng_dir = self._find_engine_dir()
        device = resolve_device(request.device)
        request.out_wav.parent.mkdir(parents=True, exist_ok=True)

        payload: dict[str, Any] = {
            "task_type": request.mode,
            "caption": request.caption,
            "lyrics": request.lyrics,
            "seed": request.seed,
            "output_path": str(request.out_wav),
        }
        if request.duration_s is not None:
            payload["audio_duration"] = request.duration_s
        if request.bpm is not None:
            payload["bpm"] = request.bpm
        if request.keyscale is not None:
            payload["keyscale"] = request.keyscale
        if request.src_audio is not None:
            payload["src_audio"] = str(request.src_audio)
        if request.reference_audio is not None:
            payload["reference_audio"] = str(request.reference_audio)
        if request.audio_cover_strength is not None:
            payload["audio_cover_strength"] = request.audio_cover_strength
        if request.inference_steps is not None:
            payload["inference_steps"] = request.inference_steps
        if request.shift is not None:
            payload["shift"] = request.shift
        if request.repainting_start is not None:
            payload["repainting_start"] = request.repainting_start
        if request.repainting_end is not None:
            payload["repainting_end"] = request.repainting_end

        # Use the ACE-Step 1.5 Python runner that imports from acestep.* modules
        # and invokes AceStepHandler.generate_music() (ENG-3)
        runner_path = self.install_dir / "ace-step-1.5" / ".venv" / "bin" / "python"

        if not runner_path.exists():
            # Fallback: try the engine venv from env var or default install dir
            runner_path = eng_dir / ".venv" / "bin" / "python"

        request_json = request.out_wav.with_suffix(".engine_req.json")
        request_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

        cmd = [str(runner_path), "-m", "melos.acestep_runner", "--request", str(request_json)]
        env = dict(os.environ)
        env.setdefault("MELOS_ACESTEP_DIR", str(eng_dir))  # Pass install dir to runner for AceStepHandler init
        env.setdefault("HF_HUB_OFFLINE", "1")
        subprocess.run(cmd, cwd=str(eng_dir), env=env, check=True)
        request_json.unlink(missing_ok=True)

        if not request.out_wav.is_file():
            raise RuntimeError(
                f"ACE-Step 1.5 exited 0 but did not write expected output '{request.out_wav.name}'"
            )

        return EngineResult(
            out_wav=request.out_wav,
            engine_name=self.engine_name,
            engine_commit=self.engine_commit,
            device=device,
            warnings=warnings,
        )
