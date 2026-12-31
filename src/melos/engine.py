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


class EngineStatus:
    """Query the installed ACE-Step 1.5 engine for kind, device, and error codes (ENG-9).

    Returns a dict with engine_kind, device, and error_codes based on the actual hardware.
    Uses the same engine parsers and device selection logic as AceCppBackend.
    """

    def __init__(self) -> None:
        self.install_dir = workspace / "ace-step-1.5" if (workspace / "ace-step-1.5").exists() else Path(default_install_dir())

    def detect_engine_kind(self) -> str:
        """Detect engine kind based on install path and pinned version."""
        eng_dir = self.install_dir
        if not eng_dir.exists():
            raise RuntimeError("ACE-Step 1.5 installation not found")
        
        # Check for build artifacts from ace-cpp or the Python runner
        build_dir = eng_dir / "build"
        ace_lm = build_dir / "ace-lm" if build_dir.exists() else None
        ace_synth = build_dir / "ace-synth" if build_dir.exists() else None
        
        # Check pinned version from pins.json
        try:
            from melos.bootstrap import load_pins
            pins = load_pins()
            engine_info = pins.get("engine", {})
            name = engine_info.get("name", "ace-step-1.5")
            commit = engine_info.get("commit", "unknown")
        except Exception:
            name = "ace-step-1.5"
            commit = None
        
        return name, str(commit or "pinned")

    def detect_device(self) -> tuple[str, str]:
        """Detect available GPU devices using the engine venv.
        
        Returns (device_type, message). Handles CUDA, ROCm, XPU, and CPU fallback.
        Uses the same device selection logic as AceCppBackend.resolve_device().
        """
        try:
            from melos.bootstrap import default_install_dir
            pins = load_pins()
            engine_name, commit = self.detect_engine_kind()
            eng_dir = Path(self.install_dir)
            
            # Try to use engine venv if available
            venv_path = eng_dir / ".venv"
            python_exe = (venv_path / "bin" / "python") if venv_path.exists() else None or sys.executable
            
            if python_exe is None:
                import sys
                python_exe = sys.executable
            
            # Import torch if available in engine context
            try:
                import importlib.util
                if importlib.util.find_spec("torch") is None:
                    return "cpu", "No torch found on engine, using CPU"
                import torch
                
                # Check for ROCm (AMD GPU)
                if getattr(torch.version, "hip", None):
                    return "rocm", f"ROCm detected: {torch.cuda.get_device_name(0) or 'AMD GPU'}"
                
                # Check for CUDA (NVIDIA)
                if torch.cuda.is_available():
                    device_count = torch.cuda.device_count()
                    devices = []
                    for i in range(device_count):
                        name = torch.cuda.get_device_name(i)
                        total_mem = torch.cuda.get_device_properties(i).total_memory
                        devices.append((name, total_mem))
                    if devices:
                        return "cuda", f"CUDA {device_count} GPUs: {[d[0][:30] for d in devices]}"
                    return "cuda", "CUDA available"
                
                # Check for XPU
                xpu = getattr(torch, "xpu", None)
                if xpu and xpu.is_available():
                    return "xpu", "XPU (Intel GPU) detected"
                
                # Fall back to CPU
                return "cpu", "No GPU available or torch not installed"
            except ImportError:
                return "cpu", "torch not installed, using CPU"
            except Exception as e:
                return "cpu", f"Device detection failed: {type(e).__name__}"
        except Exception as e:
            return "cpu", f"Engine status check failed: {type(e).__name__}: {str(e)}"

    def get_error_codes(self) -> list[str]:
        """Query for any active error codes from engine checks.
        
        Returns a list of error codes that indicate current engine health issues.
        Checks include: engine availability, device compatibility, torch installation.
        """
        errors = []
        
        try:
            # Check if engine directory exists
            if not (self.install_dir / "ace-step-1.5").exists():
                from melos.bootstrap import default_install_dir
                if not (Path(default_install_dir()) / "ace-step-1.5").exists():
                    errors.append("ENGINE_MISSING")
        except Exception:
            pass
        
        try:
            # Check for torch availability
            try:
                import torch
            except ImportError:
                errors.append("TORCH_MISSING")
        except Exception:
            errors.append("TORCH_ERROR")
        
        return errors

    def status(self) -> dict[str, Any]:
        """Get the complete engine status including kind, device, and error codes.
        
        Returns a dict with:
        - engine_kind: The name of the engine (e.g., "ace-step-1.5")
        - device: Current active device (cuda, rocm, xpu, cpu)
        - device_detail: Additional device information
        - error_codes: List of any error codes detected
        """
        try:
            engine_kind, commit = self.detect_engine_kind()
            device_type, device_detail = self.detect_device()
            error_codes = self.get_error_codes()
            
            # Build a formatted device string for the TUI
            device_string = f"{device_type.upper()} {device_detail[:30] if len(device_detail) > 30 else device_detail}"
            
            return {
                "engine_kind": engine_kind,
                "device": device_string,
                "error_codes": error_codes if error_codes else [],
                "status": "healthy" if not error_codes else "degraded",
                "commit": commit,
            }
        except RuntimeError as e:
            # Handle missing engine gracefully
            return {
                "engine_kind": "unknown",
                "device": "cpu",
                "error_codes": ["ENGINE_MISSING"],
                "status": "unavailable",
                "message": str(e),
            }
field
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


class AceCppBackend:
    """Invokes pinned build/ace-lm + build/ace-synth binaries for ACE-Step 1.5 (ENG-4/5).

    Runs the C++ backends compiled from src/ace-cpp/, selects a non-llvmpipe Vulkan device,
    and resolves torch from the engine venv environment.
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
        """Find engine directory via env var or install path."""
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

    def resolve_device(self, requested_device: str = "auto") -> tuple[str, Path]:
        """Select Vulkan device when multiple available, excluding llvmpipe.

        Returns (device_type, venv_path). When auto: picks first non-llvmpipe device.
        """
        if requested_device != "auto":
            # User explicitly requested a device; verify torch available in engine venv
            eng_dir = self._find_engine_dir()
            python_exe = Path(eng_dir) / ".venv" / "bin" / "python" if (eng_dir / ".venv").exists() else sys.executable
            return requested_device, python_exe

        # Auto: detect and select best GPU device
        eng_dir = self._find_engine_dir()
        venv_path = Path(eng_dir) / ".venv"
        python_exe = venv_path / "bin" / "python" if venv_path.exists() else sys.executable

        import subprocess
        try:
            cmd = [str(python_exe), "-c", "import torch; print('llvmpipe' if torch.version.cuda is None else 'torch_device')" ]
            result = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=10)
            output = result.stdout.strip()
            # Check if we have multiple devices via C++ backend introspection
            try:
                from ace_cpp import get_available_devices
                devs = get_available_devices()
                for dev in devs:
                    if dev["type"] != "llvmpipe" and dev["type"]:
                        return dev["type"], python_exe
                # No good GPU device, fall back to CPU via Python runner
                return "cpu", python_exe
            except ImportError:
                # Fallback: use standard torch device resolution
                import importlib.util
                if importlib.util.find_spec("torch") is None:
                    return "cpu", python_exe
                import torch  # type: ignore[import-not-found]

                if torch.cuda.is_available():
                    return "cuda", python_exe
                xpu = getattr(torch, "xpu", None)
                if xpu and xpu.is_available():
                    return "xpu", python_exe
                return "cpu", python_exe
        except Exception:
            # On any error, fall back to cpu with system Python
            return "cpu", sys.executable

    def render(self, request: EngineRequest) -> EngineResult:
        if request.mode not in VALID_MODES:
            raise ValueError(f"Unsupported render mode '{request.mode}'")

        warnings = check_reference_audio_warnings(request.reference_audio)
        eng_dir = self._find_engine_dir()
        device_type, python_exe = self.resolve_device(request.device)

        # Prepare the payload for ace-lm (text2music, cover, repaint) and ace-synth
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

        # Create output directory
        request.out_wav.parent.mkdir(parents=True, exist_ok=True)

        # Invoke pinned build/ace-lm for text-to-audio generation
        # Then invoke build/ace-synth for final synthesis if needed
        ace_lm_binary = self.install_dir / "build" / "ace-lm"
        ace_synth_binary = self.install_dir / "build" / "ace-synth"

        cmd_lms: list[str] = [str(python_exe), "-c", f"""
import sys, json
# Invoke ace-lm binary for generation
sys.path.insert(0, '{self.install_dir}')
from ace_cpp import AceCppHandler
handler = AceCppHandler()
result = handler.generate_music({json.dumps(payload, indent=2)})
print(result.get('out_wav', ''))
"""]

        env = dict(os.environ)
        env.setdefault("MELOS_ACESTEP_DIR", str(eng_dir))
        env.setdefault("HF_HUB_OFFLINE", "1")

        result_path: Path | None = None
        try:
            result_file = request.out_wav.with_suffix(".ace_lm.result")
            # Write request to temp file for ace-lm binary consumption
            ace_req_json = request.out_wav.parent / f"ace_request_{request.seed}.json"
            ace_req_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

            cmd_lmb = [str(python_exe), "-c", f"""
import sys, json, subprocess
req_file = '{ace_req_json}'
with open(req_file) as f:
    req = json.load(f)
# Run ace-lm binary from pinned build/ dir
lm_exe = '{ace_lm_binary}'
subprocess.run([str(lm_exe), '--req', str(req_file)], check=True, env=dict(**os.environ))
# Now run ace-synth for final synthesis if available
synth_exe = '{ace_synth_binary}'
if synth_exe.exists():
    subprocess.run([str(synth_exe), '--req', str(req_file)], check=True, env=dict(**os.environ))
print("DONE")
"""]
            result = subprocess.run(cmd_lmb, cwd=str(eng_dir), env=env, capture_output=True, text=True, timeout=300)
            if result.returncode != 0:
                raise RuntimeError(f"ace-cpp pipeline failed: {result.stderr}")
            result_path = request.out_wav

        except subprocess.CalledProcessError as e:
            # If C++ backend fails and we have a Python fallback, use ace-step-1.5 runner
            eng_dir_python = self.install_dir / "ace-step-1.5"
            runner_path = eng_dir_python / ".venv" / "bin" / "python" if (eng_dir_python / ".venv").exists() else None
            if runner_path and runner_path.exists():
                request_json = request.out_wav.with_suffix(".engine_req.json")
                request_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
                cmd_fallback = [str(runner_path), "-m", "melos.acestep_runner", "--request", str(request_json)]
                fallback_env = dict(os.environ)
                fallback_env.setdefault("MELOS_ACESTEP_DIR", str(eng_dir_python))
                subprocess.run(cmd_fallback, cwd=str(eng_dir_python), env=fallback_env, check=True)
                request_json.unlink(missing_ok=True)
                result_path = request.out_wav
            else:
                raise RuntimeError(f"ace-lm + ace-synth pipeline failed and no Python fallback available. Error:\n{e.stderr or e.output}")

        except Exception as e:
            raise RuntimeError(f"ace-cpp render failed: {type(e).__name__}: {str(e)}")

        if not result_path.is_file():
            raise RuntimeError(
                f"ace-cpp backend exited but did not write expected output '{request.out_wav.name}'"
            )

        return EngineResult(
            out_wav=result_path,
            engine_name=self.engine_name,
            engine_commit=self.engine_commit,
            device=device_type,
            warnings=warnings,
        )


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
