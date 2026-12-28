"""Best-effort local GPU vitals for the TUI."""

from __future__ import annotations

import shutil
import subprocess
from typing import Any


def _run(cmd: list[str]) -> str | None:
    try:
        proc = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=2)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if proc.returncode != 0:
        return None
    return proc.stdout


def read_gpu_vitals() -> dict[str, Any] | None:
    nvidia = shutil.which("nvidia-smi")
    if nvidia:
        out = _run(
            [
                nvidia,
                "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu",
                "--format=csv,noheader,nounits",
            ]
        )
        if out:
            line = out.strip().splitlines()[0]
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 4:
                try:
                    return {
                        "vendor": "nvidia",
                        "util_pct": float(parts[0]),
                        "mem_used_mb": float(parts[1]),
                        "mem_total_mb": float(parts[2]),
                        "temp_c": float(parts[3]),
                    }
                except ValueError:
                    pass
    rocm = shutil.which("rocm-smi")
    if rocm:
        out = _run([rocm, "--showuse", "--showmeminfo", "vram", "--showtemp", "--csv"])
        if out:
            return {"vendor": "amd", "raw": " ".join(out.split())[:160]}
    return None


def format_gpu_vitals(vitals: dict[str, Any] | None) -> str:
    if not vitals:
        return "GPU: not available"
    if vitals.get("vendor") == "nvidia":
        return (
            f"GPU {vitals['util_pct']:.0f}%  "
            f"VRAM {vitals['mem_used_mb']:.0f}/{vitals['mem_total_mb']:.0f} MB  "
            f"{vitals['temp_c']:.0f}C"
        )
    return str(vitals.get("raw") or "GPU available")
