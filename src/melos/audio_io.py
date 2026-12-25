"""Audio I/O helpers using stdlib wave, numpy, and ffmpeg/ffprobe."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import wave
from pathlib import Path
from typing import Any

import numpy as np


def read_wav(path: str | Path) -> tuple[np.ndarray, int]:
    """Read a WAV file into float32 samples in [-1.0, 1.0] with shape (N, C) or (N,)."""
    p = Path(path)
    if p.suffix.lower() != ".wav":
        return ff_load(p, sr=48000, channels=2), 48000

    with wave.open(str(p), "rb") as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sr = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)

    if sampwidth == 2:
        data = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sampwidth == 3:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        ints = (
            b[:, 0].astype(np.int32)
            | (b[:, 1].astype(np.int32) << 8)
            | (b[:, 2].astype(np.int32) << 16)
        )
        ints = np.where(ints & 0x800000, ints - 0x1000000, ints)
        data = ints.astype(np.float32) / 8388608.0
    elif sampwidth == 4:
        data = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        return ff_load(p, sr=sr, channels=n_channels), sr

    if n_channels > 1:
        data = data.reshape(-1, n_channels)
    return data, sr


def write_wav(
    path: str | Path,
    samples: np.ndarray,
    sr: int,
    sampwidth: int = 2,
) -> Path:
    """Write float32 samples in [-1.0, 1.0] to a clean PCM WAV file."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    x = np.asarray(samples, dtype=np.float32)
    if x.ndim == 1:
        n_channels = 1
    elif x.ndim == 2:
        n_channels = x.shape[1]
    else:
        raise ValueError(f"Expected 1D or 2D audio array, got shape {x.shape}")

    x = np.clip(x, -1.0, 1.0)
    with wave.open(str(p), "wb") as wf:
        wf.setnchannels(n_channels)
        wf.setsampwidth(sampwidth)
        wf.setframerate(sr)
        if sampwidth == 2:
            pcm = np.round(x * 32767.0).astype("<i2")
            wf.writeframes(pcm.tobytes())
        elif sampwidth == 3:
            ints = np.round(x * 8388607.0).astype(np.int32).reshape(-1)
            b0 = (ints & 0xFF).astype(np.uint8)
            b1 = ((ints >> 8) & 0xFF).astype(np.uint8)
            b2 = ((ints >> 16) & 0xFF).astype(np.uint8)
            packed = np.stack([b0, b1, b2], axis=-1)
            wf.writeframes(packed.tobytes())
        else:
            pcm = np.round(x * 2147483647.0).astype("<i4")
            wf.writeframes(pcm.tobytes())
    return p


def to_mono(samples: np.ndarray) -> np.ndarray:
    """Convert 1D or 2D audio array to 1D float32 mono."""
    x = np.asarray(samples, dtype=np.float32)
    if x.ndim == 1:
        return x
    return np.mean(x, axis=1, dtype=np.float32)


def ff_load(path: str | Path, sr: int = 16000, channels: int = 1) -> np.ndarray:
    """Decode any audio file via ffmpeg to float32 numpy array."""
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(path),
        "-f",
        "f32le",
        "-acodec",
        "pcm_f32le",
        "-ac",
        str(channels),
        "-ar",
        str(sr),
        "pipe:1",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=True)
    arr = np.frombuffer(proc.stdout, dtype=np.float32)
    if channels > 1:
        arr = arr.reshape(-1, channels)
    return arr


def ffprobe_duration(path: str | Path) -> float:
    """Return audio duration in seconds via ffprobe (or WAV header fallback)."""
    p = Path(path)
    if shutil.which("ffprobe"):
        proc = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=nw=1:nk=1",
                str(p),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        return float(proc.stdout.strip())
    samples, sr = read_wav(p)
    return float(len(samples)) / float(sr)


def measure_lufs(path: str | Path) -> dict[str, float]:
    """Measure integrated loudness and true peak via ffmpeg loudnorm (with RMS fallback)."""
    p = Path(path)
    if shutil.which("ffmpeg"):
        proc = subprocess.run(
            [
                "ffmpeg",
                "-v",
                "info",
                "-i",
                str(p),
                "-af",
                "loudnorm=print_format=json",
                "-f",
                "null",
                "-",
            ],
            capture_output=True,
            text=True,
        )
        m = re.search(r'\{[^{}]*"input_i"[^{}]*\}', proc.stderr, re.S)
        if m:
            raw: dict[str, Any] = json.loads(m.group(0))
            return {
                "integrated_lufs": float(raw["input_i"]),
                "true_peak_dbtp": float(raw["input_tp"]),
                "lra_lu": float(raw.get("input_lra", 0.0)),
                "method": 1.0,
            }
    samples, _ = read_wav(p)
    mono = to_mono(samples)
    rms = float(np.sqrt(np.mean(mono**2) + 1e-12))
    peak = float(np.max(np.abs(mono)) + 1e-12)
    return {
        "integrated_lufs": round(20.0 * float(np.log10(rms)) - 0.691, 2),
        "true_peak_dbtp": round(20.0 * float(np.log10(peak)), 2),
        "lra_lu": 0.0,
        "method": 0.0,
    }


def export_clean_audio(
    src: str | Path,
    dst: str | Path,
    bitrate: str = "192k",
    tags: dict[str, str] | None = None,
) -> Path:
    """Export an unwatermarked audio file with stripped/clean metadata tags (OPS-1)."""
    dst_p = Path(dst)
    dst_p.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-i",
        str(src),
        "-map_metadata",
        "-1",
    ]
    for k, v in (tags or {}).items():
        cmd += ["-metadata", f"{k}={v}"]
    if dst_p.suffix.lower() == ".mp3":
        cmd += ["-c:a", "libmp3lame", "-b:a", bitrate, "-id3v2_version", "3"]
    cmd.append(str(dst_p))
    subprocess.run(cmd, check=True)
    return dst_p
