"""Deterministic mock ACE-Step backend for agent-loop tests (no GPU).

When ``MELOS_ENGINE=mock``, Melos writes a non-silent tone WAV of the requested
duration instead of calling ACE-Step. The tone is seed-dependent so a re-roll
produces a different file hash while remaining a valid audio clip.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any

import numpy as np

from melos.audio_io import write_wav
from melos.engine import EngineRequest, EngineResult
from melos.qa import _norm_words

MOCK_ENGINE_NAME = "melos-mock-tone"
MOCK_SAMPLE_RATE = 48000
MOCK_CHANNELS = 2
DEFAULT_MOCK_DURATION_S = 12.0


def mock_engine_enabled() -> bool:
    """Return True when the process should use the deterministic tone generator."""
    return os.environ.get("MELOS_ENGINE", "").strip().lower() in {"mock", "tone", "fake"}


class MockToneBackend:
    """EngineBackend that writes a stereo sine tone of the requested length."""

    def render(self, request: EngineRequest) -> EngineResult:
        duration_s = float(request.duration_s) if request.duration_s else DEFAULT_MOCK_DURATION_S
        duration_s = max(0.25, duration_s)
        sr = MOCK_SAMPLE_RATE
        n = int(round(duration_s * sr))
        t = np.arange(n, dtype=np.float32) / float(sr)
        # Keep F0 in the low register so real QA on a mock clip is less likely
        # to trip piercing-register gates if a caller forgets the mock analyzer.
        freq = 180.0 + float(int(request.seed) % 40)
        tone = 0.35 * np.sin(2.0 * math.pi * freq * t)
        tone += 0.08 * np.sin(2.0 * math.pi * (freq * 2.0) * t)
        fade = min(int(0.02 * sr), n // 4)
        if fade > 0:
            ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
            tone[:fade] *= ramp
            tone[-fade:] *= ramp[::-1]
        stereo = np.stack([tone, tone], axis=1).astype(np.float32)
        request.out_wav.parent.mkdir(parents=True, exist_ok=True)
        write_wav(request.out_wav, stereo, sr)
        return EngineResult(
            out_wav=request.out_wav,
            engine_name=MOCK_ENGINE_NAME,
            engine_commit="mock",
            device="cpu",
            warnings=["mock engine: deterministic tone, no ACE-Step render"],
        )


def make_mock_analyzer(job: dict[str, Any]):
    """Return an analyzer that copies the mix as a vocal stem and echoes job lyrics."""
    lyrics = "\n".join(str(p.get("lyrics", "")) for p in job.get("parts", []) if p.get("lyrics"))
    words = [
        {"word": w, "start": round(i * 0.28, 3), "end": round(i * 0.28 + 0.22, 3)}
        for i, w in enumerate(_norm_words(lyrics))
    ]

    def analyzer(audio: Path, work: Path) -> dict[str, Any]:
        work.mkdir(parents=True, exist_ok=True)
        vocal = work / "vocals.wav"
        vocal.write_bytes(Path(audio).read_bytes())
        return {
            "vocal_stem": vocal,
            "backing_stem": None,
            "words": words,
            "notes": ["mock analyzer: lyric words copied from the job"],
        }

    return analyzer
