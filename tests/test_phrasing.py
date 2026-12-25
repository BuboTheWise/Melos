"""Phrasing / percussive-punch QA gate, sharp style profile, and naturalness calibration."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from melos.audio_io import write_wav
from melos.naturalness import check_vocal_naturalness, resample_for_analysis
from melos.phrasing import (
    backing_percussive_ratio,
    check_phrasing_and_punch,
    measure_phrasing,
)
from melos.qa import evaluate_audio
from melos.qa_loop import remediation_for, run_qa_loop
from melos.style_library import BUILTIN_STYLES_DIR, build_style_job
from melos.engine import EngineRequest, EngineResult
from test_qa_loop import ALTO, HIGH, LOW, SR, _analyzer, _job, _voice

SHARP_LIMITS = {
    "max_voiced_duty": 0.72,
    "max_median_phrase_s": 2.2,
    "max_within_phrase_semitones": 2.5,
    "min_backing_percussive_ratio": 0.28,
}


def _place(parts: list[tuple[float, np.ndarray]], total_s: float, sr: int = SR) -> np.ndarray:
    out = np.zeros(int(total_s * sr), dtype=np.float32)
    for start, sig in parts:
        a = int(start * sr)
        b = min(len(out), a + len(sig))
        out[a:b] += sig[: b - a]
    return out


def _continuous_bouncy(dur: float = 12.0, sr: int = SR) -> np.ndarray:
    """Sung-through voice whose pitch swings several semitones inside each phrase."""
    base = _voice(210.0, ALTO, dur=dur, sr=sr)
    t = np.arange(len(base)) / sr
    # Resample-free pitch wobble is hard; approximate bounciness by amplitude-preserving
    # frequency modulation via time warping.
    phase = t + 0.18 * np.sin(2 * np.pi * 0.7 * t)
    warped = np.interp(phase, t, base).astype(np.float32)
    return warped


def _clipped_flat(sr: int = SR) -> np.ndarray:
    """Short flat phrases (~1.5 s) separated by ~1.2 s rests."""
    parts = []
    t0 = 0.5
    while t0 < 14.0:
        parts.append((t0, _voice(210.0, ALTO, dur=1.5, sr=sr)))
        t0 += 2.7
    return _place(parts, 16.0, sr)


def _percussive_backing(dur: float = 8.0, sr: int = SR) -> np.ndarray:
    rng = np.random.default_rng(3)
    out = np.zeros(int(dur * sr))
    step = int(0.25 * sr)
    for i, start in enumerate(range(0, len(out) - step, step)):
        n = int(0.05 * sr)
        env = np.exp(-np.arange(n) / (0.008 * sr))
        hit = rng.standard_normal(n) * env if i % 2 else np.sin(2 * np.pi * 60 * np.arange(n) / sr) * env
        out[start : start + n] += hit
    return (out / np.max(np.abs(out)) * 0.6).astype(np.float32)


def _sustained_backing(dur: float = 8.0, sr: int = SR) -> np.ndarray:
    t = np.arange(int(dur * sr)) / sr
    sig = sum(np.sin(2 * np.pi * f * t) / k for k, f in enumerate((55.0, 110.0, 165.0, 220.0), start=1))
    return (sig / np.max(np.abs(sig)) * 0.5).astype(np.float32)


def test_clipped_flat_phrases_pass_and_continuous_fails() -> None:
    clipped = measure_phrasing(_clipped_flat(), SR)
    assert clipped["voiced_duty"] <= 0.72
    assert clipped["median_phrase_s"] <= 2.2
    ok = check_phrasing_and_punch(
        _clipped_flat(), SR, SHARP_LIMITS, backing=_percussive_backing(), backing_sr=SR
    )
    assert ok["status"] == "pass", ok

    cont = _voice(210.0, ALTO, dur=12.0)
    bad = check_phrasing_and_punch(cont, SR, SHARP_LIMITS, backing=_sustained_backing(), backing_sr=SR)
    assert bad["status"] == "fail"
    assert "VOCAL_TOO_CONTINUOUS" in bad["failure_codes"]
    assert "PHRASE_TOO_LONG" in bad["failure_codes"]
    assert "BACKING_NOT_PERCUSSIVE" in bad["failure_codes"]
    assert any("4-7 words" in h for h in bad["remediation"])


def test_bouncy_melody_inside_phrases_is_flagged() -> None:
    flat = measure_phrasing(_voice(210.0, ALTO, dur=3.0), SR)
    bouncy_sig = _continuous_bouncy(dur=3.0)
    bouncy = measure_phrasing(bouncy_sig, SR)
    assert flat["median_within_phrase_semitones"] <= 2.5
    assert bouncy["median_within_phrase_semitones"] > flat["median_within_phrase_semitones"]
    res = check_phrasing_and_punch(bouncy_sig, SR, {"max_within_phrase_semitones": 0.5})
    assert "MELODY_TOO_BOUNCY" in res["failure_codes"]


def test_percussive_ratio_separates_hits_from_sustained_tones() -> None:
    hits = backing_percussive_ratio(_percussive_backing(), SR)
    tones = backing_percussive_ratio(_sustained_backing(), SR)
    assert hits is not None and tones is not None
    assert hits > tones
    assert hits >= 0.28 > tones


def test_gate_is_off_unless_profile_limits_are_set(tmp_path: Path) -> None:
    p = tmp_path / "cont.wav"
    write_wav(p, _voice(210.0, ALTO, dur=6.0), SR)
    rep = evaluate_audio(p, qa_config={"lufs_tolerance": 100.0})
    assert "phrasing_punch" not in rep["gates"]
    rep = evaluate_audio(p, qa_config={"lufs_tolerance": 100.0, **SHARP_LIMITS})
    gate = rep["gates"]["phrasing_punch"]
    assert gate["status"] == "fail"
    codes = {h.get("code") for h in rep["hints"]}
    assert "VOCAL_TOO_CONTINUOUS" in codes


def test_sharp_style_profile_carries_phrasing_limits() -> None:
    style = json.loads((BUILTIN_STYLES_DIR / "electro-industrial-sharp.json").read_text(encoding="utf-8"))
    assert style["bpm"] == 120
    assert style["keyscale"] == "E minor"
    job = build_style_job(style, lyrics="[Verse]\nShort line here", seed=101, track="demo")
    for key, val in SHARP_LIMITS.items():
        assert job["qa"][key] == val
    other = json.loads((BUILTIN_STYLES_DIR / "trip-hop-noir.json").read_text(encoding="utf-8"))
    other_job = build_style_job(other, lyrics="[Verse]\nShort line here", seed=101, track="demo")
    assert "max_voiced_duty" not in other_job["qa"]


def test_loop_reacts_to_phrasing_failures(tmp_path: Path) -> None:
    class ContinuousBackend:
        def __init__(self) -> None:
            self.calls: list[EngineRequest] = []

        def render(self, request: EngineRequest) -> EngineResult:
            self.calls.append(request)
            write_wav(request.out_wav, _voice(210.0, ALTO, dur=8.0), SR)
            return EngineResult(out_wav=request.out_wav, engine_name="ace-step-1.5", engine_commit=None)

    job = _job("dark mechanical industrial drums, dry close-mic low alto vocal")
    job["qa"] = {"vocal_profile": "any", "max_voiced_duty": 0.72, "max_median_phrase_s": 2.2}
    backend = ContinuousBackend()
    rep = run_qa_loop(
        job,
        out_dir=tmp_path,
        backend=backend,
        analyzer=_analyzer([["hello", "brave", "world"]]),
        max_attempts=2,
    )
    assert rep["ok"] is False
    first = rep["attempts"][0]
    assert "VOCAL_TOO_CONTINUOUS" in first["failure_codes"]
    assert "shorten_lyric_lines_and_add_rests" in rep["attempts"][1]["remediation_applied"]
    assert "short clipped vocal phrases" in backend.calls[1].caption
    assert any(a["code"] == "VOCAL_TOO_CONTINUOUS" for a in rep["next_actions"])
    assert rep["shipped_file"] is None


def test_loop_remediation_map_covers_phrasing_codes() -> None:
    assert "flatten_delivery_caption" in remediation_for("MELODY_TOO_BOUNCY", {})
    assert "punch_backing_caption" in remediation_for("BACKING_NOT_PERCUSSIVE", {})
    assert "shorten_lyric_lines_and_add_rests" in remediation_for("PHRASE_TOO_LONG", {})


def _upsample(x: np.ndarray, sr: int, target: int) -> np.ndarray:
    n = len(x)
    m = int(round(n * target / sr))
    spec = np.fft.rfft(x.astype(np.float64))
    out = np.zeros(m // 2 + 1, dtype=np.complex128)
    k = min(len(spec), len(out))
    out[:k] = spec[:k]
    return np.fft.irfft(out, n=m)


def test_naturalness_is_sample_rate_stable_for_synthetic_voices() -> None:
    for target in (SR, 44100, 48000):
        low = _upsample(_voice(210.0, LOW), SR, target)
        alto = _upsample(_voice(220.0, ALTO), SR, target)
        elf = _upsample(_voice(210.0, HIGH), SR, target)
        assert check_vocal_naturalness(low, target)["status"] == "pass", target
        assert check_vocal_naturalness(alto, target)["status"] == "pass", target
        res = check_vocal_naturalness(elf, target)
        assert res["status"] == "fail", target
        assert res["failure_codes"] == ["VOCAL_FORMANT_MISMATCH"]
    assert resample_for_analysis(np.zeros(100), 16000, 16000)[1] == 16000


def _natural_low_voice(sr: int = 48000, dur: float = 6.0) -> np.ndarray:
    """Low voice with most energy in the low band, like naturally sung low notes."""
    t = np.arange(int(sr * dur)) / sr
    f0 = 220.0
    sig = np.zeros_like(t)
    k = 1
    while k * f0 < 6000:
        f = k * f0
        amp = 1.0 if f < 500 else (0.12 if f < 2500 else 0.2)
        sig += amp * np.sin(2 * np.pi * f * t)
        k += 1
    return (sig / np.max(np.abs(sig)) * 0.4).astype(np.float32)


def test_natural_low_band_voice_passes_at_48k() -> None:
    natural = check_vocal_naturalness(_natural_low_voice(), 48000)
    assert natural["status"] == "pass", natural
    elf = _upsample(_voice(210.0, HIGH), SR, 48000)
    assert check_vocal_naturalness(elf, 48000)["failure_codes"] == ["VOCAL_FORMANT_MISMATCH"]
