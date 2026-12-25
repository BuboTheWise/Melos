"""Vocal naturalness / formant-mismatch ("elf") detector for Melos Tier 1 QA.

A large DSP pitch shift (for example a full-octave Praat PSOLA drop) that keeps
the original formants moves the fundamental down while the vocal-tract
resonances stay where the high voice had them. The result is a low F0 paired
with upper formants and >2.5 kHz energy that belong to a much higher voice:
an unnatural "elf" / "goblin" timbre.

This module measures, on voiced windows of a separated vocal stem (pure numpy):

- median F0;
- LPC F1 / F2 formants and the F2-to-F0 ratio;
- spectral-envelope centroid relative to F0 (cepstrally smoothed, so harmonic
  spacing does not dominate);
- share of spectral-envelope energy above 2.5 kHz;
- periodic modulation roughness of the short-time amplitude envelope near the
  grain / pitch rate (PSOLA or phase-vocoder comb modulation).

Formant features are measured after resampling the analysis signal to
`natural_analysis_sr` (default 16 kHz), so LPC formant estimates do not drift
with the file sample rate.

A second indicator targets real singing: a formant-frozen downward shift keeps
the upper-mid energy (about 700-1600 Hz) of the original higher note while the
fundamental drops, so the upper-mid band becomes loud relative to the low band
(about 180-500 Hz). Naturally sung low notes keep most energy in the low band.

A window is a *low-register candidate* when its F0 is at or below
`natural_low_f0_max_hz` (default 260 Hz). Classic mismatch indicators are LPC
F2 at or above 2100 Hz, a high F2-to-F0 ratio, a high spectral-envelope
centroid relative to F0, a large share of envelope energy above 2.5 kHz, and
periodic amplitude-modulation roughness near the pitch rate. A window is
flagged when either:

- at least `natural_min_votes` (default 2) classic indicators fire and the
  upper-mid-to-low band ratio is above `natural_min_upper_mid_low_db`
  (default -3 dB); or
- the upper-mid-to-low ratio is above that level and at least
  `natural_band_min_votes` (default 1) classic indicator fires.

Requiring the band-ratio evidence keeps naturally sung low notes, which often
trip classic indicators through breath and consonant energy, from failing.
The gate fails with `VOCAL_FORMANT_MISMATCH` when the flagged share of
low-register voiced windows exceeds `natural_max_mismatch_share`
(default 0.25).

All thresholds live in `qa.*` and are song-agnostic.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from melos.audio_io import to_mono
from melos.qa import estimate_f0_autocorr, lpc_formants

FAILURE_VOCAL_FORMANT_MISMATCH = "VOCAL_FORMANT_MISMATCH"

DEFAULT_NATURALNESS_THRESHOLDS: dict[str, float] = {
    "natural_low_f0_max_hz": 260.0,
    "natural_max_f2_hz": 2100.0,
    "natural_max_f2_f0_ratio": 10.5,
    "natural_max_env_centroid_f0_ratio": 12.0,
    "natural_max_high_band_share": 0.35,
    "natural_high_band_hz": 2500.0,
    "natural_max_roughness": 0.45,
    "natural_min_votes": 2.0,
    "natural_max_mismatch_share": 0.20,
    "natural_analysis_sr": 16000.0,
    "natural_upper_mid_low_hz": 700.0,
    "natural_upper_mid_high_hz": 1600.0,
    "natural_low_band_low_hz": 180.0,
    "natural_low_band_high_hz": 500.0,
    "natural_min_upper_mid_low_db": -3.0,
    "natural_band_min_votes": 1.0,
    "natural_win_s": 1.0,
    "natural_hop_s": 0.5,
}


def _thresholds(cfg: dict[str, Any] | None) -> dict[str, float]:
    t = dict(DEFAULT_NATURALNESS_THRESHOLDS)
    if cfg:
        for k in DEFAULT_NATURALNESS_THRESHOLDS:
            if cfg.get(k) is not None:
                t[k] = float(cfg[k])
    return t


def spectral_envelope(x: np.ndarray, sr: int, lifter_hz: float = 1200.0) -> tuple[np.ndarray, np.ndarray]:
    """Cepstrally smoothed magnitude envelope and its frequency axis."""
    n = len(x)
    spec = np.abs(np.fft.rfft(x * np.hanning(n))) + 1e-9
    cep = np.fft.irfft(np.log(spec))
    lifter = np.zeros_like(cep)
    L = max(2, int(sr / lifter_hz))
    L = min(L, len(cep) // 2)
    lifter[:L] = 1.0
    lifter[-L + 1 :] = 1.0
    env = np.exp(np.fft.rfft(cep * lifter).real)
    freqs = np.fft.rfftfreq(n, d=1.0 / sr)
    return env, freqs


def modulation_roughness(x: np.ndarray, sr: int, f0: float) -> float:
    """Share of amplitude-envelope modulation energy near the pitch/grain rate.

    PSOLA and phase-vocoder pitch shifts can leave periodic amplitude
    modulation at the analysis grain rate. Natural sustained singing modulates
    mostly at slow syllabic and vibrato rates.
    """
    hop = max(1, int(0.005 * sr))
    win = max(2, int(0.010 * sr))
    env = [
        float(np.sqrt(np.mean(x[p : p + win] ** 2)))
        for p in range(0, max(1, len(x) - win), hop)
    ]
    e = np.asarray(env, dtype=np.float64)
    if len(e) < 32:
        return 0.0
    e = e - float(np.mean(e))
    if float(np.std(e)) <= 1e-9:
        return 0.0
    mag = np.abs(np.fft.rfft(e * np.hanning(len(e))))
    mf = np.fft.rfftfreq(len(e), d=hop / sr)
    total = float(np.sum(mag[(mf > 2.0) & (mf < 500.0)])) + 1e-12
    band = float(np.sum(mag[(mf >= 0.35 * f0) & (mf <= 1.15 * f0)]))
    return band / total


def resample_for_analysis(x: np.ndarray, sr: int, target_sr: int) -> tuple[np.ndarray, int]:
    """Band-limited FFT resampling (analysis only). Returns (samples, sample_rate)."""
    if target_sr <= 0 or sr <= target_sr or len(x) < 2:
        return x, sr
    n = len(x)
    m = max(2, int(round(n * target_sr / sr)))
    spec = np.fft.rfft(x)
    out = np.zeros(m // 2 + 1, dtype=np.complex128)
    k = min(len(spec), len(out))
    out[:k] = spec[:k]
    y = np.fft.irfft(out, n=m) * (m / n)
    return y, int(round(sr * m / n))


def upper_mid_to_low_db(x: np.ndarray, sr: int, t: dict[str, float]) -> float:
    """Energy ratio (dB) of the upper-mid band to the low band of one window."""
    p = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    f = np.fft.rfftfreq(len(x), d=1.0 / sr)
    upper = float(np.sum(p[(f >= t["natural_upper_mid_low_hz"]) & (f < t["natural_upper_mid_high_hz"])]))
    low = float(np.sum(p[(f >= t["natural_low_band_low_hz"]) & (f < t["natural_low_band_high_hz"])]))
    return 10.0 * float(np.log10((upper + 1e-18) / (low + 1e-18)))


def analyze_naturalness_windows(
    vocal_samples: np.ndarray,
    sr: int,
    thresholds: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Return per-window naturalness features for active voiced windows."""
    t = _thresholds(thresholds)
    mono = to_mono(vocal_samples).astype(np.float64)
    mono, sr = resample_for_analysis(mono, int(sr), int(t["natural_analysis_sr"]))
    win_n = max(int(t["natural_win_s"] * sr), 1024)
    hop_n = max(int(t["natural_hop_s"] * sr), 256)
    if len(mono) < win_n:
        starts = [0] if len(mono) >= 512 else []
        win_n = min(win_n, len(mono))
    else:
        starts = list(range(0, len(mono) - win_n + 1, hop_n))
    if not starts:
        return []

    dbs = []
    for st in starts:
        seg = mono[st : st + win_n]
        dbs.append(20.0 * float(np.log10(float(np.sqrt(np.mean(seg**2))) + 1e-12)))
    floor_db = max(max(dbs) - 26.0, -55.0)

    frame_n = max(int(0.04 * sr), 256)
    frame_hop = max(int(0.02 * sr), 128)
    lpc_order = 14 if sr <= 16000 else 18
    rows: list[dict[str, Any]] = []
    for st, db in zip(starts, dbs):
        if db < floor_db:
            continue
        seg = mono[st : st + win_n]
        f0s: list[float] = []
        f1s: list[float] = []
        f2s: list[float] = []
        frames = 0
        for pos in range(0, max(1, len(seg) - frame_n + 1), frame_hop):
            frm = seg[pos : pos + frame_n]
            if float(np.sqrt(np.mean(frm**2))) < 1e-4:
                continue
            frames += 1
            f0, _ = estimate_f0_autocorr(frm, sr)
            if f0 is not None:
                f0s.append(f0)
            fm = lpc_formants(frm, sr, order=lpc_order)
            if len(fm) >= 1:
                f1s.append(float(fm[0]))
            if len(fm) >= 2:
                f2s.append(float(fm[1]))
        voiced_share = len(f0s) / max(frames, 1)
        if not f0s or voiced_share < 0.25:
            continue
        f0_med = float(np.median(f0s))
        env, freqs = spectral_envelope(seg, sr)
        band = (freqs >= 80.0) & (freqs <= min(8000.0, sr * 0.5))
        hi = (freqs >= t["natural_high_band_hz"]) & (freqs <= min(8000.0, sr * 0.5))
        e2 = env**2
        high_share = float(np.sum(e2[hi]) / (np.sum(e2[band]) + 1e-18))
        env_cen = float(np.sum(freqs[band] * e2[band]) / (np.sum(e2[band]) + 1e-18))
        f1 = float(np.median(f1s)) if f1s else None
        f2 = float(np.median(f2s)) if f2s else None
        rows.append(
            {
                "upper_mid_low_db": round(upper_mid_to_low_db(seg, sr, t), 2),
                "start_s": round(st / sr, 2),
                "end_s": round((st + win_n) / sr, 2),
                "f0_median_hz": round(f0_med, 1),
                "f1_hz": round(f1, 1) if f1 is not None else None,
                "f2_hz": round(f2, 1) if f2 is not None else None,
                "f2_f0_ratio": round(f2 / f0_med, 2) if f2 is not None else None,
                "env_centroid_hz": round(env_cen, 1),
                "env_centroid_f0_ratio": round(env_cen / f0_med, 2),
                "high_band_share": round(high_share, 4),
                "roughness": round(modulation_roughness(seg, sr, f0_med), 4),
            }
        )
    return rows


def check_vocal_naturalness(
    vocal_samples: np.ndarray,
    sr: int,
    thresholds: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Detect formant-mismatch ("elf") artifacts from large formant-frozen pitch shifts."""
    t = _thresholds(thresholds)
    rows = analyze_naturalness_windows(vocal_samples, sr, t)
    low = [r for r in rows if r["f0_median_hz"] <= t["natural_low_f0_max_hz"]]
    flagged: list[dict[str, Any]] = []
    min_votes = int(t["natural_min_votes"])
    band_min_votes = int(t["natural_band_min_votes"])
    for r in low:
        reasons: list[str] = []
        if r["f2_hz"] is not None and r["f2_hz"] >= t["natural_max_f2_hz"]:
            reasons.append("high_f2")
        if r["f2_f0_ratio"] is not None and r["f2_f0_ratio"] >= t["natural_max_f2_f0_ratio"]:
            reasons.append("high_f2_f0_ratio")
        if r["env_centroid_f0_ratio"] >= t["natural_max_env_centroid_f0_ratio"]:
            reasons.append("high_envelope_centroid_vs_f0")
        if r["high_band_share"] >= t["natural_max_high_band_share"]:
            reasons.append("high_band_energy")
        if r["roughness"] >= t["natural_max_roughness"]:
            reasons.append("periodic_modulation_roughness")
        band_high = float(r.get("upper_mid_low_db", -99.0)) > t["natural_min_upper_mid_low_db"]
        if band_high:
            reasons.append("upper_mid_energy_vs_low_band")
        r["mismatch_reasons"] = reasons
        classic = len(reasons) - (1 if band_high else 0)
        if band_high and (classic >= min_votes or classic >= band_min_votes):
            flagged.append(r)

    share = len(flagged) / len(low) if low else 0.0
    base = {
        "gate": "vocal_naturalness",
        "voiced_windows": len(rows),
        "low_register_windows": len(low),
        "flagged_windows": len(flagged),
        "mismatch_share": round(share, 4),
        "max_mismatch_share": t["natural_max_mismatch_share"],
        "thresholds": t,
        "flagged_spans": [
            {
                "start_s": r["start_s"],
                "end_s": r["end_s"],
                "f0_median_hz": r["f0_median_hz"],
                "f2_hz": r["f2_hz"],
                "f2_f0_ratio": r["f2_f0_ratio"],
                "env_centroid_f0_ratio": r["env_centroid_f0_ratio"],
                "high_band_share": r["high_band_share"],
                "roughness": r["roughness"],
                "reasons": r["mismatch_reasons"],
            }
            for r in flagged
        ],
    }
    if not low:
        return {
            **base,
            "status": "skipped",
            "failure_codes": [],
            "detail": "no low-register voiced windows to evaluate for formant mismatch",
        }
    if share > t["natural_max_mismatch_share"]:
        return {
            **base,
            "status": "fail",
            "failure_codes": [FAILURE_VOCAL_FORMANT_MISMATCH],
            "detail": (
                f"formant-mismatch ('elf') artifact: {len(flagged)}/{len(low)} low-register voiced "
                f"windows ({share:.0%}) pair a low F0 with upper formants / >2.5 kHz energy of a "
                "much higher voice, typical of a large formant-frozen DSP pitch shift"
            ),
        }
    return {
        **base,
        "status": "pass",
        "failure_codes": [],
        "detail": f"vocal naturalness ok ({len(flagged)}/{len(low)} low-register windows flagged)",
    }
