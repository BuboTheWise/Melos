"""Deterministic Tier 1 QA gate for Melos with prescriptive hints.

Features:
- Pure-numpy acoustic voice-profile check covering BOTH voiced frames (F0 +
  low-band energy + formants) AND whispered/unvoiced active vocal spans
  (Levinson-Durbin LPC F1/F2/F3 formants + spectral centroid + <300 Hz chest
  resonance share) so unvoiced whispers cannot slip past a pitch-only gate.
- Configurable per-job / per-profile qa.* threshold overrides.
- Register, backing-grit (2-6 kHz), loudness/clipping, north-star similarity,
  edit-integrity, and word-level lyric alignment checks.
- Prescriptive plain-English hints[] paired with suggested melos CLI commands
  so a small ~9B local model knows the exact next step without improvising DSP.
- Strictly genre-agnostic: qa.vocal_profile defaults to "any".
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np

from melos.audio_io import measure_lufs, read_wav, to_mono
from melos.schema import DEFAULT_VOCAL_PROFILE, VALID_VOCAL_PROFILES


DEFAULT_VOICE_THRESHOLDS: dict[str, float] = {
    "voiced_male_f0_hz": 160.0,
    "whisper_male_f1_hz": 520.0,
    "whisper_male_f2_hz": 1500.0,
    "whisper_male_f3_hz": 2600.0,
    "whisper_male_centroid_hz": 1050.0,
    "whisper_male_low300_share": 0.18,
    "min_voiced_share": 0.25,
    "win_s": 2.0,
    "hop_s": 1.0,
}


def levinson_durbin(r: np.ndarray, order: int) -> np.ndarray:
    """Solve Yule-Walker equations via Levinson-Durbin recursion (pure numpy)."""
    a = np.zeros(order + 1, dtype=np.float64)
    a[0] = 1.0
    e = float(r[0])
    if e <= 1e-12:
        return a
    for i in range(1, order + 1):
        acc = float(r[i])
        for j in range(1, i):
            acc += a[j] * float(r[i - j])
        k = -acc / e
        a_prev = a.copy()
        for j in range(1, i):
            a[j] = a_prev[j] + k * a_prev[i - j]
        a[i] = k
        e *= max(1.0 - k * k, 1e-12)
    return a


def lpc_formants(frame: np.ndarray, sr: int, order: int = 14) -> np.ndarray:
    """Estimate vocal-tract formant frequencies (Hz) via LPC roots."""
    x = np.asarray(frame, dtype=np.float64)
    if len(x) < order + 4 or float(np.max(np.abs(x))) < 1e-6:
        return np.array([], dtype=np.float64)
    # Pre-emphasis + Hamming window
    x = np.append(x[0], x[1:] - 0.63 * x[:-1])
    x = x * np.hamming(len(x))
    n = len(x)
    # Autocorrelation lags 0..order
    r = np.array([float(np.dot(x[: n - k], x[k:])) for k in range(order + 1)], dtype=np.float64)
    if r[0] <= 1e-12:
        return np.array([], dtype=np.float64)
    a = levinson_durbin(r, order)
    roots = np.roots(a)
    roots = roots[np.imag(roots) > 0.01]
    if len(roots) == 0:
        return np.array([], dtype=np.float64)
    angles = np.arctan2(np.imag(roots), np.real(roots))
    freqs = angles * (sr / (2.0 * np.pi))
    bw = -0.5 * (sr / (2.0 * np.pi)) * np.log(np.clip(np.abs(roots), 1e-6, 1.0))
    mask = (freqs >= 150.0) & (freqs <= min(5000.0, sr * 0.45)) & (bw < 800.0)
    return np.sort(freqs[mask])


def estimate_f0_autocorr(
    frame: np.ndarray,
    sr: int,
    fmin: float = 65.0,
    fmax: float = 500.0,
    voicing_thresh: float = 0.62,
) -> tuple[float | None, float]:
    """Estimate pitch F0 (Hz) and periodicity score via normalized autocorrelation."""
    x = np.asarray(frame, dtype=np.float64)
    x = x - float(np.mean(x))
    energy = float(np.dot(x, x))
    if energy < 1e-10:
        return None, 0.0
    min_lag = max(1, int(sr / fmax))
    max_lag = min(len(x) - 1, int(sr / fmin))
    if max_lag <= min_lag:
        return None, 0.0

    # FFT-based autocorrelation for speed
    n_fft = 1 << (2 * len(x) - 1).bit_length()
    spec = np.fft.rfft(x, n=n_fft)
    ac = np.fft.irfft(spec * np.conj(spec), n=n_fft)[: max_lag + 1]
    ac_norm = ac / (ac[0] + 1e-12)
    region = ac_norm[min_lag : max_lag + 1]
    idx = int(np.argmax(region))
    peak = float(region[idx])
    lag = min_lag + idx
    if peak < voicing_thresh:
        return None, peak
    # Parabolic interpolation around peak
    if 0 < idx < len(region) - 1:
        y0, y1, y2 = float(region[idx - 1]), float(region[idx]), float(region[idx + 1])
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) > 1e-12:
            lag = lag + 0.5 * (y0 - y2) / denom
    return float(sr / max(lag, 1.0)), peak


def spectral_centroid_hz(samples: np.ndarray, sr: int) -> float:
    """Compute magnitude-weighted spectral centroid in Hz."""
    x = np.asarray(samples, dtype=np.float64)
    if len(x) < 16:
        return 0.0
    win = np.hanning(len(x))
    mag = np.abs(np.fft.rfft(x * win))
    freqs = np.fft.rfftfreq(len(x), d=1.0 / sr)
    tot = float(np.sum(mag))
    if tot <= 1e-12:
        return 0.0
    return float(np.sum(freqs * mag) / tot)


def analyze_vocal_windows(
    vocal_samples: np.ndarray,
    sr: int,
    win_s: float = 2.0,
    hop_s: float = 1.0,
    active_margin_db: float = 26.0,
    min_voiced_share: float = 0.25,
) -> list[dict[str, Any]]:
    """Extract per-window voiced AND whispered/unvoiced acoustic features.

    Every active vocal window (including short 2-6 s whispered bridges with
    voiced_share < min_voiced_share) is evaluated via LPC F1/F2/F3 formants,
    spectral centroid, and <300 Hz chest-resonance share—never skipped.
    """
    mono = to_mono(vocal_samples)
    win_n = max(int(win_s * sr), 512)
    hop_n = max(int(hop_s * sr), 256)
    if len(mono) < win_n:
        starts = [0]
    else:
        starts = list(range(0, len(mono) - win_n + 1, hop_n))

    raw_windows: list[tuple[float, float, np.ndarray, float]] = []
    for st in starts:
        seg = mono[st : st + win_n]
        rms = float(np.sqrt(np.mean(seg**2) + 1e-12))
        db = 20.0 * float(np.log10(rms + 1e-12))
        raw_windows.append((st / sr, (st + len(seg)) / sr, seg, db))

    if not raw_windows:
        return []
    peak_db = max(w[3] for w in raw_windows)
    noise_floor_db = max(peak_db - active_margin_db, -55.0)

    frame_n = max(int(0.04 * sr), 256)
    frame_hop = max(int(0.02 * sr), 128)
    lpc_order = 14 if sr <= 16000 else 18

    rows: list[dict[str, Any]] = []
    for start_s, end_s, seg, db in raw_windows:
        if db < noise_floor_db:
            continue

        f0_vals: list[float] = []
        voiced_count = 0
        total_frames = 0
        f1_vals: list[float] = []
        f2_vals: list[float] = []
        f3_vals: list[float] = []

        for pos in range(0, max(1, len(seg) - frame_n + 1), frame_hop):
            frm = seg[pos : pos + frame_n]
            if float(np.sqrt(np.mean(frm**2) + 1e-12)) < 1e-4:
                continue
            total_frames += 1
            f0, _ = estimate_f0_autocorr(frm, sr)
            if f0 is not None:
                voiced_count += 1
                f0_vals.append(f0)
            # Run LPC formants on ALL active frames (voiced AND whispered/unvoiced)
            if total_frames % 2 == 1:
                fm = lpc_formants(frm, sr, order=lpc_order)
                if len(fm) >= 1:
                    f1_vals.append(float(fm[0]))
                if len(fm) >= 2:
                    f2_vals.append(float(fm[1]))
                if len(fm) >= 3:
                    f3_vals.append(float(fm[2]))

        voiced_share = voiced_count / max(total_frames, 1)
        cen = spectral_centroid_hz(seg, sr)

        # Low-band energy ratios (80-165 Hz fundamental & 80-300 Hz chest resonance)
        spec_p = np.abs(np.fft.rfft(seg * np.hanning(len(seg)))) ** 2
        freqs = np.fft.rfftfreq(len(seg), d=1.0 / sr)
        band_tot = float(np.sum(spec_p[(freqs >= 80.0) & (freqs <= 4000.0)]) + 1e-12)
        low_share = float(np.sum(spec_p[(freqs >= 80.0) & (freqs < 165.0)]) / band_tot)
        low_300_share = float(np.sum(spec_p[(freqs >= 80.0) & (freqs < 300.0)]) / band_tot)

        f1_med = float(np.median(f1_vals)) if f1_vals else None
        f2_med = float(np.median(f2_vals)) if f2_vals else None
        f3_med = float(np.median(f3_vals)) if f3_vals else None
        formant_mean = (
            float(np.mean([v for v in (f1_med, f2_med, f3_med) if v is not None]))
            if any(v is not None for v in (f1_med, f2_med, f3_med))
            else None
        )

        rows.append(
            {
                "start_s": round(start_s, 2),
                "end_s": round(end_s, 2),
                "rms_db": round(db, 2),
                "voiced_share": round(voiced_share, 3),
                "is_whispered": voiced_share < min_voiced_share,
                "f0_median_hz": round(float(np.median(f0_vals)), 1) if f0_vals else None,
                "low_band_share": round(low_share, 4),
                "low_band_300_share": round(low_300_share, 4),
                "centroid_hz": round(cen, 1),
                "f1_hz": round(f1_med, 1) if f1_med is not None else None,
                "f2_hz": round(f2_med, 1) if f2_med is not None else None,
                "f3_hz": round(f3_med, 1) if f3_med is not None else None,
                "formant_mean_hz": round(formant_mean, 1) if formant_mean is not None else None,
            }
        )
    return rows


def check_voice_profile(
    vocal_samples: np.ndarray,
    sr: int,
    vocal_profile: str = DEFAULT_VOCAL_PROFILE,
    thresholds: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Check voiced AND whispered/unvoiced vocal spans against vocal_profile.

    Supports configurable qa.* threshold overrides:
      - voiced_male_f0_hz
      - whisper_male_f1_hz
      - whisper_male_f2_hz
      - whisper_male_f3_hz
      - whisper_male_centroid_hz
      - whisper_male_low300_share
      - min_voiced_share
    Defaults to vocal_profile="any" (reported only, never hardcoded to one gender).
    """
    if vocal_profile not in VALID_VOCAL_PROFILES:
        return {
            "status": "fail",
            "detail": f"invalid vocal_profile '{vocal_profile}'",
        }
    if vocal_profile == "instrumental":
        return {"status": "skipped", "detail": "instrumental vocal_profile"}

    t = dict(DEFAULT_VOICE_THRESHOLDS)
    if thresholds:
        for key in DEFAULT_VOICE_THRESHOLDS:
            if key in thresholds and thresholds[key] is not None:
                t[key] = float(thresholds[key])

    voiced_male_f0_hz = t["voiced_male_f0_hz"]
    whisper_male_f1_hz = t["whisper_male_f1_hz"]
    whisper_male_f2_hz = t["whisper_male_f2_hz"]
    whisper_male_f3_hz = t["whisper_male_f3_hz"]
    whisper_male_centroid_hz = t["whisper_male_centroid_hz"]
    whisper_male_low300_share = t["whisper_male_low300_share"]
    min_voiced_share = t["min_voiced_share"]

    windows = analyze_vocal_windows(
        vocal_samples,
        sr,
        win_s=t["win_s"],
        hop_s=t["hop_s"],
        min_voiced_share=min_voiced_share,
    )
    voiced_male_spans: list[dict[str, Any]] = []
    voiced_female_spans: list[dict[str, Any]] = []
    whisper_male_spans: list[dict[str, Any]] = []
    whisper_female_spans: list[dict[str, Any]] = []

    for w in windows:
        if not w["is_whispered"] and w["f0_median_hz"] is not None:
            f0 = float(w["f0_median_hz"])
            if f0 < voiced_male_f0_hz:
                w["classification"] = "voiced_male"
                voiced_male_spans.append(w)
            else:
                w["classification"] = "voiced_female"
                voiced_female_spans.append(w)
        else:
            # Unvoiced / whispered span: always evaluated via vocal-tract formants,
            # spectral centroid, and <300 Hz chest-resonance share (never score=None).
            f1 = w.get("f1_hz")
            f2 = w.get("f2_hz")
            f3 = w.get("f3_hz")
            cen = float(w.get("centroid_hz") or 0.0)
            low300 = float(w.get("low_band_300_share") or 0.0)
            male_votes = 0
            if f1 is not None and f1 < whisper_male_f1_hz:
                male_votes += 1
            if f2 is not None and f2 < whisper_male_f2_hz:
                male_votes += 1
            if f3 is not None and f3 < whisper_male_f3_hz:
                male_votes += 1
            if cen < whisper_male_centroid_hz:
                male_votes += 1
            if low300 > whisper_male_low300_share:
                male_votes += 1
            w["whisper_male_votes"] = male_votes
            if male_votes >= 3:
                w["classification"] = "whispered_male"
                whisper_male_spans.append(w)
            else:
                w["classification"] = "whispered_female"
                whisper_female_spans.append(w)

    summary = {
        "vocal_profile": vocal_profile,
        "thresholds": t,
        "active_windows": len(windows),
        "voiced_male_windows": len(voiced_male_spans),
        "voiced_female_windows": len(voiced_female_spans),
        "whispered_male_windows": len(whisper_male_spans),
        "whispered_female_windows": len(whisper_female_spans),
        "flagged_whispered_male_spans": [
            {
                "start_s": w["start_s"],
                "end_s": w["end_s"],
                "f1_hz": w["f1_hz"],
                "f2_hz": w["f2_hz"],
                "f3_hz": w["f3_hz"],
                "centroid_hz": w["centroid_hz"],
                "low_band_300_share": w["low_band_300_share"],
            }
            for w in whisper_male_spans
        ],
        "flagged_whispered_female_spans": [
            {
                "start_s": w["start_s"],
                "end_s": w["end_s"],
                "f1_hz": w["f1_hz"],
                "f2_hz": w["f2_hz"],
                "f3_hz": w["f3_hz"],
                "centroid_hz": w["centroid_hz"],
                "low_band_300_share": w["low_band_300_share"],
            }
            for w in whisper_female_spans
        ],
        "flagged_voiced_male_spans": [
            {"start_s": w["start_s"], "end_s": w["end_s"], "f0_median_hz": w["f0_median_hz"]}
            for w in voiced_male_spans
        ],
        "flagged_voiced_female_spans": [
            {"start_s": w["start_s"], "end_s": w["end_s"], "f0_median_hz": w["f0_median_hz"]}
            for w in voiced_female_spans
        ],
    }

    if vocal_profile == "any":
        return {"status": "reported", "detail": "vocal_profile=any (report only)", **summary}

    if vocal_profile == "single_female":
        bad = len(voiced_male_spans) + len(whisper_male_spans)
        if bad > 0:
            return {
                "status": "fail",
                "detail": (
                    f"male vocal signature detected ({len(voiced_male_spans)} voiced, "
                    f"{len(whisper_male_spans)} whispered/unvoiced windows)"
                ),
                **summary,
            }
        return {"status": "pass", "detail": "female vocal profile verified (voiced + whispered)", **summary}

    if vocal_profile == "single_male":
        bad = len(voiced_female_spans) + len(whisper_female_spans)
        if bad > 0:
            return {
                "status": "fail",
                "detail": (
                    f"female vocal signature detected ({len(voiced_female_spans)} voiced, "
                    f"{len(whisper_female_spans)} whispered/unvoiced windows)"
                ),
                **summary,
            }
        return {"status": "pass", "detail": "male vocal profile verified (voiced + whispered)", **summary}

    # duet
    has_male = (len(voiced_male_spans) + len(whisper_male_spans)) > 0
    has_female = (len(voiced_female_spans) + len(whisper_female_spans)) > 0
    if has_male and has_female:
        return {"status": "pass", "detail": "duet verified (both voice profiles present)", **summary}
    return {"status": "fail", "detail": "duet requires both male and female vocal spans", **summary}


def check_register(
    vocal_samples: np.ndarray,
    sr: int,
    north_vocal: np.ndarray | None = None,
    high_hz: float = 380.0,
    max_delta_share: float = 0.05,
    max_f0_delta_hz: float = 15.0,
) -> dict[str, Any]:
    """Compare voiced pitch median and high-note share (> high_hz) against north star."""
    def _stats(x: np.ndarray) -> tuple[float | None, float]:
        mono = to_mono(x)
        frame_n = max(int(0.04 * sr), 256)
        hop_n = max(int(0.02 * sr), 128)
        f0s: list[float] = []
        for pos in range(0, max(1, len(mono) - frame_n + 1), hop_n):
            f0, _ = estimate_f0_autocorr(mono[pos : pos + frame_n], sr)
            if f0 is not None:
                f0s.append(f0)
        if not f0s:
            return None, 0.0
        arr = np.array(f0s, dtype=np.float64)
        return float(np.median(arr)), float(np.mean(arr > high_hz))

    cand_f0, cand_high = _stats(vocal_samples)
    if north_vocal is None:
        return {
            "status": "reported",
            "median_f0_hz": round(cand_f0, 1) if cand_f0 is not None else None,
            "high_note_share": round(cand_high, 4),
            "detail": "no north star vocal provided (report only)",
        }

    ref_f0, ref_high = _stats(north_vocal)
    delta_high = cand_high - ref_high
    delta_f0 = (cand_f0 - ref_f0) if (cand_f0 is not None and ref_f0 is not None) else 0.0
    ok = abs(delta_high) <= max_delta_share and abs(delta_f0) <= max_f0_delta_hz
    return {
        "status": "pass" if ok else "fail",
        "median_f0_hz": round(cand_f0, 1) if cand_f0 is not None else None,
        "north_median_f0_hz": round(ref_f0, 1) if ref_f0 is not None else None,
        "delta_f0_hz": round(delta_f0, 1),
        "high_note_share": round(cand_high, 4),
        "north_high_note_share": round(ref_high, 4),
        "delta_high_share": round(delta_high, 4),
        "detail": (
            f"register delta F0={delta_f0:+.1f} Hz, high-note share={delta_high:+.3f}"
        ),
    }


def check_backing_grit(
    backing_samples: np.ndarray,
    sr: int,
    north_backing: np.ndarray | None = None,
    max_rel_drop: float = 0.25,
) -> dict[str, Any]:
    """Measure backing 2-6 kHz energy share and spectral flatness."""
    def _grit(x: np.ndarray) -> dict[str, float]:
        mono = to_mono(x)
        if len(mono) < 64:
            return {"grit_2k_6k_share": 0.0, "flatness": 0.0}
        p = np.abs(np.fft.rfft(mono * np.hanning(len(mono)))) ** 2 + 1e-18
        freqs = np.fft.rfftfreq(len(mono), d=1.0 / sr)
        tot = float(np.sum(p))
        grit = float(np.sum(p[(freqs >= 2000.0) & (freqs <= 6000.0)]) / tot)
        geo = float(np.exp(np.mean(np.log(p))))
        arith = float(np.mean(p))
        return {"grit_2k_6k_share": round(grit, 5), "flatness": round(geo / arith, 5)}

    cand = _grit(backing_samples)
    if north_backing is None:
        return {"status": "reported", **cand, "detail": "no north star backing (report only)"}
    ref = _grit(north_backing)
    ref_g = max(ref["grit_2k_6k_share"], 1e-6)
    rel_change = (cand["grit_2k_6k_share"] - ref_g) / ref_g
    ok = rel_change >= -max_rel_drop
    return {
        "status": "pass" if ok else "fail",
        **cand,
        "north_grit_2k_6k_share": ref["grit_2k_6k_share"],
        "rel_change": round(rel_change, 4),
        "max_rel_drop": max_rel_drop,
        "detail": f"backing 2-6 kHz grit {rel_change:+.1%} vs north star",
    }


def check_loudness_clipping(
    audio_path: str | Path,
    target_lufs: float = -16.0,
    tolerance_lufs: float = 1.5,
    max_true_peak_dbtp: float = -1.0,
) -> dict[str, Any]:
    """Check integrated loudness and true peak ceiling."""
    m = measure_lufs(audio_path)
    lufs = m["integrated_lufs"]
    tp = m["true_peak_dbtp"]
    lufs_ok = abs(lufs - target_lufs) <= tolerance_lufs
    tp_ok = tp <= max_true_peak_dbtp
    ok = lufs_ok and tp_ok
    return {
        "status": "pass" if ok else "fail",
        "integrated_lufs": round(lufs, 2),
        "target_lufs": target_lufs,
        "tolerance_lufs": tolerance_lufs,
        "true_peak_dbtp": round(tp, 2),
        "max_true_peak_dbtp": max_true_peak_dbtp,
        "detail": f"{lufs:.2f} LUFS (target {target_lufs:.1f} +/- {tolerance_lufs:.1f}), TP {tp:.2f} dBTP",
    }


def _norm_words(text: str) -> list[str]:
    clean = re.sub(r"\[[^\]]*\]", " ", text)
    return re.findall(r"[a-z0-9']+", clean.lower())


def _lcs_len(a: list[str], b: list[str]) -> int:
    if not a or not b:
        return 0
    dp = [0] * (len(b) + 1)
    for wa in a:
        prev = 0
        for j, wb in enumerate(b, start=1):
            cur = dp[j]
            if wa == wb:
                dp[j] = prev + 1
            elif dp[j - 1] > dp[j]:
                dp[j] = dp[j - 1]
            prev = cur
    return dp[-1]


def check_lyrics_alignment(
    transcript_words: list[dict[str, Any]],
    target_lyrics: str,
    target_words: list[str] | None = None,
    min_coverage: float = 0.85,
) -> dict[str, Any]:
    """Align Whisper word timestamps against target lyrics and verify target words."""
    ref_words = _norm_words(target_lyrics)
    hyp_tokens = [
        {
            "word": re.sub(r"[^a-z0-9']", "", str(w.get("word", "")).lower()),
            "start": float(w.get("start", 0.0)),
            "end": float(w.get("end", 0.0)),
        }
        for w in transcript_words
    ]
    hyp_tokens = [h for h in hyp_tokens if h["word"]]
    hyp_words = [h["word"] for h in hyp_tokens]

    cov = _lcs_len(ref_words, hyp_words) / max(len(ref_words), 1)
    missing_targets: list[dict[str, Any]] = []
    for tw in target_words or []:
        norm_tw = re.sub(r"[^a-z0-9']", "", tw.lower())
        if norm_tw and norm_tw not in hyp_words:
            nearest_t = hyp_tokens[0]["start"] if hyp_tokens else 0.0
            nearest_heard = hyp_tokens[0]["word"] if hyp_tokens else ""
            if norm_tw in ref_words and hyp_tokens:
                ref_idx = ref_words.index(norm_tw)
                est_idx = min(
                    len(hyp_tokens) - 1,
                    int(round(ref_idx * len(hyp_tokens) / max(len(ref_words), 1))),
                )
                nearest_t = hyp_tokens[est_idx]["start"]
                nearest_heard = hyp_tokens[est_idx]["word"]
            missing_targets.append(
                {
                    "expected": tw,
                    "heard_near": nearest_heard,
                    "approx_time_s": round(nearest_t, 2),
                }
            )

    ok = cov >= min_coverage and not missing_targets
    return {
        "status": "pass" if ok else "fail",
        "coverage": round(cov, 4),
        "min_coverage": min_coverage,
        "missing_target_words": missing_targets,
        "detail": (
            f"lyric coverage {cov:.1%}, missing targets={len(missing_targets)}"
        ),
    }


def check_edit_integrity(
    candidate: np.ndarray,
    source: np.ndarray,
    sr: int,
    edit_start_s: float,
    edit_end_s: float,
    min_corr: float = 0.98,
) -> dict[str, Any]:
    """Verify audio outside [edit_start_s, edit_end_s] matches source within tolerance."""
    c = to_mono(candidate)
    s = to_mono(source)
    n = min(len(c), len(s))
    c, s = c[:n], s[:n]
    st = max(0, min(n, int(round(edit_start_s * sr))))
    en = max(st, min(n, int(round(edit_end_s * sr))))
    c_out = np.concatenate([c[:st], c[en:]])
    s_out = np.concatenate([s[:st], s[en:]])
    if len(c_out) < 16:
        return {"status": "skipped", "detail": "no untouched region outside edit window"}
    denom = float(np.linalg.norm(c_out) * np.linalg.norm(s_out)) + 1e-12
    corr = float(np.dot(c_out, s_out) / denom)
    ok = corr >= min_corr
    return {
        "status": "pass" if ok else "fail",
        "outside_correlation": round(corr, 5),
        "min_corr": min_corr,
        "detail": f"outside-window correlation {corr:.5f} (min {min_corr:.2f})",
    }


def check_north_star_similarity(
    candidate: np.ndarray,
    north_star: np.ndarray,
    sr: int,
    min_similarity: float = 0.85,
) -> dict[str, Any]:
    """Compute band-energy spectral cosine similarity against a north star."""
    def _band_vec(x: np.ndarray) -> np.ndarray:
        mono = to_mono(x)
        p = np.abs(np.fft.rfft(mono * np.hanning(len(mono)))) ** 2 + 1e-18
        freqs = np.fft.rfftfreq(len(mono), d=1.0 / sr)
        edges = [20, 60, 120, 250, 500, 1000, 2000, 4000, 8000, 16000]
        vec = [float(np.sum(p[(freqs >= edges[i]) & (freqs < edges[i + 1])])) for i in range(len(edges) - 1)]
        arr = np.log1p(np.array(vec, dtype=np.float64))
        return arr / (float(np.linalg.norm(arr)) + 1e-12)

    sim = float(np.dot(_band_vec(candidate), _band_vec(north_star)))
    ok = sim >= min_similarity
    return {
        "status": "pass" if ok else "fail",
        "similarity": round(sim, 4),
        "min_similarity": min_similarity,
        "detail": f"north-star spectral similarity {sim:.4f}",
    }


def build_prescriptive_hints(gates: dict[str, dict[str, Any]]) -> list[dict[str, str]]:
    """Turn raw QA gate results into actionable plain-English hints for small models.

    Every failing Tier 1 gate emits at least one structured entry:
      {"gate", "severity", "message", "suggested_command"}
    """
    hints: list[dict[str, str]] = []

    vp = gates.get("voice_profile", {})
    if vp.get("status") == "fail":
        profile = vp.get("vocal_profile", "any")
        before_count = len(hints)
        if profile == "single_female":
            for span in vp.get("flagged_whispered_male_spans", []):
                hints.append(
                    {
                        "gate": "voice_profile",
                        "severity": "error",
                        "message": (
                            f"Whispered/unvoiced male formant signature detected at "
                            f"{span['start_s']:.1f}s-{span['end_s']:.1f}s "
                            f"(F2={span.get('f2_hz')} Hz, F3={span.get('f3_hz')} Hz, "
                            f"centroid={span.get('centroid_hz')} Hz)."
                        ),
                        "suggested_command": (
                            "melos fix-word --start-s "
                            f"{span['start_s']:.2f} --end-s {span['end_s']:.2f}"
                        ),
                    }
                )
            for span in vp.get("flagged_voiced_male_spans", []):
                hints.append(
                    {
                        "gate": "voice_profile",
                        "severity": "error",
                        "message": (
                            f"Voiced male vocal span detected at "
                            f"{span['start_s']:.1f}s-{span['end_s']:.1f}s "
                            f"(median F0={span.get('f0_median_hz')} Hz)."
                        ),
                        "suggested_command": (
                            "melos cover-sweep --job job.json (anchor with a verified female reference slice)"
                        ),
                    }
                )
        elif profile == "single_male":
            for span in vp.get("flagged_whispered_female_spans", []):
                hints.append(
                    {
                        "gate": "voice_profile",
                        "severity": "error",
                        "message": (
                            f"Whispered/unvoiced female formant signature detected at "
                            f"{span['start_s']:.1f}s-{span['end_s']:.1f}s "
                            f"(F2={span.get('f2_hz')} Hz, F3={span.get('f3_hz')} Hz, "
                            f"centroid={span.get('centroid_hz')} Hz)."
                        ),
                        "suggested_command": (
                            "melos fix-word --start-s "
                            f"{span['start_s']:.2f} --end-s {span['end_s']:.2f}"
                        ),
                    }
                )
            for span in vp.get("flagged_voiced_female_spans", []):
                hints.append(
                    {
                        "gate": "voice_profile",
                        "severity": "error",
                        "message": (
                            f"Voiced female vocal span detected at "
                            f"{span['start_s']:.1f}s-{span['end_s']:.1f}s "
                            f"(median F0={span.get('f0_median_hz')} Hz)."
                        ),
                        "suggested_command": (
                            "melos cover-sweep --job job.json (anchor with a verified male reference slice)"
                        ),
                    }
                )
        if len(hints) == before_count:
            hints.append(
                {
                    "gate": "voice_profile",
                    "severity": "error",
                    "message": str(vp.get("detail") or "voice profile gate failed"),
                    "suggested_command": "melos cover-sweep --job job.json",
                }
            )

    reg = gates.get("register", {})
    if reg.get("status") == "fail":
        df0 = float(reg.get("delta_f0_hz", 0.0))
        direction = "brighter/higher" if df0 > 0 else "darker/lower"
        hints.append(
            {
                "gate": "register",
                "severity": "error",
                "message": (
                    f"Vocals shifted {df0:+.1f} Hz ({direction}) vs north star "
                    f"(high-note share delta {reg.get('delta_high_share', 0.0):+.3f})."
                ),
                "suggested_command": (
                    "melos cover-sweep --job job.json (select a register-matched 30s reference slice)"
                ),
            }
        )

    nat = gates.get("vocal_naturalness", {})
    if nat.get("status") == "fail":
        spans = nat.get("flagged_spans", [])
        where = (
            f" First flagged span {spans[0]['start_s']:.1f}s-{spans[0]['end_s']:.1f}s."
            if spans
            else ""
        )
        hints.append(
            {
                "gate": "vocal_naturalness",
                "code": "VOCAL_FORMANT_MISMATCH",
                "severity": "error",
                "action": "forbid_large_dsp_pitch_shift",
                "message": (
                    "Unnatural formant-mismatch ('elf') vocal timbre: a low fundamental with the "
                    "upper formants of a much higher voice, typical of a large formant-frozen DSP "
                    "pitch shift." + where + " Do not pitch-shift with DSP; re-render natively."
                ),
                "suggested_command": (
                    "melos produce job.json --json (native re-render anchored to a low-register reference)"
                ),
            }
        )

    grit = gates.get("backing_grit", {})
    if grit.get("status") == "fail":
        hints.append(
            {
                "gate": "backing_grit",
                "severity": "error",
                "message": (
                    f"Backing 2-6 kHz texture dropped {grit.get('rel_change', 0.0):+.1%} vs north star."
                ),
                "suggested_command": (
                    "melos cover-sweep --job job.json (lower audio_cover_strength or use vocal-only stem splice)"
                ),
            }
        )

    ns = gates.get("north_star_similarity", {})
    if ns.get("status") == "fail":
        hints.append(
            {
                "gate": "north_star_similarity",
                "severity": "error",
                "message": (
                    f"North-star spectral similarity {ns.get('similarity')} fell below "
                    f"{ns.get('min_similarity', 0.85)}."
                ),
                "suggested_command": (
                    "melos cover-sweep --job job.json (raise audio_cover_strength or lock 30s reference_audio)"
                ),
            }
        )

    lyr = gates.get("lyrics", {})
    if lyr.get("status") == "fail":
        for mt in lyr.get("missing_target_words", []):
            hints.append(
                {
                    "gate": "lyrics",
                    "severity": "error",
                    "message": (
                        f"Target word '{mt['expected']}' missed near {mt['approx_time_s']:.2f}s "
                        f"(heard '{mt['heard_near']}')."
                    ),
                    "suggested_command": (
                        f"melos fix-word --word {mt['expected']} --start-s "
                        f"{max(0.0, mt['approx_time_s'] - 1.5):.2f} "
                        f"--end-s {mt['approx_time_s'] + 1.5:.2f}"
                    ),
                }
            )
        if not lyr.get("missing_target_words"):
            hints.append(
                {
                    "gate": "lyrics",
                    "severity": "error",
                    "message": (
                        f"Lyric coverage {lyr.get('coverage', 0.0):.1%} is below threshold "
                        f"{lyr.get('min_coverage', 0.85):.0%}."
                    ),
                    "suggested_command": "melos cover-sweep --job job.json",
                }
            )

    loud = gates.get("loudness", {})
    if loud.get("status") == "fail":
        hints.append(
            {
                "gate": "loudness",
                "severity": "error",
                "message": (
                    f"Loudness/peak out of bounds ({loud.get('integrated_lufs')} LUFS, "
                    f"TP {loud.get('true_peak_dbtp')} dBTP)."
                ),
                "suggested_command": "melos run --job job.json (linear master to target_lufs and -1.0 dBTP)",
            }
        )

    ei = gates.get("edit_integrity", {})
    if ei.get("status") == "fail":
        hints.append(
            {
                "gate": "edit_integrity",
                "severity": "error",
                "message": (
                    f"Audio outside edit window drifted (correlation {ei.get('outside_correlation')})."
                ),
                "suggested_command": "melos fix-word (use vocal-only stem splice so original backing stays untouched)",
            }
        )

    phr = gates.get("phrasing_punch", {})
    if phr.get("status") == "fail":
        for code, hint in zip(phr.get("failure_codes", []), phr.get("remediation", [])):
            hints.append(
                {
                    "gate": "phrasing_punch",
                    "code": code,
                    "severity": "error",
                    "message": f"{phr.get('detail')}. {hint}",
                    "suggested_command": (
                        "melos produce job.json --json (shorten lines to 4-7 words, add rests, "
                        "caption dry staccato drums and flat deadpan delivery, next seed)"
                    ),
                }
            )

    # Catch-all invariant: every failing gate must produce a hint
    hinted_gates = {h["gate"] for h in hints}
    for gate_name, g in gates.items():
        if g.get("status") == "fail" and gate_name not in hinted_gates:
            hints.append(
                {
                    "gate": gate_name,
                    "severity": "error",
                    "message": str(g.get("detail") or f"Gate '{gate_name}' failed"),
                    "suggested_command": "melos qa <audio.wav> --json",
                }
            )

    return hints


def evaluate_audio(
    audio_path: str | Path,
    *,
    vocal_stem: str | Path | None = None,
    backing_stem: str | Path | None = None,
    north_star: str | Path | None = None,
    north_vocal: str | Path | None = None,
    north_backing: str | Path | None = None,
    vocal_profile: str = DEFAULT_VOCAL_PROFILE,
    target_lufs: float = -16.0,
    lufs_tolerance: float = 1.5,
    transcript_words: list[dict[str, Any]] | None = None,
    target_lyrics: str | None = None,
    target_words: list[str] | None = None,
    edit_source: str | Path | None = None,
    edit_window: tuple[float, float] | None = None,
    qa_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run all Tier 1 deterministic gates and return a structured report with hints[]."""
    cfg = dict(qa_config or {})
    effective_vocal_profile = str(cfg.get("vocal_profile", vocal_profile))
    effective_lufs_tol = float(cfg.get("lufs_tolerance", lufs_tolerance))
    max_tp = float(cfg.get("max_true_peak_dbtp", -1.0))

    mix, sr = read_wav(audio_path)
    gates: dict[str, dict[str, Any]] = {}

    gates["loudness"] = check_loudness_clipping(
        audio_path,
        target_lufs=target_lufs,
        tolerance_lufs=effective_lufs_tol,
        max_true_peak_dbtp=max_tp,
    )

    if vocal_stem is not None:
        v_samples, v_sr = read_wav(vocal_stem)
        gates["voice_profile"] = check_voice_profile(
            v_samples, v_sr, vocal_profile=effective_vocal_profile, thresholds=cfg
        )
        nv_samples = read_wav(north_vocal)[0] if north_vocal is not None else None
        gates["register"] = check_register(
            v_samples,
            v_sr,
            north_vocal=nv_samples,
            high_hz=float(cfg.get("register_high_hz", 380.0)),
            max_delta_share=float(cfg.get("register_max_delta_share", 0.05)),
            max_f0_delta_hz=float(cfg.get("register_max_f0_delta_hz", 15.0)),
        )
    else:
        gates["voice_profile"] = check_voice_profile(
            mix, sr, vocal_profile=effective_vocal_profile, thresholds=cfg
        )
        gates["register"] = check_register(mix, sr)

    # Vocal naturalness / formant-mismatch ("elf") gate. Enabled by default;
    # qa.require_natural_vocals=false reports it without failing.
    from melos.naturalness import check_vocal_naturalness

    nat_src, nat_sr = (v_samples, v_sr) if vocal_stem is not None else (mix, sr)
    nat = check_vocal_naturalness(nat_src, nat_sr, cfg)
    if nat["status"] == "fail" and not bool(cfg.get("require_natural_vocals", True)):
        nat["status"] = "reported"
        nat["detail"] += " (require_natural_vocals=false: reported only)"
    gates["vocal_naturalness"] = nat

    # Optional, profile-driven phrasing / percussive-punch gate.
    from melos.phrasing import check_phrasing_and_punch, derive_backing

    phr_vocal, phr_sr = (v_samples, v_sr) if vocal_stem is not None else (mix, sr)
    if backing_stem is not None:
        phr_backing, phr_bsr = read_wav(backing_stem)
        phr_source = "backing_stem"
    else:
        phr_backing, phr_source = derive_backing(mix, v_samples if vocal_stem is not None else None)
        phr_bsr = sr
    gates["phrasing_punch"] = check_phrasing_and_punch(
        phr_vocal,
        phr_sr,
        cfg,
        backing=phr_backing,
        backing_sr=phr_bsr,
        backing_source=phr_source,
    )
    if gates["phrasing_punch"]["status"] == "skipped":
        del gates["phrasing_punch"]

    if backing_stem is not None:
        b_samples, b_sr = read_wav(backing_stem)
        nb_samples = read_wav(north_backing)[0] if north_backing is not None else None
        gates["backing_grit"] = check_backing_grit(
            b_samples,
            b_sr,
            north_backing=nb_samples,
            max_rel_drop=float(cfg.get("backing_max_rel_drop", 0.25)),
        )

    if north_star is not None:
        ns_samples, _ = read_wav(north_star)
        gates["north_star_similarity"] = check_north_star_similarity(
            mix,
            ns_samples,
            sr,
            min_similarity=float(cfg.get("min_north_star_similarity", 0.85)),
        )

    if transcript_words is not None and (target_lyrics or target_words):
        gates["lyrics"] = check_lyrics_alignment(
            transcript_words,
            target_lyrics or " ".join(target_words or []),
            target_words=target_words,
            min_coverage=float(cfg.get("min_lyric_coverage", 0.85)),
        )

    if edit_source is not None and edit_window is not None:
        es_samples, _ = read_wav(edit_source)
        gates["edit_integrity"] = check_edit_integrity(
            es_samples,
            mix,
            sr,
            edit_window[0],
            edit_window[1],
            min_corr=float(cfg.get("edit_min_corr", 0.98)),
        )

    failed = [name for name, g in gates.items() if g.get("status") == "fail"]
    hints = build_prescriptive_hints(gates)
    return {
        "status": "fail" if failed else "pass",
        "overall": "fail" if failed else "pass",
        "failed_gates": failed,
        "vocal_profile": effective_vocal_profile,
        "gates": gates,
        "hints": hints,
    }
