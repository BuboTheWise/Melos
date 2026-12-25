"""Pre-calculated north-star analysis cache (melos analyze).

Runs once per north star and writes a compact analysis.json containing:
- Beat grid (estimated BPM + beat timestamps)
- Silent / near-silent gap map (for melos tighten-gap)
- Per-section vocal F0, high-note share, formants, and backing grit baselines
- Cached word timestamps (when Whisper is installed or supplied)

Subsequent melos fix-word, melos tighten-gap, and melos qa calls reuse this
cache so 16 GB APUs and small ~9B models never re-analyze the north star.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from melos.audio_io import read_wav, to_mono
from melos.provenance import sha256_file
from melos.qa import analyze_vocal_windows, check_backing_grit, check_register
from melos.schema import ANALYSIS_SCHEMA


def estimate_beat_grid(samples: np.ndarray, sr: int) -> dict[str, Any]:
    """Estimate BPM and beat timestamps using pure-numpy onset strength autocorrelation."""
    mono = to_mono(samples)
    hop = max(int(0.02 * sr), 128)
    win = hop * 2
    n_frames = max(0, (len(mono) - win) // hop)
    if n_frames < 16:
        return {"bpm": None, "beats_s": []}

    energies = np.array(
        [float(np.mean(mono[i * hop : i * hop + win] ** 2)) for i in range(n_frames)],
        dtype=np.float64,
    )
    onset = np.maximum(0.0, np.diff(np.log1p(energies * 1e4), prepend=0.0))
    onset -= float(np.mean(onset))
    fps = sr / hop

    min_lag = max(1, int(round(fps * 60.0 / 180.0)))
    max_lag = min(len(onset) - 1, int(round(fps * 60.0 / 60.0)))
    if max_lag <= min_lag:
        return {"bpm": None, "beats_s": []}

    ac = np.correlate(onset, onset, mode="full")[len(onset) - 1 :]
    best_lag = min_lag + int(np.argmax(ac[min_lag : max_lag + 1]))
    period_s = best_lag / fps
    bpm = 60.0 / max(period_s, 1e-6)

    # Anchor phase to strongest early onset within first beat period
    first_window = max(1, int(round(period_s * fps)))
    phase_s = float(np.argmax(onset[:first_window])) / fps
    duration_s = len(mono) / sr
    beats = []
    t = phase_s
    while t < duration_s:
        beats.append(round(t, 3))
        t += period_s

    return {"bpm": round(bpm, 1), "beats_s": beats}


def detect_silent_gaps(
    samples: np.ndarray,
    sr: int,
    *,
    silence_thresh_db: float = -38.0,
    min_gap_s: float = 0.75,
) -> list[dict[str, float]]:
    """Find contiguous low-energy silent/near-silent breaks in audio."""
    mono = to_mono(samples)
    hop = max(int(0.05 * sr), 128)
    n_frames = max(0, len(mono) // hop)
    if n_frames == 0:
        return []

    dbs = []
    for i in range(n_frames):
        seg = mono[i * hop : (i + 1) * hop]
        rms = float(np.sqrt(np.mean(seg**2) + 1e-12))
        dbs.append(20.0 * float(np.log10(rms + 1e-12)))

    gaps: list[dict[str, float]] = []
    in_gap = False
    gap_start = 0
    for i, db in enumerate(dbs):
        if db <= silence_thresh_db:
            if not in_gap:
                in_gap = True
                gap_start = i
        else:
            if in_gap:
                dur = (i - gap_start) * hop / sr
                if dur >= min_gap_s:
                    gaps.append(
                        {
                            "start_s": round(gap_start * hop / sr, 3),
                            "end_s": round(i * hop / sr, 3),
                            "duration_s": round(dur, 3),
                            "mean_db": round(float(np.mean(dbs[gap_start:i])), 2),
                        }
                    )
                in_gap = False
    return gaps


def analyze_track(
    audio_path: str | Path,
    *,
    out_dir: str | Path | None = None,
    vocal_stem: str | Path | None = None,
    backing_stem: str | Path | None = None,
    words: list[dict[str, Any]] | None = None,
    section_len_s: float = 15.0,
) -> dict[str, Any]:
    """Compute and optionally cache analysis.json for a north star or track."""
    p = Path(audio_path)
    mix, sr = read_wav(p)
    channels = mix.shape[1] if mix.ndim == 2 else 1
    duration_s = round(len(mix) / sr, 3)

    beat_grid = estimate_beat_grid(mix, sr)
    silent_gaps = detect_silent_gaps(mix, sr)

    voc_samples = read_wav(vocal_stem)[0] if vocal_stem is not None else mix
    back_samples = read_wav(backing_stem)[0] if backing_stem is not None else mix

    reg = check_register(voc_samples, sr)
    grit = check_backing_grit(back_samples, sr)
    windows = analyze_vocal_windows(voc_samples, sr)

    # Group into fixed-length section summaries for compact caching
    sections: list[dict[str, Any]] = []
    t = 0.0
    sec_idx = 0
    while t < duration_s:
        sec_end = min(duration_s, t + section_len_s)
        sec_wins = [w for w in windows if t <= w["start_s"] < sec_end]
        f0s = [w["f0_median_hz"] for w in sec_wins if w.get("f0_median_hz") is not None]
        f2s = [w["f2_hz"] for w in sec_wins if w.get("f2_hz") is not None]
        f3s = [w["f3_hz"] for w in sec_wins if w.get("f3_hz") is not None]
        cens = [w["centroid_hz"] for w in sec_wins if w.get("centroid_hz") is not None]
        sections.append(
            {
                "id": f"sec-{sec_idx:02d}",
                "start_s": round(t, 2),
                "end_s": round(sec_end, 2),
                "f0_median_hz": round(float(np.median(f0s)), 1) if f0s else None,
                "f2_median_hz": round(float(np.median(f2s)), 1) if f2s else None,
                "f3_median_hz": round(float(np.median(f3s)), 1) if f3s else None,
                "centroid_hz": round(float(np.median(cens)), 1) if cens else None,
                "whispered_windows": sum(1 for w in sec_wins if w.get("is_whispered")),
            }
        )
        t = sec_end
        sec_idx += 1

    analysis: dict[str, Any] = {
        "schema": ANALYSIS_SCHEMA,
        "audio_file": p.name,
        "audio_sha256": sha256_file(p),
        "duration_s": duration_s,
        "sample_rate": sr,
        "channels": channels,
        "beat_grid": beat_grid,
        "silent_gaps": silent_gaps,
        "baselines": {
            "median_f0_hz": reg.get("median_f0_hz"),
            "high_note_share": reg.get("high_note_share"),
            "grit_2k_6k_share": grit.get("grit_2k_6k_share"),
            "backing_flatness": grit.get("flatness"),
        },
        "sections": sections,
        "words": list(words or []),
    }

    if out_dir is not None:
        od = Path(out_dir)
        od.mkdir(parents=True, exist_ok=True)
        out_path = od / "analysis.json"
        out_path.write_text(json.dumps(analysis, indent=2) + "\n", encoding="utf-8")
        analysis["analysis_path"] = out_path.name

    return analysis
