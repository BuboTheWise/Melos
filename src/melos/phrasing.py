"""Phrasing and percussive-punch QA for sharp, clipped, rest-heavy vocal styles.

Some styles depend on short, clipped vocal phrases, real rests between lines,
flat chant-like pitch inside each phrase, and a backing track driven by dry
percussive drums rather than a sustained low-end wash. A continuous, bouncy,
sing-song delivery fails those styles even when register and lyrics pass.

The gate is optional and profile-driven. It runs only when at least one of
these `qa.*` limits is set (a job config or a style profile can set them):

- `qa.max_voiced_duty`: fail `VOCAL_TOO_CONTINUOUS` when the voiced share of
  the vocal span exceeds this (for example 0.72).
- `qa.max_median_phrase_s`: fail `PHRASE_TOO_LONG` when the median active
  phrase is longer than this many seconds (for example 2.2).
- `qa.max_within_phrase_semitones`: fail `MELODY_TOO_BOUNCY` when the median
  within-phrase pitch span (p90 minus p10, in semitones) exceeds this
  (for example 2.5).
- `qa.min_backing_percussive_ratio`: fail `BACKING_NOT_PERCUSSIVE` when the
  backing percussive-to-harmonic energy ratio is below this (for example 0.28).

Definitions (pure numpy, deterministic):

- Frames are 40 ms with a 20 ms hop. A frame is active when its level is
  within 30 dB of the 95th-percentile frame level (never below -55 dBFS), and
  voiced when it is active and has a clear autocorrelation pitch.
- Voiced duty = voiced frames / frames between the first and last active
  vocal frame, so leading and trailing silence do not change it.
- A phrase is a run of voiced frames; unvoiced gaps up to
  `phrase_bridge_gap_s` (default 0.15 s) inside a line are bridged, and runs
  shorter than `phrase_min_s` (default 0.2 s) are ignored.
- Within-phrase span = p90 - p10 of 12*log2(F0 / phrase median F0).
- Backing percussive/harmonic ratio = energy of the percussive component over
  energy of the harmonic component after median-filter harmonic/percussive
  separation (kernel 31) of the STFT magnitude. The backing is the separated
  backing stem when given, otherwise the mix minus the vocal stem, otherwise
  the mix.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from melos.audio_io import to_mono
from melos.qa import estimate_f0_autocorr

FAILURE_VOCAL_TOO_CONTINUOUS = "VOCAL_TOO_CONTINUOUS"
FAILURE_PHRASE_TOO_LONG = "PHRASE_TOO_LONG"
FAILURE_MELODY_TOO_BOUNCY = "MELODY_TOO_BOUNCY"
FAILURE_BACKING_NOT_PERCUSSIVE = "BACKING_NOT_PERCUSSIVE"

PHRASING_LIMIT_KEYS = (
    "max_voiced_duty",
    "max_median_phrase_s",
    "max_within_phrase_semitones",
    "min_backing_percussive_ratio",
)

DEFAULT_PHRASING_SETTINGS: dict[str, float] = {
    "phrase_bridge_gap_s": 0.15,
    "phrase_min_s": 0.2,
}

REMEDIATION_HINTS: dict[str, str] = {
    FAILURE_VOCAL_TOO_CONTINUOUS: (
        "The vocal sings almost continuously. Shorten lyric lines to 4-7 words, add "
        "instrumental rests between lines, and tighten the caption toward clipped phrases "
        "with space between lines."
    ),
    FAILURE_PHRASE_TOO_LONG: (
        "Vocal phrases run too long. Split long lines into short 4-7 word bursts separated "
        "by rests, and ask for short clipped phrasing in the caption."
    ),
    FAILURE_MELODY_TOO_BOUNCY: (
        "Pitch moves too much inside phrases (sing-song melody). Tighten the caption toward "
        "flat deadpan chant-like delivery on a steady pitch, and keep lines short."
    ),
    FAILURE_BACKING_NOT_PERCUSSIVE: (
        "The backing lacks percussive punch. Tighten the caption toward dry staccato "
        "mechanical drums, tight punchy bass, and short distorted guitar stabs."
    ),
}


def phrasing_gate_enabled(cfg: dict[str, Any] | None) -> bool:
    if not cfg:
        return False
    if cfg.get("phrasing_gate") is False:
        return False
    return any(cfg.get(k) is not None for k in PHRASING_LIMIT_KEYS) or cfg.get("phrasing_gate") is True


def _frame_track(
    vocal: np.ndarray, sr: int, frame_s: float = 0.04, hop_s: float = 0.02
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mono = to_mono(vocal).astype(np.float64)
    fn = max(int(frame_s * sr), 256)
    hp = max(int(hop_s * sr), 128)
    n = (len(mono) - fn) // hp + 1 if len(mono) >= fn else 0
    if n <= 0:
        return np.zeros(0, dtype=bool), np.full(0, np.nan)
    rms = np.empty(n)
    f0 = np.full(n, np.nan)
    for i in range(n):
        fr = mono[i * hp : i * hp + fn]
        rms[i] = float(np.sqrt(np.mean(fr**2)))
        f, _ = estimate_f0_autocorr(fr, sr)
        if f is not None:
            f0[i] = f
    db = 20.0 * np.log10(rms + 1e-12)
    floor = max(float(np.percentile(db, 95)) - 30.0, -55.0)
    active = db > floor
    voiced = active & ~np.isnan(f0)
    return voiced, f0, active


def _bridge_gaps(voiced: np.ndarray, gap_frames: int) -> np.ndarray:
    v = voiced.copy()
    n = len(v)
    i = 0
    while i < n:
        if not v[i]:
            j = i
            while j < n and not v[j]:
                j += 1
            if i > 0 and j < n and (j - i) <= gap_frames:
                v[i:j] = True
            i = j
        else:
            i += 1
    return v


def measure_phrasing(
    vocal: np.ndarray,
    sr: int,
    *,
    bridge_gap_s: float = 0.15,
    min_phrase_s: float = 0.2,
    hop_s: float = 0.02,
) -> dict[str, Any]:
    """Measure voiced duty, phrase durations, and within-phrase pitch spans."""
    voiced, f0, active = _frame_track(vocal, sr, hop_s=hop_s)
    if len(voiced) == 0 or not active.any():
        return {
            "voiced_duty": None,
            "median_phrase_s": None,
            "median_within_phrase_semitones": None,
            "phrase_count": 0,
        }
    idx = np.where(active)[0]
    span = voiced[idx[0] : idx[-1] + 1]
    duty = float(np.mean(span))

    bridged = _bridge_gaps(voiced, int(round(bridge_gap_s / hop_s)))
    durations: list[float] = []
    spans: list[float] = []
    n = len(bridged)
    i = 0
    while i < n:
        if bridged[i]:
            j = i
            while j < n and bridged[j]:
                j += 1
            dur = (j - i) * hop_s
            if dur >= min_phrase_s:
                seg = f0[i:j]
                seg = seg[~np.isnan(seg)]
                if len(seg) >= 3:
                    st = 12.0 * np.log2(seg / float(np.median(seg)))
                    spans.append(float(np.percentile(st, 90) - np.percentile(st, 10)))
                else:
                    spans.append(0.0)
                durations.append(dur)
            i = j
        else:
            i += 1
    return {
        "voiced_duty": round(duty, 4),
        "median_phrase_s": round(float(np.median(durations)), 3) if durations else None,
        "median_within_phrase_semitones": round(float(np.median(spans)), 3) if spans else None,
        "phrase_count": len(durations),
    }


def _median_filter(a: np.ndarray, k: int, axis: int) -> np.ndarray:
    from numpy.lib.stride_tricks import sliding_window_view

    pad = k // 2
    pw = [(0, 0)] * a.ndim
    pw[axis] = (pad, pad)
    ap = np.pad(a, pw, mode="constant")
    return np.median(sliding_window_view(ap, k, axis=axis), axis=-1)


def backing_percussive_ratio(
    backing: np.ndarray, sr: int, *, n_fft: int = 2048, hop: int = 512, kernel: int = 31
) -> float | None:
    """Percussive / harmonic energy ratio from median-filter HPSS."""
    y = to_mono(backing).astype(np.float64)
    if len(y) < n_fft * 2 or float(np.max(np.abs(y))) < 1e-6:
        return None
    yp = np.pad(y, n_fft // 2, mode="constant")
    count = (len(yp) - n_fft) // hop + 1
    idx = np.arange(n_fft)[None, :] + hop * np.arange(count)[:, None]
    frames = yp[idx] * np.hanning(n_fft + 1)[:-1]
    S = np.abs(np.fft.rfft(frames, axis=1)).T
    H = _median_filter(S, kernel, 1)
    P = _median_filter(S, kernel, 0)
    pp = P**2
    hh = H**2
    mask_p = pp / (pp + hh + 1e-12)
    mask_h = hh / (pp + hh + 1e-12)
    ep = float(np.sum((S * mask_p) ** 2))
    eh = float(np.sum((S * mask_h) ** 2))
    if eh <= 1e-18:
        return None
    return ep / eh


def derive_backing(mix: np.ndarray, vocal: np.ndarray | None) -> tuple[np.ndarray, str]:
    """Backing stem estimate: mix minus vocal when shapes allow, else the mix."""
    if vocal is not None:
        m = np.asarray(mix, dtype=np.float64)
        v = np.asarray(vocal, dtype=np.float64)
        if m.ndim == 1 and v.ndim == 2:
            v = v.mean(axis=1)
        if m.ndim == 2 and v.ndim == 1:
            v = np.repeat(v[:, None], m.shape[1], axis=1)
        n = min(len(m), len(v))
        if n > 0:
            return m[:n] - v[:n], "mix_minus_vocal"
    return np.asarray(mix), "mix"


def check_phrasing_and_punch(
    vocal: np.ndarray,
    vocal_sr: int,
    cfg: dict[str, Any] | None,
    *,
    backing: np.ndarray | None = None,
    backing_sr: int | None = None,
    backing_source: str = "backing_stem",
) -> dict[str, Any]:
    """Run the optional phrasing / punch gate and return a gate result."""
    cfg = dict(cfg or {})
    if not phrasing_gate_enabled(cfg):
        return {
            "gate": "phrasing_punch",
            "status": "skipped",
            "failure_codes": [],
            "detail": "phrasing gate disabled (no qa phrasing limits set)",
        }
    bridge = float(cfg.get("phrase_bridge_gap_s", DEFAULT_PHRASING_SETTINGS["phrase_bridge_gap_s"]))
    min_phrase = float(cfg.get("phrase_min_s", DEFAULT_PHRASING_SETTINGS["phrase_min_s"]))
    m = measure_phrasing(vocal, vocal_sr, bridge_gap_s=bridge, min_phrase_s=min_phrase)
    codes: list[str] = []
    problems: list[str] = []
    limits: dict[str, float] = {}

    def _limit(key: str) -> float | None:
        val = cfg.get(key)
        if val is None:
            return None
        limits[key] = float(val)
        return float(val)

    lim = _limit("max_voiced_duty")
    if lim is not None and m["voiced_duty"] is not None and m["voiced_duty"] > lim:
        codes.append(FAILURE_VOCAL_TOO_CONTINUOUS)
        problems.append(f"voiced duty {m['voiced_duty']:.2f} > {lim:.2f}")
    lim = _limit("max_median_phrase_s")
    if lim is not None and m["median_phrase_s"] is not None and m["median_phrase_s"] > lim:
        codes.append(FAILURE_PHRASE_TOO_LONG)
        problems.append(f"median phrase {m['median_phrase_s']:.2f}s > {lim:.2f}s")
    lim = _limit("max_within_phrase_semitones")
    if (
        lim is not None
        and m["median_within_phrase_semitones"] is not None
        and m["median_within_phrase_semitones"] > lim
    ):
        codes.append(FAILURE_MELODY_TOO_BOUNCY)
        problems.append(
            f"within-phrase pitch span {m['median_within_phrase_semitones']:.2f} st > {lim:.2f} st"
        )
    ratio = None
    lim = _limit("min_backing_percussive_ratio")
    if lim is not None:
        if backing is not None:
            ratio = backing_percussive_ratio(backing, int(backing_sr or vocal_sr))
        if ratio is not None and ratio < lim:
            codes.append(FAILURE_BACKING_NOT_PERCUSSIVE)
            problems.append(f"backing percussive/harmonic ratio {ratio:.3f} < {lim:.3f}")

    result: dict[str, Any] = {
        "gate": "phrasing_punch",
        "status": "fail" if codes else "pass",
        "failure_codes": codes,
        "voiced_duty": m["voiced_duty"],
        "median_phrase_s": m["median_phrase_s"],
        "median_within_phrase_semitones": m["median_within_phrase_semitones"],
        "phrase_count": m["phrase_count"],
        "backing_percussive_ratio": round(ratio, 4) if ratio is not None else None,
        "backing_source": backing_source if ratio is not None else None,
        "limits": limits,
        "remediation": [REMEDIATION_HINTS[c] for c in codes],
    }
    result["detail"] = (
        "phrasing/punch out of bounds: " + "; ".join(problems)
        if codes
        else "phrasing and percussive punch within profile limits"
    )
    return result
