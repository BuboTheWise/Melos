"""Beat-aligned bookend splicing, gap tightening, and vocal-only stem splicing.

Vocal-only stem splicing keeps 100% of the original instrumental intact:
    inst_exact = src_mix - src_vocal
    spliced_vocal = crossfade(src_vocal, rms_matched(patch_vocal), [start_s, end_s])
    out_mix = inst_exact + spliced_vocal
"""

from __future__ import annotations

from typing import Any

import numpy as np


def raised_cosine_fade(n_samples: int) -> tuple[np.ndarray, np.ndarray]:
    """Return equal-sum raised-cosine (fade_in, fade_out) curves of length n_samples."""
    if n_samples <= 0:
        empty = np.array([], dtype=np.float32)
        return empty, empty
    t = np.linspace(0.0, np.pi, n_samples, dtype=np.float32)
    fade_in = 0.5 * (1.0 - np.cos(t))
    fade_out = 1.0 - fade_in
    return fade_in, fade_out


def snap_to_beat(t_s: float, beats: list[float] | None) -> float:
    """Snap a timestamp in seconds to the nearest beat timestamp if beats are provided."""
    if not beats:
        return float(t_s)
    arr = np.asarray(beats, dtype=np.float64)
    idx = int(np.argmin(np.abs(arr - t_s)))
    return float(arr[idx])


def _match_shape(a: np.ndarray, ref_ndim: int, ref_channels: int) -> np.ndarray:
    x = np.asarray(a, dtype=np.float32)
    if ref_ndim == 1 and x.ndim == 2:
        return np.mean(x, axis=1, dtype=np.float32)
    if ref_ndim == 2 and x.ndim == 1:
        return np.repeat(x[:, None], ref_channels, axis=1)
    return x


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.asarray(x, dtype=np.float64) ** 2) + 1e-12))


def splice_vocal_stem(
    src_mix: np.ndarray,
    src_vocal: np.ndarray,
    patch_vocal: np.ndarray,
    sr: int,
    start_s: float,
    end_s: float,
    *,
    crossfade_s: float = 0.04,
    match_rms: bool = True,
) -> dict[str, Any]:
    """Splice a repaired vocal phrase over the exact original instrumental stem.

    Leaves src_mix outside [start_s, end_s] bit-identical (zero backing seam).
    """
    mix = np.asarray(src_mix, dtype=np.float32)
    channels = mix.shape[1] if mix.ndim == 2 else 1
    voc = _match_shape(src_vocal, mix.ndim, channels)
    patch = _match_shape(patch_vocal, mix.ndim, channels)

    n = min(len(mix), len(voc))
    mix = mix[:n]
    voc = voc[:n]
    inst_exact = mix - voc

    st = max(0, min(n, int(round(start_s * sr))))
    en = max(st, min(n, int(round(end_s * sr))))
    span_len = en - st
    if span_len <= 0:
        raise ValueError("end_s must be strictly greater than start_s")

    # Fit patch length to span_len
    if len(patch) >= span_len:
        patch_seg = patch[:span_len].copy()
    else:
        pad_shape = (span_len - len(patch),) if mix.ndim == 1 else (span_len - len(patch), channels)
        patch_seg = np.concatenate([patch, np.zeros(pad_shape, dtype=np.float32)], axis=0)

    src_seg = voc[st:en]
    gain = 1.0
    if match_rms:
        p_rms = _rms(patch_seg)
        s_rms = _rms(src_seg)
        if p_rms > 1e-6 and s_rms > 1e-6:
            gain = float(np.clip(s_rms / p_rms, 0.25, 4.0))
            patch_seg = patch_seg * gain

    xf = min(int(round(crossfade_s * sr)), span_len // 2)
    spliced_voc = voc.copy()
    blended = patch_seg.copy()
    if xf > 0:
        fi, fo = raised_cosine_fade(xf)
        if mix.ndim == 2:
            fi = fi[:, None]
            fo = fo[:, None]
        blended[:xf] = src_seg[:xf] * fo + patch_seg[:xf] * fi
        blended[-xf:] = patch_seg[-xf:] * fo + src_seg[-xf:] * fi

    spliced_voc[st:en] = blended
    out_mix = np.clip(inst_exact + spliced_voc, -1.0, 1.0)

    # Measure max sample-to-sample jump right at splice boundaries
    jumps: list[float] = []
    for idx in (st, en):
        if 0 < idx < n:
            jumps.append(float(np.max(np.abs(out_mix[idx] - out_mix[idx - 1]))))
    max_jump = max(jumps) if jumps else 0.0

    return {
        "mix": out_mix,
        "vocal": spliced_voc,
        "inst_exact": inst_exact,
        "start_s": st / sr,
        "end_s": en / sr,
        "gain_db": round(20.0 * float(np.log10(gain)), 2),
        "max_boundary_jump": round(max_jump, 6),
    }


def tighten_gap(
    samples: np.ndarray,
    sr: int,
    gap_start_s: float,
    gap_end_s: float,
    target_gap_s: float,
    *,
    beats: list[float] | None = None,
    crossfade_s: float = 0.04,
) -> dict[str, Any]:
    """Shorten a silent or near-silent break, snapping cut points to beats if given."""
    x = np.asarray(samples, dtype=np.float32)
    gs = snap_to_beat(gap_start_s, beats)
    ge = snap_to_beat(gap_end_s, beats)
    cur_gap = ge - gs
    if cur_gap <= target_gap_s:
        return {
            "audio": x.copy(),
            "removed_s": 0.0,
            "gap_start_s": gs,
            "gap_end_s": ge,
            "new_duration_s": round(len(x) / sr, 3),
        }

    remove_s = cur_gap - target_gap_s
    cut_start_s = gs + target_gap_s * 0.5
    cut_end_s = cut_start_s + remove_s

    c1 = max(0, min(len(x), int(round(cut_start_s * sr))))
    c2 = max(c1, min(len(x), int(round(cut_end_s * sr))))
    xf = min(int(round(crossfade_s * sr)), c1, len(x) - c2)

    if xf > 0:
        fi, fo = raised_cosine_fade(xf)
        if x.ndim == 2:
            fi = fi[:, None]
            fo = fo[:, None]
        left = x[: c1 - xf]
        mid = x[c1 - xf : c1] * fo + x[c2 : c2 + xf] * fi
        right = x[c2 + xf :]
        out = np.concatenate([left, mid, right], axis=0)
    else:
        out = np.concatenate([x[:c1], x[c2:]], axis=0)

    return {
        "audio": out,
        "removed_s": round((len(x) - len(out)) / sr, 4),
        "gap_start_s": round(gs, 3),
        "gap_end_s": round(ge, 3),
        "new_duration_s": round(len(out) / sr, 3),
    }


def splice_bookends(
    source: np.ndarray,
    replacements: list[dict[str, Any]],
    sr: int,
    *,
    crossfade_s: float = 0.05,
    beats: list[float] | None = None,
    match_rms: bool = True,
) -> dict[str, Any]:
    """Replace declared spans of source while keeping all other bookend spans untouched."""
    out = np.asarray(source, dtype=np.float32).copy()
    channels = out.shape[1] if out.ndim == 2 else 1
    applied: list[dict[str, Any]] = []

    for rep in replacements:
        start_s = snap_to_beat(float(rep["start_s"]), beats)
        end_raw = rep.get("end_s")
        end_s = len(out) / sr if end_raw is None else snap_to_beat(float(end_raw), beats)
        part_audio = _match_shape(rep["audio"], out.ndim, channels)
        offset_s = float(rep.get("part_offset_s", 0.0))

        st = max(0, min(len(out), int(round(start_s * sr))))
        en = max(st, min(len(out), int(round(end_s * sr))))
        off = max(0, int(round(offset_s * sr)))
        span_len = en - st
        if span_len <= 0:
            continue

        seg = part_audio[off : off + span_len].copy()
        if len(seg) < span_len:
            pad_shape = (span_len - len(seg),) if out.ndim == 1 else (span_len - len(seg), channels)
            seg = np.concatenate([seg, np.zeros(pad_shape, dtype=np.float32)], axis=0)

        gain = 1.0
        if match_rms:
            s_rms = _rms(out[st:en])
            p_rms = _rms(seg)
            if p_rms > 1e-6 and s_rms > 1e-6:
                gain = float(np.clip(s_rms / p_rms, 0.25, 4.0))
                seg = seg * gain

        xf = min(int(round(crossfade_s * sr)), span_len // 2)
        if xf > 0:
            fi, fo = raised_cosine_fade(xf)
            if out.ndim == 2:
                fi = fi[:, None]
                fo = fo[:, None]
            seg[:xf] = out[st : st + xf] * fo + seg[:xf] * fi
            seg[-xf:] = seg[-xf:] * fo + out[en - xf : en] * fi

        out[st:en] = seg
        applied.append(
            {
                "start_s": round(st / sr, 3),
                "end_s": round(en / sr, 3),
                "gain_db": round(20.0 * float(np.log10(gain)), 2),
            }
        )

    return {"audio": np.clip(out, -1.0, 1.0), "applied": applied}


def guard_splice_pitch_shift(
    semitones: float | None,
    *,
    allow_unsafe_pitch_shift: bool = False,
    qa_config: dict[str, Any] | None = None,
) -> None:
    """Reject splice/repair requests that ask for a DSP pitch shift beyond +/-2 semitones."""
    if semitones is None:
        return
    from melos.pitch_guard import assert_dsp_pitch_shift_allowed

    assert_dsp_pitch_shift_allowed(
        float(semitones), allow_unsafe=allow_unsafe_pitch_shift, qa_config=qa_config
    )
