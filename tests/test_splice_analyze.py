"""Tests for vocal-only stem splicing, beat-locked gap tightening, and analyze cache."""

from __future__ import annotations

import numpy as np

from melos.analyze import analyze_track
from melos.audio_io import write_wav
from melos.splice import splice_bookends, splice_vocal_stem, tighten_gap


def test_vocal_only_stem_splice_preserves_instrumental_and_zero_clicks() -> None:
    sr = 16000
    n = sr * 4
    t = np.arange(n, dtype=np.float64) / sr

    inst = (0.25 * np.sin(2.0 * np.pi * 110.0 * t)).astype(np.float32)
    src_voc = (0.20 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    src_mix = inst + src_voc

    # Replacement vocal for [1.0, 2.0] with different frequency & amplitude
    patch_t = np.arange(sr, dtype=np.float64) / sr
    patch_voc = (0.05 * np.sin(2.0 * np.pi * 330.0 * patch_t)).astype(np.float32)

    res = splice_vocal_stem(
        src_mix,
        src_voc,
        patch_voc,
        sr,
        start_s=1.0,
        end_s=2.0,
        crossfade_s=0.05,
        match_rms=True,
    )
    out_mix = res["mix"]
    spliced_voc = res["vocal"]

    # Outside [1.0, 2.0] must be bit-identical to src_mix
    assert np.allclose(out_mix[:sr], src_mix[:sr], atol=1e-6)
    assert np.allclose(out_mix[2 * sr :], src_mix[2 * sr :], atol=1e-6)

    # Instrumental exact subtraction holds everywhere
    assert np.allclose(out_mix - spliced_voc, inst, atol=1e-5)

    # RMS match boosted the quieter patch
    assert res["gain_db"] > 6.0

    # Zero-click boundary check (no huge discontinuity)
    assert res["max_boundary_jump"] < 0.05


def test_analyze_track_and_beat_locked_tighten_gap(tmp_path) -> None:
    sr = 16000
    # 2s active + 2.5s silence + 2s active
    t2 = np.arange(sr * 2, dtype=np.float64) / sr
    # Add rhythmic pulses every 0.5s (120 BPM)
    env = 0.5 + 0.5 * (np.sin(2.0 * np.pi * 2.0 * t2) > 0.7)
    active = (0.25 * env * np.sin(2.0 * np.pi * 220.0 * t2)).astype(np.float32)
    silence = np.zeros(int(sr * 2.5), dtype=np.float32)
    track = np.concatenate([active, silence, active])

    wav_path = tmp_path / "north_star.wav"
    write_wav(wav_path, track, sr)

    analysis = analyze_track(wav_path, out_dir=tmp_path)
    assert (tmp_path / "analysis.json").exists()
    assert analysis["schema"] == "melos-analysis/1"
    assert len(analysis["silent_gaps"]) >= 1
    gap = analysis["silent_gaps"][0]
    assert gap["duration_s"] >= 2.0

    tight = tighten_gap(
        track,
        sr,
        gap_start_s=gap["start_s"],
        gap_end_s=gap["end_s"],
        target_gap_s=0.8,
        beats=analysis["beat_grid"]["beats_s"],
        crossfade_s=0.04,
    )
    assert tight["removed_s"] > 1.0
    assert tight["new_duration_s"] < analysis["duration_s"] - 1.0


def test_splice_bookends_keeps_untouched_spans() -> None:
    sr = 16000
    t = np.arange(sr * 3, dtype=np.float64) / sr
    src = (0.2 * np.sin(2.0 * np.pi * 200.0 * t)).astype(np.float32)
    rep_audio = (0.2 * np.sin(2.0 * np.pi * 400.0 * t)).astype(np.float32)
    res = splice_bookends(
        src,
        [{"start_s": 1.0, "end_s": 2.0, "audio": rep_audio, "part_offset_s": 0.0}],
        sr,
        crossfade_s=0.04,
    )
    out = res["audio"]
    assert np.allclose(out[:sr], src[:sr], atol=1e-6)
    assert np.allclose(out[2 * sr :], src[2 * sr :], atol=1e-6)
