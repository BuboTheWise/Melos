"""Tests for full melos analyze north-star cache, LIC-2 enforcement, and CLI reuse."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest

from melos.analyze import analyze_track, separate_stems
from melos.audio_io import write_wav
from melos.cli import main as cli_main


def _make_track_with_gap(sr: int = 16000) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    t1 = np.arange(sr * 2, dtype=np.float64) / sr
    voc_part = (0.18 * np.sin(2.0 * np.pi * 240.0 * t1)).astype(np.float32)
    back_part = (0.16 * np.sin(2.0 * np.pi * 110.0 * t1)).astype(np.float32)
    gap = np.zeros(int(sr * 2.2), dtype=np.float32)
    voc = np.concatenate([voc_part, gap, voc_part])
    back = np.concatenate([back_part, gap, back_part])
    mix = voc + back
    return mix, voc, back


def test_analyze_caches_stems_transcript_and_hits_sha256_cache(tmp_path: Path) -> None:
    sr = 16000
    mix, voc, back = _make_track_with_gap(sr)
    audio_p = tmp_path / "north_star.wav"
    write_wav(audio_p, mix, sr)
    cache_dir = tmp_path / "cache"

    sep_calls = 0
    tr_calls = 0

    def mock_sep(audio_path: Path, stems_dir: Path, model_name: str):
        nonlocal sep_calls
        sep_calls += 1
        vp = stems_dir / "vocals.wav"
        bp = stems_dir / "backing.wav"
        write_wav(vp, voc, sr)
        write_wav(bp, back, sr)
        return vp, bp

    def mock_tr(audio_path: Path, model_name: str):
        nonlocal tr_calls
        tr_calls += 1
        words = [
            {"word": "hello", "start": 0.2, "end": 0.6},
            {"word": "ember", "start": 0.7, "end": 1.1},
        ]
        lines = [{"start": 0.2, "end": 1.1, "text": "hello ember"}]
        return words, lines

    rep = analyze_track(
        audio_p,
        out_dir=cache_dir,
        separate=True,
        transcribe=True,
        separator_fn=mock_sep,
        transcriber_fn=mock_tr,
    )
    assert rep["cache_hit"] is False
    assert sep_calls == 1
    assert tr_calls == 1
    assert (cache_dir / "stems" / "vocals.wav").is_file()
    assert (cache_dir / "stems" / "backing.wav").is_file()
    assert (cache_dir / "lines.json").is_file()
    assert (cache_dir / "lines.srt").is_file()
    assert (cache_dir / "lines.words.json").is_file()
    assert (cache_dir / "analysis.json").is_file()

    # OPSEC: analysis.json stores strictly relative filenames, zero absolute paths
    raw_json = (cache_dir / "analysis.json").read_text(encoding="utf-8")
    assert str(tmp_path) not in raw_json
    assert not re.search(r"/home/[a-zA-Z0-9._-]+", raw_json)
    assert rep["stems"]["vocals"] == "stems/vocals.wav"
    assert rep["transcript"]["lines_srt"] == "lines.srt"
    assert len(rep["silent_gaps"]) == 1
    assert "suggested_cut_start_s" in rep["silent_gaps"][0]
    assert "f1_median_hz" in rep["sections"][0]

    # Second run hits SHA-256 cache without re-running separator or whisper
    rep2 = analyze_track(
        audio_p,
        out_dir=cache_dir,
        separate=True,
        transcribe=True,
        separator_fn=mock_sep,
        transcriber_fn=mock_tr,
    )
    assert rep2["cache_hit"] is True
    assert sep_calls == 1
    assert tr_calls == 1

    # force=True bypasses cache
    rep3 = analyze_track(
        audio_p,
        out_dir=cache_dir,
        separate=True,
        transcribe=True,
        force=True,
        separator_fn=mock_sep,
        transcriber_fn=mock_tr,
    )
    assert rep3["cache_hit"] is False
    assert sep_calls == 2
    assert tr_calls == 2


def test_banned_separator_models_refused_lic2(tmp_path: Path, capsys) -> None:
    sr = 16000
    audio_p = tmp_path / "a.wav"
    write_wav(audio_p, np.zeros(sr, dtype=np.float32), sr)

    for banned in ("htdemucs", "demucs", "facebook/demucs", "google/magenta"):
        with pytest.raises(ValueError, match="LIC-2"):
            separate_stems(audio_p, tmp_path / "out", model_name=banned)

    rc = cli_main(
        ["analyze", str(audio_p), "--out-dir", str(tmp_path / "cli_out"), "--separator-model", "htdemucs", "--json"]
    )
    assert rc == 2
    err = json.loads(capsys.readouterr().out)
    assert err["ok"] is False
    assert "LIC-2" in err["error"]


def test_cli_cache_reuse_in_qa_fix_word_and_tighten_gap(tmp_path: Path, capsys) -> None:
    sr = 16000
    mix, voc, back = _make_track_with_gap(sr)
    audio_p = tmp_path / "track.wav"
    patch_p = tmp_path / "patch_voc.wav"
    write_wav(audio_p, mix, sr)
    write_wav(patch_p, voc * 0.9, sr)

    cache_dir = tmp_path / "cache"
    analyze_track(
        audio_p,
        out_dir=cache_dir,
        separate=True,
        transcribe=True,
        separator_fn=lambda _a, sd, _m: (
            write_wav(sd / "vocals.wav", voc, sr),
            write_wav(sd / "backing.wav", back, sr),
        ),
        transcriber_fn=lambda _a, _m: (
            [{"word": "ember", "start": 0.5, "end": 0.9}],
            [{"start": 0.5, "end": 0.9, "text": "ember"}],
        ),
    )
    analysis_json = cache_dir / "analysis.json"

    # 1. melos qa --analysis reuses cached stems and words
    rc_qa = cli_main(["qa", str(audio_p), "--analysis", str(analysis_json), "--target-word", "ember", "--json"])
    qa_out = json.loads(capsys.readouterr().out)
    assert qa_out["used_cached_analysis"] is True
    assert qa_out["gates"]["lyrics"]["status"] == "pass"
    assert rc_qa in (0, 2)

    # 2. melos fix-word --word ember --analysis (no --src-vocal needed!)
    fixed_out = tmp_path / "fixed.wav"
    rc_fw = cli_main(
        [
            "fix-word",
            "--src-mix",
            str(audio_p),
            "--patch-vocal",
            str(patch_p),
            "--word",
            "ember",
            "--analysis",
            str(analysis_json),
            "--out",
            str(fixed_out),
            "--json",
        ]
    )
    assert rc_fw == 0
    fw_out = json.loads(capsys.readouterr().out)
    assert fw_out["ok"] is True
    assert fw_out["used_cached_analysis"] is True
    assert fw_out["analysis_sha256_match"] is True
    assert fixed_out.is_file()

    # 3. melos tighten-gap --analysis reuses beat_grid & silent_gaps
    tight_out = tmp_path / "tight.wav"
    rc_tg = cli_main(
        [
            "tighten-gap",
            str(audio_p),
            "--analysis",
            str(analysis_json),
            "--out",
            str(tight_out),
            "--json",
        ]
    )
    assert rc_tg == 0
    tg_out = json.loads(capsys.readouterr().out)
    assert tg_out["ok"] is True
    assert tg_out["used_cached_analysis"] is True
    assert tg_out["analysis_sha256_match"] is True
    assert tg_out["removed_s"] > 0.5
