"""Tests for Melos Tier 1 QA gate, whispered formant check, and prescriptive hints."""

from __future__ import annotations

import numpy as np

from melos.audio_io import write_wav
from melos.qa import (
    build_prescriptive_hints,
    check_backing_grit,
    check_edit_integrity,
    check_lyrics_alignment,
    check_register,
    check_voice_profile,
    evaluate_audio,
)


def _synth_voiced(f0_hz: float, duration_s: float = 3.0, sr: int = 16000) -> np.ndarray:
    t = np.arange(int(duration_s * sr), dtype=np.float64) / sr
    # Rich harmonic stack so autocorrelation F0 is clean
    y = (
        0.5 * np.sin(2.0 * np.pi * f0_hz * t)
        + 0.25 * np.sin(2.0 * np.pi * 2.0 * f0_hz * t)
        + 0.15 * np.sin(2.0 * np.pi * 3.0 * f0_hz * t)
    )
    return (0.3 * y).astype(np.float32)


def _synth_whisper(formants_hz: tuple[float, float, float], duration_s: float = 3.0, sr: int = 16000) -> np.ndarray:
    """Synthesize whispered/unvoiced speech using a cascaded all-pole vocal-tract model."""
    rng = np.random.default_rng(7)
    n = int(duration_s * sr)
    noise = rng.standard_normal(n)
    n_fft = 1 << (n - 1).bit_length()
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    z_inv = np.exp(-1j * 2.0 * np.pi * freqs / sr)
    h = np.ones_like(z_inv, dtype=np.complex128)
    for fc, bw in zip(formants_hz, (90.0, 110.0, 140.0)):
        r = np.exp(-np.pi * bw / sr)
        theta = 2.0 * np.pi * fc / sr
        a1 = -2.0 * r * np.cos(theta)
        a2 = r * r
        h = h / (1.0 + a1 * z_inv + a2 * (z_inv**2))
    y = np.fft.irfft(np.fft.rfft(noise, n=n_fft) * h, n=n_fft)[:n]
    y = y / (np.max(np.abs(y)) + 1e-9) * 0.25
    return y.astype(np.float32)


def test_voiced_profile_detection_and_neutral_default() -> None:
    sr = 16000
    male = _synth_voiced(115.0, duration_s=3.0, sr=sr)
    female = _synth_voiced(235.0, duration_s=3.0, sr=sr)

    # Neutral default ("any") reports only and never fails
    rep_any = check_voice_profile(male, sr)
    assert rep_any["status"] == "reported"

    assert check_voice_profile(female, sr, vocal_profile="single_female")["status"] == "pass"
    assert check_voice_profile(male, sr, vocal_profile="single_female")["status"] == "fail"
    assert check_voice_profile(male, sr, vocal_profile="single_male")["status"] == "pass"
    assert check_voice_profile(male, sr, vocal_profile="instrumental")["status"] == "skipped"

    duet = np.concatenate([female, male])
    assert check_voice_profile(duet, sr, vocal_profile="duet")["status"] == "pass"


def test_whispered_unvoiced_male_formants_caught_and_hinted() -> None:
    sr = 16000
    # Adult male whispered formants (longer vocal tract -> lower F1/F2/F3)
    whisper_male = _synth_whisper((450.0, 1100.0, 2150.0), duration_s=3.0, sr=sr)
    # Adult female whispered formants (shorter vocal tract -> higher F1/F2/F3)
    whisper_female = _synth_whisper((620.0, 1950.0, 3100.0), duration_s=3.0, sr=sr)

    res_male = check_voice_profile(whisper_male, sr, vocal_profile="single_female")
    assert res_male["status"] == "fail"
    assert res_male["whispered_male_windows"] >= 1
    assert len(res_male["flagged_whispered_male_spans"]) >= 1

    hints = build_prescriptive_hints({"voice_profile": res_male})
    assert any("Whispered/unvoiced male formant" in h["message"] for h in hints)
    assert any("melos fix-word" in h["suggested_command"] for h in hints)

    res_female = check_voice_profile(whisper_female, sr, vocal_profile="single_female")
    assert res_female["status"] == "pass"


def test_register_grit_lyrics_and_edit_integrity_hints() -> None:
    sr = 16000
    ref_v = _synth_voiced(200.0, duration_s=2.0, sr=sr)
    bright_v = _synth_voiced(420.0, duration_s=2.0, sr=sr)
    reg = check_register(bright_v, sr, north_vocal=ref_v)
    assert reg["status"] == "fail"

    t = np.arange(sr * 2, dtype=np.float64) / sr
    gritty = (0.2 * np.sin(2 * np.pi * 3500 * t) + 0.1 * np.sin(2 * np.pi * 200 * t)).astype(np.float32)
    soft = (0.02 * np.sin(2 * np.pi * 3500 * t) + 0.3 * np.sin(2 * np.pi * 200 * t)).astype(np.float32)
    grit = check_backing_grit(soft, sr, north_backing=gritty)
    assert grit["status"] == "fail"

    words = [
        {"word": "walking", "start": 0.5, "end": 0.9},
        {"word": "down", "start": 1.0, "end": 1.2},
        {"word": "the", "start": 1.3, "end": 1.4},
        {"word": "spade", "start": 1.5, "end": 1.9},
    ]
    lyr = check_lyrics_alignment(words, "walking down the street", target_words=["street"])
    assert lyr["status"] == "fail"
    assert lyr["missing_target_words"][0]["expected"] == "street"

    hints = build_prescriptive_hints({"register": reg, "backing_grit": grit, "lyrics": lyr})
    assert len(hints) >= 3
    assert any("melos fix-word --word street" in h["suggested_command"] for h in hints)

    # Edit integrity: outside [0.5, 1.0] untouched -> pass
    cand = ref_v.copy()
    cand[int(0.5 * sr) : int(1.0 * sr)] *= -1.0
    assert check_edit_integrity(cand, ref_v, sr, 0.5, 1.0)["status"] == "pass"


def test_evaluate_audio_end_to_end(tmp_path) -> None:
    sr = 16000
    wav = tmp_path / "cand.wav"
    sig = _synth_voiced(220.0, duration_s=2.0, sr=sr)
    write_wav(wav, sig, sr)
    report = evaluate_audio(wav, vocal_profile="any", target_lufs=-16.0, lufs_tolerance=12.0)
    assert report["vocal_profile"] == "any"
    assert "gates" in report and "hints" in report
