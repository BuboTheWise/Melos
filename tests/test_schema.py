"""Tests for Melos schemas, validators, and LIC-2 model policy."""

from __future__ import annotations

import pytest

from melos.schema import (
    DEFAULT_VOCAL_PROFILE,
    JOB_SCHEMA,
    SONIC_PROFILE_SCHEMA,
    check_model_policy,
    validate_job,
    validate_profile,
    validate_sonic_profile,
)


def _valid_job() -> dict:
    return {
        "schema": JOB_SCHEMA,
        "job_id": "example-001",
        "track": "01-sample-track",
        "version": "v1",
        "mode": "text2music",
        "caption": "warm acoustic guitar, intimate studio room, steady brushed snare",
        "parts": [{"id": "main", "lyrics": "[Verse 1]\nWalking down the quiet road"}],
        "seeds": [42, 101],
    }


def test_valid_job_and_neutral_default() -> None:
    assert DEFAULT_VOCAL_PROFILE == "any"
    assert validate_job(_valid_job()) == []


def test_rejects_unknown_fields() -> None:
    job = _valid_job()
    job["surprise_field"] = 123
    errs = validate_job(job)
    assert any("unknown top-level job fields" in e for e in errs)


def test_rejects_caption_negations() -> None:
    job = _valid_job()
    job["caption"] = "acoustic folk, no drums, without reverb"
    errs = validate_job(job)
    assert any("positive-only" in e for e in errs)


def test_cover_and_repaint_require_src_audio() -> None:
    for mode in ("cover", "repaint"):
        job = _valid_job()
        job["mode"] = mode
        errs = validate_job(job)
        assert any("src_audio is required" in e for e in errs)


def test_instrumental_allows_empty_lyrics() -> None:
    job = _valid_job()
    job["qa"] = {"vocal_profile": "instrumental"}
    job["parts"] = [{"id": "main"}]
    assert validate_job(job) == []


@pytest.mark.parametrize(
    "bad_model",
    [
        "facebook/wav2vec2-base-960h",
        "meta-llama/Llama-3",
        "google/musiclm-large",
        "microsoft/wavlm-base",
        "hubert-large-ll60k",
        "htdemucs_ft",
        "audiocraft-musicgen-medium",
    ],
)
def test_rejects_meta_and_google_models(bad_model: str) -> None:
    assert check_model_policy(bad_model) is not None
    job = _valid_job()
    job["qa"] = {"voice_model": bad_model}
    errs = validate_job(job)
    assert any("LIC-2" in e for e in errs)


def test_allows_non_meta_google_models() -> None:
    assert check_model_policy("bs-roformer-viperx-1297") is None
    assert check_model_policy("Qwen/Qwen2.5-Omni-7B") is None
    assert check_model_policy("faster-whisper-large-v3-turbo") is None


def test_profile_and_sonic_profile_validation() -> None:
    assert validate_profile({"qa": {"vocal_profile": "duet"}, "caption": "warm folk duet"}) == []
    sp = {
        "schema": SONIC_PROFILE_SCHEMA,
        "name": "warm-indie-folk",
        "caption_recipe": "warm acoustic fingerpicking, close mic room tone",
        "qa": {"vocal_profile": "any"},
    }
    assert validate_sonic_profile(sp) == []

    sp_bad_path = dict(sp, description="exported from " + "/" + "home/" + "alice/music")
    assert any("OPSEC" in e for e in validate_sonic_profile(sp_bad_path))

    sp_bad_ip = dict(sp, description="rendered on " + ".".join(["192", "168", "1", "55"]))
    assert any("OPSEC" in e for e in validate_sonic_profile(sp_bad_ip))
