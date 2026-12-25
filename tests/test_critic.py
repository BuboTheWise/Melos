"""Tests for Tier 2 optional local multimodal critic (Issue #5)."""

from __future__ import annotations

import json
import urllib.error

import pytest

from melos.critic import CRITIC_SCHEMA, run_audio_critic


def test_critic_mocked_endpoint_and_tier1_invariant(tmp_path) -> None:
    tier1_fail = {
        "status": "fail",
        "overall": "fail",
        "failed_gates": ["voice_profile"],
        "gates": {
            "voice_profile": {"status": "fail", "detail": "male whisper detected"},
            "backing_grit": {"status": "pass", "detail": "grit +1.2% vs north star"},
        },
        "hints": [],
    }

    def fake_post(url, payload, timeout_s):
        return {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "texture": "crunchy guitars intact",
                                "vocal_delivery": "whispered bridge drifted low",
                                "style_drift": "minimal",
                                "tone_anchor_match": "strong overall",
                                "notes": ["Repair whispered bridge at 42-46s"],
                                "caption_suggestions": [
                                    "intimate airy alto whisper",
                                    "no male voice",  # negation must be filtered out
                                ],
                            }
                        )
                    }
                }
            ]
        }

    out = tmp_path / "critic.json"
    res = run_audio_critic(
        tier1_fail,
        candidate_path=tmp_path / "cand.wav",
        tone_anchor="dark acoustic rock",
        model="qwen2.5-omni",
        endpoint_url="http://127.0.0.1:11434/v1/chat/completions",
        out_path=out,
        requester=fake_post,
    )
    assert out.exists()
    assert res["schema"] == CRITIC_SCHEMA
    assert res["status"] == "ok"
    assert res["advisory_only"] is True
    # Invariant: Tier 1 fail MUST stay fail even if critic notes are positive
    assert res["tier1_overall"] == "fail"
    assert res["caption_suggestions"] == ["intimate airy alto whisper"]


def test_critic_unreachable_fallback_writes_critic_json(tmp_path) -> None:
    tier1_pass = {
        "status": "pass",
        "overall": "pass",
        "failed_gates": [],
        "gates": {"voice_profile": {"status": "reported", "detail": "vocal_profile=any"}},
        "hints": [],
    }

    def failing_post(url, payload, timeout_s):
        raise urllib.error.URLError("connection refused")

    out = tmp_path / "critic.json"
    res = run_audio_critic(
        tier1_pass,
        candidate_path=tmp_path / "cand.wav",
        model="qwen3-omni",
        endpoint_url="http://127.0.0.1:11434/v1/chat/completions",
        out_path=out,
        requester=failing_post,
    )
    assert out.exists()
    loaded = json.loads(out.read_text(encoding="utf-8"))
    assert loaded["status"] == "fallback"
    assert loaded["tier1_overall"] == "pass"
    assert loaded["advisory_only"] is True


def test_critic_enforces_lic2_model_ban(tmp_path) -> None:
    tier1 = {"status": "pass", "overall": "pass", "failed_gates": [], "gates": {}}
    for banned in ("facebook/wav2vec2-base", "meta-llama/llama-3", "google/gemma-2b"):
        with pytest.raises(ValueError, match="LIC-2"):
            run_audio_critic(
                tier1,
                candidate_path=tmp_path / "cand.wav",
                model=banned,
                endpoint_url=None,
            )
