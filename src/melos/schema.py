"""Schemas, validators, and model-policy checks for Melos.

All creative rules (genre, mood, vocal profile, key, tempo, loudness) belong to
the user's song project. Melos defaults are strictly neutral:
qa.vocal_profile defaults to "any".
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

JOB_SCHEMA = "melos-job/1"
PROFILE_SCHEMA = "melos-profile/1"
SONIC_PROFILE_SCHEMA = "melos-sonic-profile/1"
ANALYSIS_SCHEMA = "melos-analysis/1"
PROVENANCE_SCHEMA = "melos-provenance/1"

DEFAULT_VOCAL_PROFILE = "any"
VALID_MODES = frozenset({"text2music", "cover", "repaint"})
VALID_VOCAL_PROFILES = frozenset(
    {"single_female", "single_male", "duet", "any", "instrumental"}
)
VALID_STYLE_GATES = frozenset({"north_star_similarity", "off"})

ALLOWED_JOB_FIELDS = frozenset(
    {
        "schema",
        "job_id",
        "project",
        "track",
        "version",
        "profile",
        "mode",
        "caption",
        "bpm",
        "keyscale",
        "target_lufs",
        "parts",
        "seeds",
        "reference_audio",
        "north_star",
        "audio_cover_strength",
        "inference_steps",
        "shift",
        "variants",
        "splice_bookends",
        "edits",
        "feedback",
        "parent_version",
        "qa",
        "audio_critic",
        "output",
        "notes",
    }
)

REQUIRED_JOB_FIELDS = (
    "schema",
    "job_id",
    "track",
    "version",
    "mode",
    "caption",
    "parts",
    "seeds",
)

ALLOWED_VARIANT_OVERRIDES = frozenset(
    {
        "id",
        "notes",
        "caption",
        "seeds",
        "audio_cover_strength",
        "reference_audio",
        "inference_steps",
        "shift",
        "repainting_start",
        "repainting_end",
        "qa",
    }
)

# Positive-only caption rule: reject common negation phrasings.
NEGATION_RE = re.compile(
    r"\b(?:no|not|without|never|avoid|dont|don't|cannot|can't|zero)\b",
    re.IGNORECASE,
)

# LIC-2: No Meta/Facebook or Google models or derivatives.
BANNED_MODEL_RE = re.compile(
    r"(?:^|[/._\-\s])("
    r"meta(?:[-_ ]?(?:ai|llama|musicgen|audiocraft|demucs))?|"
    r"facebook|fbresearch|wav2vec2?|hubert|musicgen|audiocraft|(?:ht)?demucs|"
    r"google|deepmind|musiclm|lyria|magenta|gemma|wavlm"
    r")(?:$|[/._\-\s0-9])",
    re.IGNORECASE,
)

# OPSEC hygiene patterns for shareable artifacts and manifests.
HOME_PATH_RE = re.compile(
    r"(?:/home/[a-zA-Z0-9._-]+|/Users/[a-zA-Z0-9._-]+|C:\\Users\\[^\\]+)"
)
PRIVATE_IP_RE = re.compile(
    r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3}|"
    r"172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}|"
    r"100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3})\b"
)


def check_model_policy(model_id: str | None) -> str | None:
    """Return an error string if model_id violates LIC-2 (Meta/Google ban)."""
    if not model_id:
        return None
    if BANNED_MODEL_RE.search(model_id):
        return (
            f"model policy violation (LIC-2): '{model_id}' references a banned "
            "Meta/Facebook or Google model or derivative"
        )
    return None


def check_positive_caption(caption: str, field_name: str = "caption") -> list[str]:
    """Validate that a style caption is non-empty and positive-only."""
    errors: list[str] = []
    if not isinstance(caption, str) or not caption.strip():
        return [f"{field_name} must be a non-empty string"]
    m = NEGATION_RE.search(caption)
    if m:
        errors.append(
            f"{field_name} must be positive-only; found negation token '{m.group(0)}'"
        )
    return errors


def _validate_reference_audio(ref: Any, label: str = "reference_audio") -> list[str]:
    errors: list[str] = []
    if ref is None:
        return errors
    if isinstance(ref, str):
        if not ref.strip():
            errors.append(f"{label} string must be non-empty")
        return errors
    if isinstance(ref, dict):
        path = ref.get("path")
        if not isinstance(path, str) or not path.strip():
            errors.append(f"{label}.path must be a non-empty string")
        start_s = ref.get("start_s")
        end_s = ref.get("end_s")
        if start_s is not None and (not isinstance(start_s, (int, float)) or start_s < 0):
            errors.append(f"{label}.start_s must be a non-negative number")
        if end_s is not None and (not isinstance(end_s, (int, float)) or end_s <= 0):
            errors.append(f"{label}.end_s must be a positive number")
        if (
            isinstance(start_s, (int, float))
            and isinstance(end_s, (int, float))
            and end_s <= start_s
        ):
            errors.append(f"{label}.end_s must be greater than start_s")
        return errors
    errors.append(f"{label} must be a path string or {{path, start_s, end_s}} object")
    return errors


def _validate_qa_section(qa: Any, prefix: str = "qa") -> list[str]:
    errors: list[str] = []
    if qa is None:
        return errors
    if not isinstance(qa, dict):
        return [f"{prefix} must be an object"]
    vp = qa.get("vocal_profile", DEFAULT_VOCAL_PROFILE)
    if vp not in VALID_VOCAL_PROFILES:
        errors.append(
            f"{prefix}.vocal_profile '{vp}' invalid; expected one of {sorted(VALID_VOCAL_PROFILES)}"
        )
    sg = qa.get("style_gates")
    if sg is not None and sg not in VALID_STYLE_GATES:
        errors.append(
            f"{prefix}.style_gates '{sg}' invalid; expected one of {sorted(VALID_STYLE_GATES)}"
        )
    mps = qa.get("max_dsp_pitch_shift_semitones")
    if mps is not None and (
        isinstance(mps, bool) or not isinstance(mps, (int, float)) or float(mps) < 0
    ):
        errors.append(f"{prefix}.max_dsp_pitch_shift_semitones must be a non-negative number")
    mc = qa.get("must_contain")
    if mc is not None and (not isinstance(mc, list) or not all(isinstance(w, str) for w in mc)):
        errors.append(f"{prefix}.must_contain must be a list of strings")
    for model_key in ("voice_model", "style_model", "separator_model", "whisper_model", "model"):
        if model_key in qa and isinstance(qa[model_key], str):
            err = check_model_policy(qa[model_key])
            if err:
                errors.append(f"{prefix}.{model_key}: {err}")
    return errors


def validate_job(job: Any, repo_root: Path | None = None) -> list[str]:
    """Validate a melos-job/1 job object. Returns a list of error strings."""
    if not isinstance(job, dict):
        return ["job must be a JSON object"]

    errors: list[str] = []

    unknown = sorted(set(job.keys()) - ALLOWED_JOB_FIELDS)
    if unknown:
        errors.append(f"unknown top-level job fields: {', '.join(unknown)}")

    for req in REQUIRED_JOB_FIELDS:
        if req not in job:
            errors.append(f"missing required field '{req}'")

    if "schema" in job and job["schema"] != JOB_SCHEMA:
        errors.append(f"schema must be '{JOB_SCHEMA}', got '{job['schema']}'")

    mode = job.get("mode")
    if mode is not None and mode not in VALID_MODES:
        errors.append(f"mode '{mode}' invalid; expected one of {sorted(VALID_MODES)}")

    if "caption" in job:
        errors.extend(check_positive_caption(job["caption"], "caption"))

    seeds = job.get("seeds")
    if seeds is not None:
        if not isinstance(seeds, list) or not seeds or not all(
            isinstance(s, int) and not isinstance(s, bool) and s >= 0 for s in seeds
        ):
            errors.append("seeds must be a non-empty list of non-negative integers")

    qa = job.get("qa") or {}
    errors.extend(_validate_qa_section(qa, "qa"))
    vocal_profile = (
        qa.get("vocal_profile", DEFAULT_VOCAL_PROFILE)
        if isinstance(qa, dict)
        else DEFAULT_VOCAL_PROFILE
    )

    if "audio_cover_strength" in job:
        acs = job["audio_cover_strength"]
        if not isinstance(acs, (int, float)) or not (0.0 <= float(acs) <= 1.0):
            errors.append("audio_cover_strength must be a number in [0.0, 1.0]")

    errors.extend(_validate_reference_audio(job.get("reference_audio"), "reference_audio"))

    critic = job.get("audio_critic")
    if critic is not None:
        if not isinstance(critic, dict):
            errors.append("audio_critic must be an object")
        else:
            err = check_model_policy(critic.get("model"))
            if err:
                errors.append(f"audio_critic.model: {err}")

    parts = job.get("parts")
    if parts is not None:
        if not isinstance(parts, list) or not parts:
            errors.append("parts must be a non-empty list")
        else:
            seen_ids: set[str] = set()
            for idx, part in enumerate(parts):
                p_lbl = f"parts[{idx}]"
                if not isinstance(part, dict):
                    errors.append(f"{p_lbl} must be an object")
                    continue
                pid = part.get("id")
                if not isinstance(pid, str) or not pid.strip():
                    errors.append(f"{p_lbl}.id must be a non-empty string")
                elif pid in seen_ids:
                    errors.append(f"duplicate part id '{pid}'")
                else:
                    seen_ids.add(pid)

                if vocal_profile != "instrumental":
                    lyr = part.get("lyrics")
                    if not isinstance(lyr, str) or not lyr.strip():
                        errors.append(
                            f"{p_lbl}.lyrics is required unless qa.vocal_profile is 'instrumental'"
                        )

                if mode in {"cover", "repaint"}:
                    src = part.get("src_audio")
                    if not isinstance(src, str) or not src.strip():
                        errors.append(f"{p_lbl}.src_audio is required for mode '{mode}'")

                if mode == "repaint":
                    rs = part.get("repainting_start")
                    re_ = part.get("repainting_end")
                    if not isinstance(rs, (int, float)) or rs < 0:
                        errors.append(f"{p_lbl}.repainting_start must be a non-negative number")
                    if not isinstance(re_, (int, float)) or (re_ != -1 and re_ <= (rs or 0)):
                        errors.append(
                            f"{p_lbl}.repainting_end must be -1 or greater than repainting_start"
                        )

                if "audio_cover_strength" in part:
                    pacs = part["audio_cover_strength"]
                    if not isinstance(pacs, (int, float)) or not (0.0 <= float(pacs) <= 1.0):
                        errors.append(f"{p_lbl}.audio_cover_strength must be in [0.0, 1.0]")

    variants = job.get("variants")
    if variants is not None:
        if not isinstance(variants, list):
            errors.append("variants must be a list")
        else:
            v_ids: set[str] = set()
            for idx, v in enumerate(variants):
                v_lbl = f"variants[{idx}]"
                if not isinstance(v, dict):
                    errors.append(f"{v_lbl} must be an object")
                    continue
                v_unknown = sorted(set(v.keys()) - ALLOWED_VARIANT_OVERRIDES)
                if v_unknown:
                    errors.append(f"{v_lbl} has unknown override fields: {', '.join(v_unknown)}")
                vid = v.get("id")
                if not isinstance(vid, str) or not vid.strip():
                    errors.append(f"{v_lbl}.id must be a non-empty string")
                elif vid in v_ids:
                    errors.append(f"duplicate variant id '{vid}'")
                else:
                    v_ids.add(vid)
                if "caption" in v:
                    errors.extend(check_positive_caption(v["caption"], f"{v_lbl}.caption"))
                if "reference_audio" in v:
                    errors.extend(_validate_reference_audio(v["reference_audio"], f"{v_lbl}.reference_audio"))
                if "qa" in v:
                    errors.extend(_validate_qa_section(v["qa"], f"{v_lbl}.qa"))

    sb = job.get("splice_bookends")
    if sb is not None:
        if not isinstance(sb, dict):
            errors.append("splice_bookends must be an object")
        else:
            if not isinstance(sb.get("source"), str) or not sb["source"].strip():
                errors.append("splice_bookends.source must be a non-empty string")
            if not isinstance(sb.get("keep"), list):
                errors.append("splice_bookends.keep must be a list")
            if not isinstance(sb.get("replacements"), list):
                errors.append("splice_bookends.replacements must be a list")

    _ = repo_root
    return errors


def validate_profile(profile: Any) -> list[str]:
    """Validate a project/track profile.json object."""
    if not isinstance(profile, dict):
        return ["profile must be a JSON object"]
    errors: list[str] = []
    if "qa" in profile:
        errors.extend(_validate_qa_section(profile["qa"], "qa"))
    if "reference_audio" in profile:
        errors.extend(_validate_reference_audio(profile["reference_audio"], "reference_audio"))
    if "caption" in profile:
        errors.extend(check_positive_caption(profile["caption"], "caption"))
    return errors


def validate_sonic_profile(profile: Any) -> list[str]:
    """Validate a portable Shareable Sonic Profile (melos-sonic-profile/1)."""
    if not isinstance(profile, dict):
        return ["sonic profile must be a JSON object"]
    errors: list[str] = []
    if profile.get("schema") != SONIC_PROFILE_SCHEMA:
        errors.append(f"schema must be '{SONIC_PROFILE_SCHEMA}'")
    name = profile.get("name")
    if not isinstance(name, str) or not name.strip():
        errors.append("name must be a non-empty string")
    errors.extend(check_positive_caption(profile.get("caption_recipe", ""), "caption_recipe"))
    if "qa" in profile:
        errors.extend(_validate_qa_section(profile["qa"], "qa"))

    def _scan_strings(obj: Any, path: str) -> None:
        if isinstance(obj, str):
            if HOME_PATH_RE.search(obj):
                errors.append(f"OPSEC violation at {path}: contains a local home path")
            if PRIVATE_IP_RE.search(obj):
                errors.append(f"OPSEC violation at {path}: contains a private IP address")
        elif isinstance(obj, dict):
            for k, v in obj.items():
                _scan_strings(v, f"{path}.{k}")
        elif isinstance(obj, list):
            for i, v in enumerate(obj):
                _scan_strings(v, f"{path}[{i}]")

    _scan_strings(profile, "$")
    return errors
