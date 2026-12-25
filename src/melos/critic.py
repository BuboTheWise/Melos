"""Tier 2 optional local multimodal audio critic (melos-critic/1).

Invokes a local OpenAI-compatible multimodal endpoint (e.g., Qwen2.5-Omni or
Qwen3-Omni) validated against LIC-2 (no Meta/Facebook or Google models).

Invariants:
- Always writes critic.json when out_path is provided.
- Falls back cleanly to a deterministic Tier 1 metric summary when the critic
  endpoint is unreachable, disabled, or returns unparseable output.
- NEVER overrides Tier 1 pass/fail (tier1_overall is preserved verbatim).
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable

from melos.schema import check_model_policy, check_positive_caption

CRITIC_SCHEMA = "melos-critic/1"
DEFAULT_CRITIC_MODEL = "qwen2.5-omni"
DEFAULT_CRITIC_ENDPOINT = "http://127.0.0.1:11434/v1/chat/completions"

Requester = Callable[[str, dict[str, Any], float], dict[str, Any]]


def _default_http_post(url: str, payload: dict[str, Any], timeout_s: float) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _build_fallback_summary(
    tier1_report: dict[str, Any],
    *,
    model: str,
    reason: str,
    tone_anchor: str = "",
) -> dict[str, Any]:
    gates = tier1_report.get("gates") or {}
    failed = list(tier1_report.get("failed_gates") or [])
    tier1_overall = str(tier1_report.get("overall", "fail" if failed else "pass"))
    grit = gates.get("backing_grit") or {}
    vp = gates.get("voice_profile") or {}
    reg = gates.get("register") or {}
    ns = gates.get("north_star_similarity") or {}

    notes: list[str] = [f"Tier 2 critic fallback ({reason}); summary derived from Tier 1 metrics."]
    if failed:
        notes.append(f"Tier 1 failed gates: {', '.join(failed)}.")
    if tone_anchor:
        notes.append(f"Tone anchor reference: {tone_anchor}")

    return {
        "schema": CRITIC_SCHEMA,
        "status": "fallback",
        "fallback_reason": reason,
        "model": model,
        "tier1_overall": tier1_overall,
        "advisory_only": True,
        "texture": grit.get("detail") or "unmeasured",
        "vocal_delivery": vp.get("detail") or "unmeasured",
        "style_drift": ns.get("detail") or reg.get("detail") or "unmeasured",
        "tone_anchor_match": "unverified (critic unavailable)",
        "notes": notes,
        "caption_suggestions": [],
    }


def run_audio_critic(
    tier1_report: dict[str, Any],
    *,
    candidate_path: str | Path,
    north_star_path: str | Path | None = None,
    tone_anchor: str = "",
    model: str = DEFAULT_CRITIC_MODEL,
    endpoint_url: str | None = DEFAULT_CRITIC_ENDPOINT,
    timeout_s: float = 10.0,
    out_path: str | Path | None = None,
    requester: Requester | None = None,
) -> dict[str, Any]:
    """Run optional local multimodal critic and write critic.json.

    Raises ValueError if model violates LIC-2 (Meta/Facebook or Google ban).
    Never overrides Tier 1 pass/fail.
    """
    policy_err = check_model_policy(model)
    if policy_err:
        raise ValueError(policy_err)

    tier1_overall = str(tier1_report.get("overall", "pass"))
    result: dict[str, Any]

    if not endpoint_url:
        result = _build_fallback_summary(
            tier1_report,
            model=model,
            reason="critic endpoint not configured",
            tone_anchor=tone_anchor,
        )
    else:
        prompt_payload = {
            "model": model,
            "temperature": 0.2,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are a local audio production critic. Return JSON with keys: "
                        "texture, vocal_delivery, style_drift, tone_anchor_match, notes (list), "
                        "caption_suggestions (list of positive-only caption phrases). "
                        "You advise only and never override Tier 1 gates."
                    ),
                },
                {
                    "role": "user",
                    "content": json.dumps(
                        {
                            "candidate_file": Path(candidate_path).name,
                            "north_star_file": Path(north_star_path).name if north_star_path else None,
                            "tone_anchor": tone_anchor,
                            "tier1_overall": tier1_overall,
                            "failed_gates": tier1_report.get("failed_gates", []),
                        }
                    ),
                },
            ],
        }
        post_fn = requester or _default_http_post
        try:
            raw = post_fn(endpoint_url, prompt_payload, timeout_s)
            content = (
                raw.get("choices", [{}])[0]
                .get("message", {})
                .get("content", "")
            )
            parsed = json.loads(content) if isinstance(content, str) else dict(content)
            if not isinstance(parsed, dict):
                raise ValueError("critic response content is not a JSON object")

            # Enforce positive-only caption suggestions
            raw_suggestions = parsed.get("caption_suggestions") or []
            clean_suggestions: list[str] = []
            if isinstance(raw_suggestions, list):
                for s in raw_suggestions:
                    if isinstance(s, str) and not check_positive_caption(s, "caption_suggestion"):
                        clean_suggestions.append(s)

            raw_notes = parsed.get("notes") or []
            notes_list = [str(n) for n in raw_notes] if isinstance(raw_notes, list) else [str(raw_notes)]

            result = {
                "schema": CRITIC_SCHEMA,
                "status": "ok",
                "model": model,
                # Invariant: Tier 1 pass/fail is NEVER overridden by critic output.
                "tier1_overall": tier1_overall,
                "advisory_only": True,
                "texture": str(parsed.get("texture", "")),
                "vocal_delivery": str(parsed.get("vocal_delivery", "")),
                "style_drift": str(parsed.get("style_drift", "")),
                "tone_anchor_match": str(parsed.get("tone_anchor_match", "")),
                "notes": notes_list,
                "caption_suggestions": clean_suggestions,
            }
        except (urllib.error.URLError, TimeoutError, OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
            result = _build_fallback_summary(
                tier1_report,
                model=model,
                reason=f"endpoint unavailable ({type(exc).__name__})",
                tone_anchor=tone_anchor,
            )

    if out_path is not None:
        op = Path(out_path)
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    return result
