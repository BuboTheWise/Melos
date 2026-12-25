"""Structured Lyric Intent & Liner Notes helper (intent.md).

Stores the core thesis, cultural/mythological references, stanza-by-stanza
meaning, and listener liner notes alongside a track's lyrics so small local
models stay locked onto the creator's message during lyric revisions.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

REQUIRED_INTENT_SECTIONS = (
    "Core Thesis",
    "Stanza-by-Stanza Breakdown",
    "Liner Notes",
)


def init_lyric_intent(
    track_dir: str | Path,
    *,
    title: str = "Untitled Track",
    thesis: str = "Summarize the central message and emotional arc of this track.",
    overwrite: bool = False,
) -> dict[str, Any]:
    """Create a structured lyrics/intent.md template in track_dir."""
    tdir = Path(track_dir)
    lyrics_dir = tdir / "lyrics"
    lyrics_dir.mkdir(parents=True, exist_ok=True)
    intent_path = lyrics_dir / "intent.md"
    if intent_path.exists() and not overwrite:
        return {"created": False, "path": str(intent_path), "reason": "already exists"}

    template = (
        f"# Lyric Intent & Liner Notes — {title}\n\n"
        f"## Core Thesis\n\n{thesis}\n\n"
        "## Myth, Imagery & Cultural Context\n\n"
        "- Document key metaphors, historical or mythological references, and recurring motifs.\n\n"
        "## Stanza-by-Stanza Breakdown\n\n"
        "- **Verse 1:** Opening premise and imagery.\n"
        "- **Chorus:** Central hook and emotional anchor.\n"
        "- **Bridge:** Turn, tension, or counterpoint.\n\n"
        "## Liner Notes\n\n"
        "Short listener-facing summary of what this song is about.\n"
    )
    intent_path.write_text(template, encoding="utf-8")
    return {"created": True, "path": str(intent_path)}


def validate_lyric_intent(intent_path: str | Path) -> list[str]:
    """Validate that an intent.md file contains all required sections."""
    p = Path(intent_path)
    if not p.exists():
        return [f"intent file not found: {p}"]
    text = p.read_text(encoding="utf-8")
    errors: list[str] = []
    for sec in REQUIRED_INTENT_SECTIONS:
        if f"## {sec}" not in text:
            errors.append(f"missing required section '## {sec}'")
    return errors
