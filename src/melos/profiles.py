"""Portable Shareable Sonic Profiles (melos-sonic-profile/1).

Lets creators share a "sound" cleanly—caption recipe, acoustic baselines
(F0/register/grit/loudness), and optional CC0 or self-recorded 30s reference
metadata—without shipping copyrighted audio or personal metadata.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from melos.schema import (
    DEFAULT_VOCAL_PROFILE,
    SONIC_PROFILE_SCHEMA,
    validate_sonic_profile,
)


def export_sonic_profile(
    *,
    name: str,
    caption_recipe: str,
    analysis_path: str | Path | None = None,
    vocal_profile: str = DEFAULT_VOCAL_PROFILE,
    target_lufs: float = -16.0,
    license_spdx: str = "CC0-1.0",
    reference_slice_name: str | None = None,
    description: str = "",
    out_path: str | Path | None = None,
) -> dict[str, Any]:
    """Export a validated, OPSEC-clean portable Sonic Profile."""
    baselines: dict[str, Any] = {}
    bpm: float | None = None
    if analysis_path is not None:
        adata = json.loads(Path(analysis_path).read_text(encoding="utf-8"))
        baselines = dict(adata.get("baselines") or {})
        bpm = (adata.get("beat_grid") or {}).get("bpm")

    profile: dict[str, Any] = {
        "schema": SONIC_PROFILE_SCHEMA,
        "name": name,
        "description": description,
        "license": license_spdx,
        "caption_recipe": caption_recipe,
        "bpm": bpm,
        "target_lufs": target_lufs,
        "baselines": baselines,
        "qa": {
            "vocal_profile": vocal_profile,
            "style_gates": "north_star_similarity",
        },
        "reference_slice": (
            {"filename": Path(reference_slice_name).name, "duration_s": 30.0}
            if reference_slice_name
            else None
        ),
    }

    errors = validate_sonic_profile(profile)
    if errors:
        raise ValueError("Invalid sonic profile: " + "; ".join(errors))

    if out_path is not None:
        op = Path(out_path)
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(json.dumps(profile, indent=2) + "\n", encoding="utf-8")

    return profile


def import_sonic_profile(
    profile_path: str | Path,
    dest_dir: str | Path,
) -> dict[str, Any]:
    """Validate a portable Sonic Profile and write a project profile.json into dest_dir."""
    data = json.loads(Path(profile_path).read_text(encoding="utf-8"))
    errors = validate_sonic_profile(data)
    if errors:
        raise ValueError("Invalid sonic profile: " + "; ".join(errors))

    project_profile: dict[str, Any] = {
        "sonic_profile_name": data["name"],
        "caption": data["caption_recipe"],
        "bpm": data.get("bpm"),
        "target_lufs": data.get("target_lufs", -16.0),
        "baselines": data.get("baselines", {}),
        "qa": data.get("qa", {"vocal_profile": DEFAULT_VOCAL_PROFILE}),
    }

    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)
    out_file = dest / "profile.json"
    out_file.write_text(json.dumps(project_profile, indent=2) + "\n", encoding="utf-8")
    return {
        "imported_name": data["name"],
        "profile_file": out_file.name,
        "vocal_profile": project_profile["qa"].get("vocal_profile", DEFAULT_VOCAL_PROFILE),
    }
