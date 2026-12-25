"""Portable Shareable Sonic Profiles (melos-sonic-profile/1).

Lets creators share a "sound" cleanly—caption recipe, acoustic baselines
(F0/register/grit/loudness), optional CC0 or self-recorded <=30s reference
slice, and optional lyric intent template—without shipping copyrighted audio
or personal metadata.

Supports both standalone sonic-profile.json and verifiable .melos-profile.zip
bundles with SHA-256 integrity checks and strict OPSEC / LIC-2 scanning.
"""

from __future__ import annotations

import hashlib
import json
import re
import zipfile
from pathlib import Path
from typing import Any

from melos.audio_io import read_wav
from melos.schema import (
    DEFAULT_VOCAL_PROFILE,
    HOME_PATH_RE,
    PRIVATE_IP_RE,
    SONIC_PROFILE_SCHEMA,
    check_model_policy,
    validate_sonic_profile,
)

SONIC_BUNDLE_SCHEMA = "melos-sonic-bundle/1"
MAX_REFERENCE_SLICE_S = 30.0
ALLOWED_SLICE_LICENSES = frozenset(
    {
        "CC0-1.0",
        "CC-BY-4.0",
        "CC-BY-SA-4.0",
        "MIT",
        "Apache-2.0",
        "Unlicense",
    }
)
PRIVATE_HOST_RE = re.compile(
    r"\b[a-z0-9-]+\.(?:local|internal|lan|home\.arpa|tail[a-z0-9-]+\.ts\.net)\b",
    re.IGNORECASE,
)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _scan_text_opsec_and_policy(text: str, label: str = "profile") -> list[str]:
    """Check serialized text for OPSEC leaks (home paths, private IPs/hosts) or banned models."""
    errors: list[str] = []
    if HOME_PATH_RE.search(text):
        errors.append(f"OPSEC violation in {label}: local home path detected")
    if PRIVATE_IP_RE.search(text):
        errors.append(f"OPSEC violation in {label}: private IP address detected")
    if PRIVATE_HOST_RE.search(text):
        errors.append(f"OPSEC violation in {label}: private hostname detected")
    err = check_model_policy(text)
    if err:
        errors.append(f"{label}: {err}")
    return errors


def _anonymize_analysis(adata: dict[str, Any]) -> dict[str, Any]:
    """Return an OPSEC-safe subset of analysis.json suitable for public sharing."""
    return {
        "schema": adata.get("schema", "melos-analysis/1"),
        "duration_s": adata.get("duration_s"),
        "sample_rate": adata.get("sample_rate"),
        "beat_grid": adata.get("beat_grid") or {},
        "baselines": adata.get("baselines") or {},
    }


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
    """Export a validated, OPSEC-clean portable Sonic Profile JSON."""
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
    errors.extend(_scan_text_opsec_and_policy(json.dumps(profile), "sonic-profile.json"))
    if errors:
        raise ValueError("Invalid sonic profile: " + "; ".join(errors))

    if out_path is not None:
        op = Path(out_path)
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(json.dumps(profile, indent=2) + "\n", encoding="utf-8")

    return profile


def export_sonic_profile_bundle(
    *,
    name: str,
    caption_recipe: str,
    bundle_path: str | Path,
    analysis_path: str | Path | None = None,
    vocal_profile: str = DEFAULT_VOCAL_PROFILE,
    target_lufs: float = -16.0,
    license_spdx: str = "CC0-1.0",
    reference_slice_path: str | Path | None = None,
    reference_slice_license: str | None = None,
    intent_template_path: str | Path | None = None,
    description: str = "",
) -> dict[str, Any]:
    """Package a portable .melos-profile.zip bundle with SHA-256 manifest & OPSEC checks."""
    members: dict[str, bytes] = {}
    baselines: dict[str, Any] = {}
    bpm: float | None = None

    if analysis_path is not None:
        raw_analysis = json.loads(Path(analysis_path).read_text(encoding="utf-8"))
        anon_analysis = _anonymize_analysis(raw_analysis)
        anon_text = json.dumps(anon_analysis, indent=2) + "\n"
        opsec_errs = _scan_text_opsec_and_policy(anon_text, "analysis.json")
        if opsec_errs:
            raise ValueError("; ".join(opsec_errs))
        baselines = dict(anon_analysis.get("baselines") or {})
        bpm = (anon_analysis.get("beat_grid") or {}).get("bpm")
        members["analysis.json"] = anon_text.encode("utf-8")

    ref_meta: dict[str, Any] | None = None
    if reference_slice_path is not None:
        sp = Path(reference_slice_path)
        if not sp.exists():
            raise FileNotFoundError(f"reference slice not found: {sp}")
        slice_lic = (reference_slice_license or license_spdx or "").strip()
        if not slice_lic:
            raise ValueError("reference slice requires an explicit SPDX license field")
        samples, sr = read_wav(sp)
        dur_s = round(len(samples) / float(sr), 3)
        if dur_s > MAX_REFERENCE_SLICE_S + 0.05:
            raise ValueError(
                f"reference slice duration {dur_s:.2f}s exceeds {MAX_REFERENCE_SLICE_S:.1f}s limit"
            )
        slice_bytes = sp.read_bytes()
        slice_sha = _sha256_bytes(slice_bytes)
        slice_name = sp.name
        members[slice_name] = slice_bytes
        ref_meta = {
            "filename": slice_name,
            "duration_s": dur_s,
            "sha256": slice_sha,
            "license": slice_lic,
        }

    if intent_template_path is not None:
        itp = Path(intent_template_path)
        it_text = itp.read_text(encoding="utf-8")
        it_errs = _scan_text_opsec_and_policy(it_text, "intent-template.md")
        if it_errs:
            raise ValueError("; ".join(it_errs))
        members["intent-template.md"] = it_text.encode("utf-8")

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
        "reference_slice": ref_meta,
    }

    errors = validate_sonic_profile(profile)
    errors.extend(_scan_text_opsec_and_policy(json.dumps(profile), "sonic-profile.json"))
    if errors:
        raise ValueError("Invalid sonic profile bundle: " + "; ".join(errors))

    profile_bytes = (json.dumps(profile, indent=2) + "\n").encode("utf-8")
    members["sonic-profile.json"] = profile_bytes

    manifest = {
        "schema": SONIC_BUNDLE_SCHEMA,
        "profile_name": name,
        "license": license_spdx,
        "files": {fname: _sha256_bytes(content) for fname, content in sorted(members.items())},
    }
    manifest_bytes = (json.dumps(manifest, indent=2) + "\n").encode("utf-8")

    bp = Path(bundle_path)
    bp.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(bp, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fname, content in sorted(members.items()):
            zf.writestr(fname, content)
        zf.writestr("bundle-manifest.json", manifest_bytes)

    return {
        "bundle_path": str(bp),
        "profile_name": name,
        "license": license_spdx,
        "files": sorted(list(members.keys()) + ["bundle-manifest.json"]),
        "reference_slice": ref_meta,
    }


def import_sonic_profile_bundle(
    bundle_path: str | Path,
    dest_dir: str | Path,
) -> dict[str, Any]:
    """Verify SHA-256 and OPSEC rules on a .melos-profile.zip bundle and extract it."""
    bp = Path(bundle_path)
    if not bp.exists():
        raise FileNotFoundError(f"bundle not found: {bp}")

    with zipfile.ZipFile(bp, "r") as zf:
        names = zf.namelist()
        for n in names:
            if n.startswith("/") or ".." in Path(n).parts:
                raise ValueError(f"unsafe path in bundle: '{n}'")
        if "bundle-manifest.json" not in names or "sonic-profile.json" not in names:
            raise ValueError("bundle missing required bundle-manifest.json or sonic-profile.json")

        manifest = json.loads(zf.read("bundle-manifest.json").decode("utf-8"))
        if manifest.get("schema") != SONIC_BUNDLE_SCHEMA:
            raise ValueError(f"unsupported bundle schema: {manifest.get('schema')}")

        expected_files = manifest.get("files") or {}
        if not isinstance(expected_files, dict) or "sonic-profile.json" not in expected_files:
            raise ValueError("bundle-manifest.json missing files digest map")

        # Verify every listed file's SHA-256 before writing anything to disk
        verified_bytes: dict[str, bytes] = {}
        for fname, expected_sha in expected_files.items():
            if fname not in names:
                raise ValueError(f"bundle missing file listed in manifest: '{fname}'")
            raw = zf.read(fname)
            actual_sha = _sha256_bytes(raw)
            if actual_sha != expected_sha:
                raise ValueError(
                    f"SHA-256 mismatch for '{fname}': expected {expected_sha}, got {actual_sha}"
                )
            verified_bytes[fname] = raw

    profile_text = verified_bytes["sonic-profile.json"].decode("utf-8")
    opsec_errs = _scan_text_opsec_and_policy(profile_text, "sonic-profile.json")
    if opsec_errs:
        raise ValueError("Bundle failed OPSEC/policy check: " + "; ".join(opsec_errs))

    data = json.loads(profile_text)
    errors = validate_sonic_profile(data)
    if errors:
        raise ValueError("Invalid sonic profile in bundle: " + "; ".join(errors))

    ref = data.get("reference_slice")
    extracted_slice: str | None = None
    if isinstance(ref, dict):
        rname = str(ref.get("filename", ""))
        rsha = ref.get("sha256")
        if rname:
            if rname not in verified_bytes:
                raise ValueError(f"reference_slice '{rname}' missing from verified bundle")
            if rsha and _sha256_bytes(verified_bytes[rname]) != rsha:
                raise ValueError(f"reference_slice '{rname}' SHA-256 mismatch")
            extracted_slice = rname

    if "intent-template.md" in verified_bytes:
        it_errs = _scan_text_opsec_and_policy(
            verified_bytes["intent-template.md"].decode("utf-8"), "intent-template.md"
        )
        if it_errs:
            raise ValueError("Bundle intent-template.md failed OPSEC check: " + "; ".join(it_errs))

    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)

    project_profile: dict[str, Any] = {
        "sonic_profile_name": data["name"],
        "caption": data["caption_recipe"],
        "bpm": data.get("bpm"),
        "target_lufs": data.get("target_lufs", -16.0),
        "baselines": data.get("baselines", {}),
        "qa": data.get("qa", {"vocal_profile": DEFAULT_VOCAL_PROFILE}),
    }
    if extracted_slice:
        project_profile["reference_audio"] = extracted_slice

    out_file = dest / "profile.json"
    out_file.write_text(json.dumps(project_profile, indent=2) + "\n", encoding="utf-8")

    extracted_files = [out_file.name]
    if extracted_slice:
        (dest / extracted_slice).write_bytes(verified_bytes[extracted_slice])
        extracted_files.append(extracted_slice)
    if "analysis.json" in verified_bytes:
        (dest / "analysis.json").write_bytes(verified_bytes["analysis.json"])
        extracted_files.append("analysis.json")
    if "intent-template.md" in verified_bytes:
        (dest / "intent-template.md").write_bytes(verified_bytes["intent-template.md"])
        extracted_files.append("intent-template.md")

    return {
        "imported_name": data["name"],
        "profile_file": out_file.name,
        "extracted_files": extracted_files,
        "vocal_profile": project_profile["qa"].get("vocal_profile", DEFAULT_VOCAL_PROFILE),
    }


def import_sonic_profile(
    profile_path: str | Path,
    dest_dir: str | Path,
) -> dict[str, Any]:
    """Validate a portable Sonic Profile (.json or .melos-profile.zip) and import into dest_dir."""
    p = Path(profile_path)
    if p.suffix.lower() == ".zip" or p.name.endswith(".melos-profile.zip"):
        return import_sonic_profile_bundle(p, dest_dir)

    raw_text = p.read_text(encoding="utf-8")
    opsec_errs = _scan_text_opsec_and_policy(raw_text, p.name)
    if opsec_errs:
        raise ValueError("Invalid sonic profile: " + "; ".join(opsec_errs))

    data = json.loads(raw_text)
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
