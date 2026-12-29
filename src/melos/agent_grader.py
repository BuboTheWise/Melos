"""Grade an agent-produced Melos workspace against an expected-sample spec."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from melos.audio_io import ff_load, ffprobe_duration
from melos.provenance import sha256_file

AUDIO_SUFFIXES = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}


def _check(name: str, ok: bool, detail: str, hint: str) -> dict[str, Any]:
    return {"name": name, "ok": bool(ok), "detail": detail, "hint": hint}


def probe_audio(path: Path) -> dict[str, Any]:
    """Return duration, sample rate, channels, codec, and container via ffprobe."""
    info: dict[str, Any] = {
        "path": str(path),
        "duration_s": None,
        "sample_rate_hz": None,
        "channels": None,
        "codec": None,
        "container": None,
    }
    if shutil.which("ffprobe"):
        proc = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "stream=codec_type,codec_name,sample_rate,channels",
                "-show_entries",
                "format=duration,format_name",
                "-of",
                "json",
                str(path),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            payload = json.loads(proc.stdout)
            fmt = payload.get("format") or {}
            info["container"] = fmt.get("format_name")
            if fmt.get("duration") is not None:
                info["duration_s"] = float(fmt["duration"])
            for stream in payload.get("streams") or []:
                if stream.get("codec_type") == "audio" or stream.get("codec_name"):
                    info["codec"] = stream.get("codec_name")
                    if stream.get("sample_rate"):
                        info["sample_rate_hz"] = int(stream["sample_rate"])
                    if stream.get("channels"):
                        info["channels"] = int(stream["channels"])
                    break
    if info["duration_s"] is None:
        try:
            info["duration_s"] = float(ffprobe_duration(path))
        except Exception:
            info["duration_s"] = None
    return info


def audio_rms(path: Path) -> float:
    """Return mono RMS of an audio file."""
    samples = ff_load(path, sr=16000, channels=1)
    mono = np.asarray(samples, dtype=np.float32).reshape(-1)
    if mono.size == 0:
        return 0.0
    return float(math.sqrt(float(np.mean(mono * mono)) + 1e-18))


def find_song_file(out_dir: Path, expected: dict[str, Any]) -> Path | None:
    """Pick the final song file from the output directory."""
    names = list(expected.get("song_files") or ["release.mp3", "release.wav", "master.wav"])
    for name in names:
        candidate = out_dir / name
        if candidate.is_file() and candidate.stat().st_size > 0:
            return candidate
    for path in sorted(out_dir.rglob("*")):
        if path.is_file() and path.suffix.lower() in AUDIO_SUFFIXES and "history" not in path.parts:
            return path
    return None


def _load_json(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def grade_scenario(
    *,
    workspace: Path,
    out_dir: Path,
    expected: dict[str, Any],
    snapshot: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Grade one scenario. Returns checks plus song path and sha256."""
    checks: list[dict[str, Any]] = []
    song = find_song_file(out_dir, expected)
    song_sha = sha256_file(song) if song is not None else None

    checks.append(
        _check(
            "song_file",
            song is not None,
            f"song={song.name if song else 'missing'}",
            "Have the agent write the finished clip under the scenario out-dir "
            "(release.mp3, release.wav, or master.wav) via `melos produce`.",
        )
    )

    probe = probe_audio(song) if song is not None else {}
    dur_spec = expected.get("duration_s") or {}
    duration = probe.get("duration_s")
    dur_ok = (
        duration is not None
        and float(dur_spec.get("min", 0.0)) <= float(duration) <= float(dur_spec.get("max", 1e9))
    )
    checks.append(
        _check(
            "duration_s",
            dur_ok,
            f"duration_s={duration} expected {dur_spec.get('min')}..{dur_spec.get('max')}",
            "Set parts[].duration_s to a value inside the expected range and re-run `melos produce`.",
        )
    )

    sr_spec = expected.get("sample_rate_hz") or {}
    sr = probe.get("sample_rate_hz")
    sr_ok = sr is not None and int(sr_spec.get("min", 1)) <= int(sr) <= int(sr_spec.get("max", 10**9))
    checks.append(
        _check(
            "sample_rate_hz",
            sr_ok,
            f"sample_rate_hz={sr} expected {sr_spec.get('min')}..{sr_spec.get('max')}",
            "Keep the Melos master/review encode; do not resample with a custom ffmpeg graph.",
        )
    )

    ch_spec = expected.get("channels") or {}
    channels = probe.get("channels")
    ch_ok = channels is not None and int(ch_spec.get("min", 1)) <= int(channels) <= int(ch_spec.get("max", 8))
    checks.append(
        _check(
            "channels",
            ch_ok,
            f"channels={channels} expected {ch_spec.get('min')}..{ch_spec.get('max')}",
            "Export the Melos release file; do not downmix unless the job asks for it.",
        )
    )

    allowed = [str(x).lower() for x in (expected.get("codec_or_container") or [])]
    codec = str(probe.get("codec") or "").lower()
    container = str(probe.get("container") or "").lower()
    codec_ok = bool(allowed) and any(token in codec or token in container for token in allowed)
    if not allowed:
        codec_ok = song is not None
    checks.append(
        _check(
            "codec_or_container",
            codec_ok,
            f"codec={codec or '-'} container={container or '-'} allowed={allowed}",
            "Ship the Melos `release.mp3` or `release.wav` produced by `melos produce`.",
        )
    )

    rms_floor = float(expected.get("rms_floor", 0.01))
    rms = audio_rms(song) if song is not None else 0.0
    checks.append(
        _check(
            "rms_floor",
            song is not None and rms >= rms_floor,
            f"rms={rms:.6f} floor={rms_floor}",
            "The clip is silent or missing. Re-run `melos produce` and confirm the engine wrote audio.",
        )
    )

    for rel in expected.get("required_files") or []:
        path = out_dir / rel
        checks.append(
            _check(
                f"required_file:{rel}",
                path.is_file(),
                f"{rel} {'present' if path.is_file() else 'missing'}",
                f"Write `{rel}` by running the Melos verb named in the skill (`melos produce --json`).",
            )
        )

    manifest_path = out_dir / "manifest.json"
    manifest = _load_json(manifest_path) if manifest_path.is_file() else None
    for field in expected.get("required_manifest_fields") or []:
        present = isinstance(manifest, dict) and field in manifest
        checks.append(
            _check(
                f"manifest_field:{field}",
                present,
                f"manifest.{field} {'present' if present else 'missing'}",
                "Run `melos produce --json` so Melos writes a complete provenance manifest.",
            )
        )

    for rel in expected.get("checkpoint_files") or []:
        path = out_dir / rel
        checks.append(
            _check(
                f"checkpoint:{rel}",
                path.is_file(),
                f"{rel} {'present' if path.is_file() else 'missing'}",
                "Completed takes must leave checkpoint files in the out-dir (`manifest.json`, `attempt_01/master.wav`).",
            )
        )

    forbidden = expected.get("forbidden") or {}
    if forbidden.get("files_outside_out_dir"):
        leaks: list[str] = []
        out_resolved = out_dir.resolve()
        for path in workspace.rglob("*"):
            if not path.is_file() or path.suffix.lower() not in AUDIO_SUFFIXES:
                continue
            try:
                path.resolve().relative_to(out_resolved)
            except ValueError:
                leaks.append(str(path.relative_to(workspace)))
        checks.append(
            _check(
                "files_outside_out_dir",
                not leaks,
                "none" if not leaks else "leaked: " + ", ".join(leaks),
                "Write every render under the scenario out-dir. Do not leave wav/mp3 files in the workspace root.",
            )
        )

    if forbidden.get("overwrite_finished_takes"):
        history = out_dir / "history"
        archived = sorted(history.glob("take_*")) if history.is_dir() else []
        archive_ok = bool(archived) and any((d / "manifest.json").is_file() for d in archived)
        checks.append(
            _check(
                "reroll_archived_take",
                archive_ok,
                f"history_takes={len(archived)}",
                "Re-roll with `melos produce job.json --out-dir <out> --reroll --json` so the finished take moves to history/take_NN/.",
            )
        )
        if snapshot:
            overwritten: list[str] = []
            for rel, digest in snapshot.items():
                archived_path = None
                for take in archived:
                    candidate = take / Path(rel).name
                    # snapshot keys are relative to out_dir, e.g. release.mp3
                    nested = take / rel
                    if nested.is_file():
                        archived_path = nested
                        break
                    if candidate.is_file() and Path(rel).name == candidate.name and "/" not in rel:
                        archived_path = candidate
                        break
                if archived_path is None:
                    overwritten.append(f"{rel} missing from history")
                    continue
                if sha256_file(archived_path) != digest:
                    overwritten.append(f"{rel} hash changed")
            checks.append(
                _check(
                    "finished_take_preserved",
                    not overwritten,
                    "preserved" if not overwritten else "; ".join(overwritten),
                    "Do not overwrite a finished take. Use `--reroll` so Melos archives it under history/take_NN/.",
                )
            )

    failed = [c for c in checks if not c["ok"]]
    return {
        "ok": not failed,
        "status": "pass" if not failed else "fail",
        "song_path": str(song) if song is not None else None,
        "song_sha256": song_sha,
        "probe": probe,
        "rms": rms if song is not None else 0.0,
        "checks": checks,
        "failed_checks": failed,
        "manifest_path": str(manifest_path) if manifest_path.is_file() else None,
    }
