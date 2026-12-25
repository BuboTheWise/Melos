"""Starter Style Library: curated portable Sonic Profiles and batch style sweeps.

The built-in library ships inside the installed package at
`melos/data/styles/*.json`, so `pip install melos` includes every style.
Each style is a song-agnostic `melos-sonic-profile/1` document described
purely by musical and acoustic traits, with a positive-only caption and a
neutral `qa.vocal_profile` of "any" (the instrumental style uses
"instrumental"). Song projects apply their own vocal constraint with
`--vocal-profile`.

`melos profile list` browses styles; `melos style-sweep` builds one valid
`melos-job/1` per style for a lyrics file, optionally plans Mode C worker
fan-out, renders each style, runs Tier 1 QA, and ranks the results.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from melos.orchestrator import plan_routing
from melos.profiles import _scan_text_opsec_and_policy
from melos.runner import run_job
from melos.schema import (
    DEFAULT_VOCAL_PROFILE,
    JOB_SCHEMA,
    VALID_VOCAL_PROFILES,
    check_positive_caption,
    validate_job,
    validate_sonic_profile,
)

BUILTIN_STYLES_DIR = Path(__file__).resolve().parent / "data" / "styles"
STYLE_SWEEP_SCHEMA = "melos-style-sweep/1"
DEFAULT_SEEDS = (101,)
VALID_SWEEP_MODES = frozenset({"text2music", "cover"})
# Profile qa.* limits copied into style-sweep jobs so profile-driven gates run.
STYLE_QA_CARRY_KEYS = (
    "max_voiced_duty",
    "max_median_phrase_s",
    "max_within_phrase_semitones",
    "min_backing_percussive_ratio",
    "phrase_bridge_gap_s",
    "phrase_min_s",
)


def _profile_id(data: dict[str, Any], path: Path) -> str:
    pid = data.get("id")
    if isinstance(pid, str) and pid.strip():
        return pid.strip()
    return path.stem


def _vocal_profile_of(data: dict[str, Any]) -> str:
    vp = data.get("vocal_profile")
    if isinstance(vp, str) and vp:
        return vp
    qa = data.get("qa")
    if isinstance(qa, dict) and isinstance(qa.get("vocal_profile"), str):
        return qa["vocal_profile"]
    return DEFAULT_VOCAL_PROFILE


def _caption_of(data: dict[str, Any]) -> str:
    cap = data.get("caption")
    if isinstance(cap, str) and cap.strip():
        return cap
    return str(data.get("caption_recipe") or "")


def validate_style(data: Any, *, label: str = "style") -> list[str]:
    """Validate a library style: sonic-profile schema, positive caption, OPSEC, LIC-2."""
    errors = list(validate_sonic_profile(data))
    if not isinstance(data, dict):
        return errors
    errors.extend(check_positive_caption(_caption_of(data), "caption"))
    vp = _vocal_profile_of(data)
    if vp not in VALID_VOCAL_PROFILES:
        errors.append(f"vocal_profile '{vp}' invalid; expected one of {sorted(VALID_VOCAL_PROFILES)}")
    errors.extend(_scan_text_opsec_and_policy(json.dumps(data), label))
    return errors


def _load_dir(directory: Path, source: str) -> list[dict[str, Any]]:
    styles: list[dict[str, Any]] = []
    if not directory.is_dir():
        raise ValueError(f"styles directory not found: {directory.name}")
    for path in sorted(directory.glob("*.json")):
        raw = path.read_text(encoding="utf-8")
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path.name}: invalid JSON ({exc.msg})") from exc
        errors = validate_style(data, label=path.name)
        if errors:
            raise ValueError(f"{path.name}: " + "; ".join(errors))
        data = dict(data)
        data["id"] = _profile_id(data, path)
        data["_source"] = source
        data["_path"] = str(path)
        styles.append(data)
    return styles


def load_style_library(
    styles_dir: str | Path | None = None,
    *,
    include_builtin: bool = True,
) -> list[dict[str, Any]]:
    """Load built-in styles plus optional custom-directory styles (custom overrides same id)."""
    by_id: dict[str, dict[str, Any]] = {}
    if include_builtin:
        for s in _load_dir(BUILTIN_STYLES_DIR, "builtin"):
            by_id[s["id"]] = s
    if styles_dir is not None:
        for s in _load_dir(Path(styles_dir), "custom"):
            by_id[s["id"]] = s
    return [by_id[k] for k in sorted(by_id)]


def summarize_style(data: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": data["id"],
        "name": data.get("name"),
        "genre": data.get("genre"),
        "mood": data.get("mood"),
        "bpm": data.get("bpm"),
        "keyscale": data.get("keyscale"),
        "target_lufs": data.get("target_lufs"),
        "vocal_profile": _vocal_profile_of(data),
        "tags": list(data.get("tags") or []),
        "description": data.get("description", ""),
        "source": data.get("_source", "builtin"),
    }


def list_styles(
    *,
    tag: str | None = None,
    styles_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Return a small-model-friendly listing of library styles, optionally filtered by tag."""
    styles = load_style_library(styles_dir)
    if tag:
        want = tag.strip().lower()
        styles = [s for s in styles if want in {str(t).lower() for t in (s.get("tags") or [])}]
    rows = [summarize_style(s) for s in styles]
    return {
        "ok": True,
        "count": len(rows),
        "tag": tag,
        "styles": rows,
        "hint": "Render lyrics in every style: melos style-sweep --lyrics <lyrics.txt> --profiles all --dry-run --json",
    }


def select_styles(
    profiles: str | None,
    *,
    styles_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    library = load_style_library(styles_dir)
    if profiles is None or profiles.strip().lower() in {"", "all"}:
        return library
    wanted = [p.strip() for p in profiles.split(",") if p.strip()]
    by_id = {s["id"]: s for s in library}
    missing = [w for w in wanted if w not in by_id]
    if missing:
        raise ValueError(
            "unknown style id(s): " + ", ".join(missing) + ". Run: melos profile list --json"
        )
    seen: set[str] = set()
    chosen: list[dict[str, Any]] = []
    for w in wanted:
        if w not in seen:
            seen.add(w)
            chosen.append(by_id[w])
    return chosen


def parse_seeds(seeds: str | None) -> list[int]:
    if seeds is None or not seeds.strip():
        return list(DEFAULT_SEEDS)
    out: list[int] = []
    for tok in seeds.split(","):
        tok = tok.strip()
        if not tok:
            continue
        if not re.fullmatch(r"\d+", tok):
            raise ValueError(f"seed '{tok}' must be a non-negative integer")
        val = int(tok)
        if val not in out:
            out.append(val)
    if not out:
        raise ValueError("seeds must contain at least one non-negative integer")
    return out


def _slug(text: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return s or "song"


def build_style_job(
    style: dict[str, Any],
    *,
    lyrics: str,
    seed: int,
    track: str,
    mode: str = "text2music",
    src_audio: str | None = None,
    vocal_profile: str | None = None,
    duration_s: float | None = None,
) -> dict[str, Any]:
    """Build one valid melos-job/1 for a style, seed, and lyrics text."""
    vp = vocal_profile or _vocal_profile_of(style)
    part: dict[str, Any] = {"id": "full", "lyrics": lyrics}
    if mode == "cover":
        part["src_audio"] = str(src_audio)
    if duration_s is not None:
        part["duration_s"] = float(duration_s)
    job: dict[str, Any] = {
        "schema": JOB_SCHEMA,
        "job_id": f"style-sweep-{style['id']}-s{seed}",
        "track": track,
        "version": f"{style['id']}-s{seed}",
        "mode": mode,
        "caption": _caption_of(style),
        "parts": [part],
        "seeds": [seed],
        "qa": {"vocal_profile": vp},
        "notes": f"style={style['id']}",
    }
    if style.get("bpm") is not None:
        job["bpm"] = style["bpm"]
    if style.get("keyscale"):
        job["keyscale"] = style["keyscale"]
    if style.get("target_lufs") is not None:
        job["target_lufs"] = style["target_lufs"]
    if mode == "cover":
        job["audio_cover_strength"] = 0.6
    style_qa = style.get("qa")
    if isinstance(style_qa, dict):
        for key in STYLE_QA_CARRY_KEYS:
            if style_qa.get(key) is not None:
                job["qa"][key] = style_qa[key]
    return job


def _routing_plan(tasks: list[dict[str, Any]], roster_path: str | Path | None) -> dict[str, Any]:
    synthetic = {
        "job_id": "style-sweep",
        "seeds": [tasks[0]["seed"]] if tasks else [0],
        "variants": [{"id": t["task_id"], "seeds": [t["seed"]]} for t in tasks],
    }
    # expand_job_tasks emits one task per variant seed; each variant carries one seed.
    plan = plan_routing(synthetic, roster_path=roster_path)
    by_variant = {t["task_id"]: t for t in tasks}
    for a in plan.get("assignments", []):
        src = by_variant.get(str(a.get("variant_id")))
        if src:
            a["style_id"] = src["style_id"]
            a["job_file"] = src["job_file"]
    return plan


def _rank(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    def key(item: dict[str, Any]) -> tuple[int, int, int, float]:
        ok = 0 if item.get("ok") else 1
        passed = 0 if item.get("qa_status") == "pass" else 1
        failed = len(item.get("failed_gates") or [])
        lufs = item.get("integrated_lufs")
        tgt = item.get("target_lufs", -16.0)
        err = abs(float(lufs) - float(tgt)) if lufs is not None else 99.0
        return (ok, passed, failed, err)

    ranked = sorted(results, key=key)
    for idx, item in enumerate(ranked, start=1):
        item["rank"] = idx
    return ranked


def _comparison_md(track: str, mode: str, ranked: list[dict[str, Any]]) -> str:
    bt = chr(96)
    lines = [
        f"# Style Sweep Comparison -- {track}",
        "",
        f"- **Mode:** {bt}{mode}{bt}",
        f"- **Renders evaluated:** {len(ranked)}",
        "",
        "| Rank | Style | Seed | Vocal Profile | QA Status | Failed Gates | LUFS | Output |",
        "|---:|---|---:|---|---|---:|---:|---|",
    ]
    for r in ranked:
        lufs = r.get("integrated_lufs")
        lufs_s = f"{lufs:.2f}" if isinstance(lufs, (int, float)) else "n/a"
        out = r.get("master_wav") or "n/a"
        lines.append(
            f"| {r['rank']} | {bt}{r['style_id']}{bt} | {r['seed']} | {bt}{r['vocal_profile']}{bt} | "
            f"{bt}{r.get('qa_status', 'error')}{bt} | {len(r.get('failed_gates') or [])} | {lufs_s} | {bt}{out}{bt} |"
        )
    lines.append("")
    lines.append("Ranking: successful renders first, then QA pass, then fewer failed gates, then closest loudness to the style target.")
    lines.append("")
    return "\n".join(lines)


def style_sweep(
    *,
    lyrics_path: str | Path,
    profiles: str | None = "all",
    styles_dir: str | Path | None = None,
    vocal_profile: str | None = None,
    seeds: str | None = None,
    mode: str = "text2music",
    src_audio: str | Path | None = None,
    out_dir: str | Path | None = None,
    dry_run: bool = False,
    unload_ollama: bool = False,
    roster_path: str | Path | None = None,
    device: str = "auto",
    duration_s: float | None = None,
    backend: Any = None,
) -> dict[str, Any]:
    """Build, plan, and optionally render one job per selected style and seed."""
    if mode not in VALID_SWEEP_MODES:
        raise ValueError(f"mode '{mode}' invalid; expected text2music or cover")
    if vocal_profile is not None and vocal_profile not in VALID_VOCAL_PROFILES:
        raise ValueError(
            f"vocal_profile '{vocal_profile}' invalid; expected one of {sorted(VALID_VOCAL_PROFILES)}"
        )
    if mode == "cover" and not src_audio:
        raise ValueError("--src-audio is required for --mode cover")
    lp = Path(lyrics_path)
    if not lp.is_file():
        raise ValueError(f"lyrics file not found: {lp.name}")
    lyrics = lp.read_text(encoding="utf-8").strip()
    if not lyrics:
        raise ValueError("lyrics file is empty")

    seed_list = parse_seeds(seeds)
    styles = select_styles(profiles, styles_dir=styles_dir)
    if not styles:
        raise ValueError("no styles selected")

    track = _slug(lp.stem)
    od = Path(out_dir) if out_dir else Path("style-sweep")
    jobs_dir = od / "jobs"
    jobs_dir.mkdir(parents=True, exist_ok=True)

    tasks: list[dict[str, Any]] = []
    for style in styles:
        for seed in seed_list:
            job = build_style_job(
                style,
                lyrics=lyrics,
                seed=seed,
                track=track,
                mode=mode,
                src_audio=str(Path(src_audio).resolve()) if src_audio else None,
                vocal_profile=vocal_profile,
                duration_s=duration_s,
            )
            errors = validate_job(job)
            if errors:
                raise ValueError(f"style '{style['id']}': invalid job: " + "; ".join(errors))
            job_file = jobs_dir / f"{style['id']}-s{seed}.job.json"
            job_file.write_text(json.dumps(job, indent=2) + "\n", encoding="utf-8")
            tasks.append(
                {
                    "task_id": f"{style['id']}-s{seed}",
                    "style_id": style["id"],
                    "seed": seed,
                    "vocal_profile": job["qa"]["vocal_profile"],
                    "bpm": job.get("bpm"),
                    "keyscale": job.get("keyscale"),
                    "job_file": str(job_file.relative_to(od)),
                    "job": job,
                }
            )

    routing = _routing_plan(tasks, roster_path)

    report: dict[str, Any] = {
        "ok": True,
        "schema": STYLE_SWEEP_SCHEMA,
        "dry_run": dry_run,
        "track": track,
        "mode": mode,
        "styles": [s["id"] for s in styles],
        "seeds": seed_list,
        "vocal_profile_override": vocal_profile,
        "task_count": len(tasks),
        "out_dir": str(od),
        "tasks": tasks,
        "routing_plan": routing,
    }
    if dry_run:
        report["hint"] = "Dispatch each tasks[].job_file to its routing_plan target, then collect renders and run melos qa."
        return report

    results: list[dict[str, Any]] = []
    for t in tasks:
        render_dir = od / t["task_id"]
        try:
            res = run_job(
                jobs_dir / Path(t["job_file"]).name,
                out_dir=render_dir,
                device=device,
                unload_ollama=unload_ollama,
                backend=backend,
            )
        except Exception as exc:  # engine missing or render failure: record and continue
            res = {"ok": False, "errors": [f"{type(exc).__name__}: {exc}"]}
        qa = res.get("qa") or {}
        gates = qa.get("gates") or {}
        style = next(s for s in styles if s["id"] == t["style_id"])
        results.append(
            {
                "style_id": t["style_id"],
                "seed": t["seed"],
                "vocal_profile": t["vocal_profile"],
                "ok": bool(res.get("ok")),
                "qa_status": res.get("qa_status", "error"),
                "failed_gates": list(res.get("failed_gates") or []),
                "integrated_lufs": (gates.get("loudness") or {}).get("integrated_lufs"),
                "target_lufs": style.get("target_lufs", -16.0),
                "master_wav": f"{t['task_id']}/{res['master_wav']}" if res.get("master_wav") else None,
                "errors": res.get("errors", []),
                "hints": list(qa.get("hints") or []),
            }
        )

    ranked = _rank(results)
    comparison = {
        "schema": STYLE_SWEEP_SCHEMA,
        "track": track,
        "mode": mode,
        "vocal_profile_override": vocal_profile,
        "count": len(ranked),
        "winner": ranked[0]["style_id"] if ranked else None,
        "ranked": ranked,
    }
    comp_json = od / "style-sweep-comparison.json"
    comp_md = od / "style-sweep-comparison.md"
    comp_json.write_text(json.dumps(comparison, indent=2) + "\n", encoding="utf-8")
    comp_md.write_text(_comparison_md(track, mode, ranked), encoding="utf-8")

    report["ok"] = any(r["ok"] for r in ranked)
    report["winner"] = comparison["winner"]
    report["ranked"] = ranked
    report["comparison_json"] = comp_json.name
    report["comparison_md"] = comp_md.name
    report["routing_plan"] = routing
    return report
