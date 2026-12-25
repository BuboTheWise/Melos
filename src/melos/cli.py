"""Small-model-friendly Melos CLI exposing high-level deterministic studio verbs.

Every verb supports --json so local LLM agents (~9B models on 16 GB APUs or
larger workstation models) can drive the studio reliably without improvising DSP.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from melos.analyze import analyze_track
from melos.audio_io import read_wav, write_wav
from melos.doctor import run_doctor
from melos.profiles import export_sonic_profile, import_sonic_profile
from melos.provenance import verify_manifest
from melos.qa import evaluate_audio
from melos.schema import DEFAULT_VOCAL_PROFILE, validate_job
from melos.splice import splice_vocal_stem, tighten_gap
from melos.vram import vram_handoff


def _emit(payload: dict[str, Any], as_json: bool) -> None:
    if as_json:
        print(json.dumps(payload, indent=2))
    else:
        for k, v in payload.items():
            print(f"{k}: {v}")


def _cmd_doctor(args: argparse.Namespace) -> int:
    report = run_doctor()
    _emit(report, args.json)
    return 0 if report["ok"] else 1


def _cmd_validate(args: argparse.Namespace) -> int:
    job_path = Path(args.job)
    data = json.loads(job_path.read_text(encoding="utf-8"))
    errors = validate_job(data)
    payload = {"ok": len(errors) == 0, "job": job_path.name, "errors": errors}
    _emit(payload, args.json)
    return 0 if payload["ok"] else 2


def _cmd_analyze(args: argparse.Namespace) -> int:
    with vram_handoff(enabled=args.unload_ollama) as handoff:
        report = analyze_track(
            args.audio,
            out_dir=args.out_dir,
            vocal_stem=args.vocal_stem,
            backing_stem=args.backing_stem,
        )
    if args.unload_ollama:
        report["vram_handoff"] = handoff
    _emit(report, args.json)
    return 0


def _cmd_qa(args: argparse.Namespace) -> int:
    lyrics_text: str | None = None
    if args.lyrics_file:
        lyrics_text = Path(args.lyrics_file).read_text(encoding="utf-8")
    transcript_words: list[dict[str, Any]] | None = None
    if args.words_json:
        transcript_words = json.loads(Path(args.words_json).read_text(encoding="utf-8"))

    with vram_handoff(enabled=args.unload_ollama) as handoff:
        report = evaluate_audio(
            args.audio,
            vocal_stem=args.vocal_stem,
            backing_stem=args.backing_stem,
            north_star=args.north_star,
            north_vocal=args.north_vocal,
            north_backing=args.north_backing,
            vocal_profile=args.vocal_profile,
            target_lufs=args.target_lufs,
            lufs_tolerance=args.lufs_tolerance,
            transcript_words=transcript_words,
            target_lyrics=lyrics_text,
            target_words=args.target_word or None,
        )
    if args.unload_ollama:
        report["vram_handoff"] = handoff
    _emit(report, args.json)
    return 0 if report["status"] == "pass" else 2


def _cmd_fix_word(args: argparse.Namespace) -> int:
    start_s = args.start_s
    end_s = args.end_s

    # Allow resolving word timestamps automatically from cached analysis.json
    if (start_s is None or end_s is None) and args.word and args.analysis:
        adata = json.loads(Path(args.analysis).read_text(encoding="utf-8"))
        target = args.word.strip().lower()
        for w in adata.get("words", []):
            if str(w.get("word", "")).strip().lower().strip(".,!?") == target:
                start_s = max(0.0, float(w["start"]) - args.pad_s)
                end_s = float(w["end"]) + args.pad_s
                break

    if start_s is None or end_s is None:
        _emit(
            {
                "ok": False,
                "error": "Provide --start-s and --end-s, or --word with --analysis containing word timestamps.",
            },
            args.json,
        )
        return 2

    with vram_handoff(enabled=args.unload_ollama) as handoff:
        src_mix, sr = read_wav(args.src_mix)
        src_voc, _ = read_wav(args.src_vocal)
        patch_voc, _ = read_wav(args.patch_vocal)
        res = splice_vocal_stem(
            src_mix,
            src_voc,
            patch_voc,
            sr,
            start_s=start_s,
            end_s=end_s,
            crossfade_s=args.crossfade_s,
            match_rms=not args.no_match_rms,
        )
        write_wav(args.out, res["mix"], sr)

    payload: dict[str, Any] = {
        "ok": True,
        "out": Path(args.out).name,
        "start_s": res["start_s"],
        "end_s": res["end_s"],
        "gain_db": res["gain_db"],
        "max_boundary_jump": res["max_boundary_jump"],
    }
    if args.unload_ollama:
        payload["vram_handoff"] = handoff
    _emit(payload, args.json)
    return 0


def _cmd_tighten_gap(args: argparse.Namespace) -> int:
    beats: list[float] | None = None
    gs = args.gap_start_s
    ge = args.gap_end_s
    if args.analysis:
        adata = json.loads(Path(args.analysis).read_text(encoding="utf-8"))
        beats = (adata.get("beat_grid") or {}).get("beats_s")
        if (gs is None or ge is None) and adata.get("silent_gaps"):
            longest = max(adata["silent_gaps"], key=lambda g: g["duration_s"])
            gs = longest["start_s"]
            ge = longest["end_s"]

    if gs is None or ge is None:
        _emit(
            {
                "ok": False,
                "error": "Provide --gap-start-s and --gap-end-s, or --analysis with detected silent_gaps.",
            },
            args.json,
        )
        return 2

    samples, sr = read_wav(args.audio)
    res = tighten_gap(
        samples,
        sr,
        gap_start_s=gs,
        gap_end_s=ge,
        target_gap_s=args.target_gap_s,
        beats=beats,
        crossfade_s=args.crossfade_s,
    )
    write_wav(args.out, res["audio"], sr)
    payload = {
        "ok": True,
        "out": Path(args.out).name,
        "gap_start_s": res["gap_start_s"],
        "gap_end_s": res["gap_end_s"],
        "removed_s": res["removed_s"],
        "new_duration_s": res["new_duration_s"],
    }
    _emit(payload, args.json)
    return 0


def _cmd_cover_sweep(args: argparse.Namespace) -> int:
    job_path = Path(args.job)
    job = json.loads(job_path.read_text(encoding="utf-8"))
    errors = validate_job(job)
    if errors:
        _emit({"ok": False, "errors": errors}, args.json)
        return 2

    variants = job.get("variants") or [{"id": "base"}]
    tasks = []
    for v in variants:
        v_seeds = v.get("seeds") or job["seeds"]
        for part in job["parts"]:
            for seed in v_seeds:
                tasks.append(
                    {
                        "variant_id": v["id"],
                        "part_id": part["id"],
                        "seed": seed,
                        "audio_cover_strength": v.get(
                            "audio_cover_strength",
                            part.get("audio_cover_strength", job.get("audio_cover_strength")),
                        ),
                    }
                )

    handoff = None
    if not args.dry_run and args.unload_ollama:
        with vram_handoff(enabled=True) as h:
            handoff = h

    payload: dict[str, Any] = {
        "ok": True,
        "dry_run": bool(args.dry_run),
        "job_id": job["job_id"],
        "mode": job["mode"],
        "task_count": len(tasks),
        "tasks": tasks,
        "note": (
            "Dry-run sweep plan generated."
            if args.dry_run
            else "Sweep plan validated; run melos bootstrap to wire ACE-Step 1.5 backend execution."
        ),
    }
    if handoff is not None:
        payload["vram_handoff"] = handoff
    _emit(payload, args.json)
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    report = verify_manifest(args.manifest, base_dir=args.base_dir)
    _emit(report, args.json)
    return 0 if report["ok"] else 2


def _cmd_profile_export(args: argparse.Namespace) -> int:
    profile = export_sonic_profile(
        name=args.name,
        caption_recipe=args.caption,
        analysis_path=args.analysis,
        vocal_profile=args.vocal_profile,
        target_lufs=args.target_lufs,
        license_spdx=args.license,
        reference_slice_name=args.reference_slice,
        description=args.description,
        out_path=args.out,
    )
    _emit(profile, args.json)
    return 0


def _cmd_profile_import(args: argparse.Namespace) -> int:
    res = import_sonic_profile(args.profile, args.dest_dir)
    _emit(res, args.json)
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="melos",
        description="Melos: local-first, genre-agnostic AI music production CLI.",
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_doc = sub.add_parser("doctor", help="Read-only environment preflight.")
    p_doc.add_argument("--json", action="store_true")
    p_doc.set_defaults(func=_cmd_doctor)

    p_val = sub.add_parser("validate", help="Validate a melos-job/1 JSON file.")
    p_val.add_argument("job", help="Path to job.json")
    p_val.add_argument("--json", action="store_true")
    p_val.set_defaults(func=_cmd_validate)

    p_an = sub.add_parser("analyze", help="Pre-calculate and cache analysis.json for a track.")
    p_an.add_argument("audio", help="Path to audio file")
    p_an.add_argument("--out-dir", help="Directory to write analysis.json")
    p_an.add_argument("--vocal-stem", help="Optional separated vocal stem WAV")
    p_an.add_argument("--backing-stem", help="Optional separated backing stem WAV")
    p_an.add_argument("--unload-ollama", action="store_true", help="Free Ollama VRAM before running")
    p_an.add_argument("--json", action="store_true")
    p_an.set_defaults(func=_cmd_analyze)

    p_qa = sub.add_parser("qa", help="Run Tier 1 deterministic QA gates with prescriptive hints.")
    p_qa.add_argument("audio", help="Path to audio file")
    p_qa.add_argument("--vocal-stem", help="Optional separated vocal stem WAV")
    p_qa.add_argument("--backing-stem", help="Optional separated backing stem WAV")
    p_qa.add_argument("--north-star", help="Optional north star audio")
    p_qa.add_argument("--north-vocal", help="Optional north star vocal stem")
    p_qa.add_argument("--north-backing", help="Optional north star backing stem")
    p_qa.add_argument("--vocal-profile", default=DEFAULT_VOCAL_PROFILE)
    p_qa.add_argument("--target-lufs", type=float, default=-16.0)
    p_qa.add_argument("--lufs-tolerance", type=float, default=1.5)
    p_qa.add_argument("--lyrics-file", help="Path to target lyrics text file")
    p_qa.add_argument("--words-json", help="Path to Whisper word timestamps JSON")
    p_qa.add_argument("--target-word", action="append", help="Specific word to verify (repeatable)")
    p_qa.add_argument("--unload-ollama", action="store_true")
    p_qa.add_argument("--json", action="store_true")
    p_qa.set_defaults(func=_cmd_qa)

    p_fw = sub.add_parser("fix-word", help="Vocal-only stem splice to repair a target phrase.")
    p_fw.add_argument("--src-mix", required=True)
    p_fw.add_argument("--src-vocal", required=True)
    p_fw.add_argument("--patch-vocal", required=True)
    p_fw.add_argument("--out", required=True)
    p_fw.add_argument("--start-s", type=float)
    p_fw.add_argument("--end-s", type=float)
    p_fw.add_argument("--word", help="Target word to look up in --analysis")
    p_fw.add_argument("--analysis", help="Cached analysis.json for word timestamp lookup")
    p_fw.add_argument("--pad-s", type=float, default=0.5)
    p_fw.add_argument("--crossfade-s", type=float, default=0.04)
    p_fw.add_argument("--no-match-rms", action="store_true")
    p_fw.add_argument("--unload-ollama", action="store_true")
    p_fw.add_argument("--json", action="store_true")
    p_fw.set_defaults(func=_cmd_fix_word)

    p_tg = sub.add_parser("tighten-gap", help="Shorten a silent break on beat boundaries.")
    p_tg.add_argument("--audio", required=True)
    p_tg.add_argument("--out", required=True)
    p_tg.add_argument("--gap-start-s", type=float)
    p_tg.add_argument("--gap-end-s", type=float)
    p_tg.add_argument("--analysis", help="Cached analysis.json for beats and silent_gaps")
    p_tg.add_argument("--target-gap-s", type=float, required=True)
    p_tg.add_argument("--crossfade-s", type=float, default=0.04)
    p_tg.add_argument("--json", action="store_true")
    p_tg.set_defaults(func=_cmd_tighten_gap)

    p_cs = sub.add_parser("cover-sweep", help="Validate and plan/run a multi-variant cover sweep.")
    p_cs.add_argument("--job", required=True)
    p_cs.add_argument("--dry-run", action="store_true")
    p_cs.add_argument("--unload-ollama", action="store_true")
    p_cs.add_argument("--json", action="store_true")
    p_cs.set_defaults(func=_cmd_cover_sweep)

    p_ver = sub.add_parser("verify", help="Verify SHA-256 hashes in a provenance manifest.")
    p_ver.add_argument("manifest", help="Path to manifest.json")
    p_ver.add_argument("--base-dir", help="Optional base directory for relative output paths")
    p_ver.add_argument("--json", action="store_true")
    p_ver.set_defaults(func=_cmd_verify)

    p_prof = sub.add_parser("profile", help="Export or import portable Shareable Sonic Profiles.")
    prof_sub = p_prof.add_subparsers(dest="profile_cmd", required=True)

    p_pe = prof_sub.add_parser("export", help="Export a portable Sonic Profile JSON.")
    p_pe.add_argument("--name", required=True)
    p_pe.add_argument("--caption", required=True)
    p_pe.add_argument("--analysis", help="Optional analysis.json to copy baselines from")
    p_pe.add_argument("--vocal-profile", default=DEFAULT_VOCAL_PROFILE)
    p_pe.add_argument("--target-lufs", type=float, default=-16.0)
    p_pe.add_argument("--license", default="CC0-1.0")
    p_pe.add_argument("--reference-slice", help="Optional CC0/self-recorded 30s reference filename")
    p_pe.add_argument("--description", default="")
    p_pe.add_argument("--out", help="Output JSON path")
    p_pe.add_argument("--json", action="store_true")
    p_pe.set_defaults(func=_cmd_profile_export)

    p_pi = prof_sub.add_parser("import", help="Import a portable Sonic Profile into a project.")
    p_pi.add_argument("profile", help="Path to sonic profile JSON")
    p_pi.add_argument("--dest-dir", required=True, help="Destination directory for profile.json")
    p_pi.add_argument("--json", action="store_true")
    p_pi.set_defaults(func=_cmd_profile_import)

    return ap


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
