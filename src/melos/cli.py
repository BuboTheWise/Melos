"""Small-model-friendly Melos CLI exposing high-level deterministic studio verbs.

Every verb supports --json so local LLM agents (~9B models on 16 GB APUs or
larger workstation models) can drive the studio reliably without improvising DSP.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from melos.analyze import (
    DEFAULT_SEPARATOR_MODEL,
    DEFAULT_WHISPER_MODEL,
    analyze_track,
    load_cached_analysis,
)
from melos.audio_io import read_wav, write_wav
from melos.bootstrap import bootstrap
from melos.doctor import run_doctor
from melos.critic import DEFAULT_CRITIC_MODEL, run_audio_critic
from melos.intent import init_lyric_intent, validate_lyric_intent
from melos.orchestrator import plan_routing, run_qa_loop
from melos.profiles import export_sonic_profile, export_sonic_profile_bundle, import_sonic_profile
from melos.provenance import verify_manifest
from melos.qa import evaluate_audio
from melos.runner import run_cover_sweep, run_fix_word, run_job
from melos.schema import DEFAULT_VOCAL_PROFILE, VALID_VOCAL_PROFILES, validate_job
from melos.splice import tighten_gap
from melos.style_library import list_styles, style_sweep
from melos.vram import vram_handoff


def _emit(payload: dict[str, Any], as_json: bool) -> None:
    if as_json:
        from melos.human_command import current_argv, enrich_json_payload

        print(json.dumps(enrich_json_payload(payload, current_argv()), indent=2))
    else:
        for k, v in payload.items():
            print(f"{k}: {v}")


def _cmd_doctor(args: argparse.Namespace) -> int:
    from melos.doctor import format_doctor_report

    report = run_doctor(install_dir=args.install_dir)
    if args.json:
        _emit(report, True)
    else:
        sys.stdout.write(format_doctor_report(report))
    return 0 if report["ok"] else 1


def _cmd_bootstrap(args: argparse.Namespace) -> int:
    backend = "cpu"
    if args.cuda:
        backend = "cuda"
    elif args.rocm:
        backend = "rocm"
    elif args.xpu:
        backend = "xpu"
    elif args.cpu:
        backend = "cpu"
    elif args.vulkan:
        backend = "vulkan"

    install_dir = args.install_dir or args.root
    report = bootstrap(
        backend=backend,
        install_dir=install_dir,
        from_media=args.from_media,
        dry_run=args.dry_run,
        verify_only=args.verify_only,
    )
    _emit(report, args.json)
    return 0 if report.get("ok") else 2


def _cmd_validate(args: argparse.Namespace) -> int:
    job_path = Path(args.job)
    data = json.loads(job_path.read_text(encoding="utf-8"))
    errors = validate_job(data)
    payload = {"ok": len(errors) == 0, "job": job_path.name, "errors": errors}
    _emit(payload, args.json)
    return 0 if payload["ok"] else 2


def _cmd_run(args: argparse.Namespace) -> int:
    out_dir = args.out_dir or str(Path(args.job).with_suffix("") ) + "_out"
    report = run_job(
        args.job,
        out_dir=out_dir,
        device=args.device,
        unload_ollama=args.unload_ollama,
    )
    _emit(report, args.json)
    return 0 if report.get("ok") else 2


def _cmd_analyze(args: argparse.Namespace) -> int:
    out_dir = args.out_dir or args.out
    try:
        with vram_handoff(enabled=args.unload_ollama) as handoff:
            report = analyze_track(
                args.audio,
                out_dir=out_dir,
                vocal_stem=args.vocal_stem,
                backing_stem=args.backing_stem,
                separate=args.separate,
                transcribe=args.transcribe,
                force=args.force,
                separator_model=args.separator_model,
                whisper_model=args.whisper_model,
            )
    except ValueError as exc:
        _emit({"ok": False, "error": str(exc)}, args.json)
        return 2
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

    vocal_stem = args.vocal_stem
    backing_stem = args.backing_stem
    analysis_cache_reused = False
    if args.analysis:
        cached = load_cached_analysis(args.analysis, expected_audio=args.audio)
        analysis_cache_reused = True
        if vocal_stem is None and cached["vocal_stem_path"] is not None:
            vocal_stem = str(cached["vocal_stem_path"])
        if backing_stem is None and cached["backing_stem_path"] is not None:
            backing_stem = str(cached["backing_stem_path"])
        if transcript_words is None and cached["words"]:
            transcript_words = cached["words"]

    qa_config: dict[str, Any] | None = None
    if args.qa_config:
        raw_cfg = json.loads(Path(args.qa_config).read_text(encoding="utf-8"))
        qa_config = dict(raw_cfg.get("qa") or raw_cfg) if isinstance(raw_cfg, dict) else None

    with vram_handoff(enabled=args.unload_ollama) as handoff:
        report = evaluate_audio(
            args.audio,
            vocal_stem=vocal_stem,
            backing_stem=backing_stem,
            north_star=args.north_star,
            north_vocal=args.north_vocal,
            north_backing=args.north_backing,
            vocal_profile=args.vocal_profile,
            target_lufs=args.target_lufs,
            lufs_tolerance=args.lufs_tolerance,
            transcript_words=transcript_words,
            target_lyrics=lyrics_text,
            target_words=args.target_word or None,
            qa_config=qa_config,
        )
        if args.critic_out:
            report["critic"] = run_audio_critic(
                report,
                candidate_path=args.audio,
                north_star_path=args.north_star,
                model=args.critic_model,
                endpoint_url=args.critic_url,
                out_path=args.critic_out,
            )
    if analysis_cache_reused:
        report["used_cached_analysis"] = True
    if args.unload_ollama:
        report["vram_handoff"] = handoff
    _emit(report, args.json)
    return 0 if report["status"] == "pass" else 2


def _cmd_fix_word(args: argparse.Namespace) -> int:
    payload = run_fix_word(
        src_mix=args.src_mix,
        out_wav=args.out,
        src_vocal=args.src_vocal,
        patch_vocal=args.patch_vocal,
        analysis_path=args.analysis,
        word=args.word,
        start_s=args.start_s,
        end_s=args.end_s,
        pad_s=args.pad_s,
        crossfade_s=args.crossfade_s,
        match_rms=not args.no_match_rms,
        repaint=args.repaint,
        caption=args.caption or "",
        lyrics=args.lyrics or "",
        seed=args.seed,
        device=args.device,
        unload_ollama=args.unload_ollama,
        run_qa=args.qa,
        vocal_profile=args.vocal_profile,
        write_provenance=args.manifest,
    )
    _emit(payload, args.json)
    return 0 if payload.get("ok") else 2


def _cmd_tighten_gap(args: argparse.Namespace) -> int:
    beats: list[float] | None = None
    gs = args.gap_start_s
    ge = args.gap_end_s
    used_cache = False
    sha_match: bool | None = None
    if args.analysis:
        cached = load_cached_analysis(args.analysis, expected_audio=args.audio)
        adata = cached["data"]
        sha_match = cached["sha256_match"]
        used_cache = True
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
    payload: dict[str, Any] = {
        "ok": True,
        "out": Path(args.out).name,
        "gap_start_s": res["gap_start_s"],
        "gap_end_s": res["gap_end_s"],
        "removed_s": res["removed_s"],
        "new_duration_s": res["new_duration_s"],
        "used_cached_analysis": used_cache,
    }
    if sha_match is not None:
        payload["analysis_sha256_match"] = sha_match
    _emit(payload, args.json)
    return 0


def _cmd_cover_sweep(args: argparse.Namespace) -> int:
    payload = run_cover_sweep(
        args.job,
        out_dir=args.out_dir,
        device=args.device,
        unload_ollama=args.unload_ollama,
        dry_run=args.dry_run,
    )
    _emit(payload, args.json)
    return 0 if payload.get("ok") else 2

def _cmd_verify(args: argparse.Namespace) -> int:
    report = verify_manifest(args.manifest, base_dir=args.base_dir)
    _emit(report, args.json)
    return 0 if report["ok"] else 2


def _cmd_route(args: argparse.Namespace) -> int:
    job_path = Path(args.job)
    job = json.loads(job_path.read_text(encoding="utf-8"))
    errors = validate_job(job)
    if errors:
        _emit({"ok": False, "errors": errors}, args.json)
        return 2
    try:
        plan = plan_routing(job, roster_path=args.roster)
    except ValueError as exc:
        _emit({"ok": False, "error": str(exc)}, args.json)
        return 2
    plan["ok"] = True
    plan["dry_run"] = bool(args.dry_run)
    _emit(plan, args.json)
    return 0


def _cmd_intent_init(args: argparse.Namespace) -> int:
    res = init_lyric_intent(
        args.track_dir,
        title=args.title,
        thesis=args.thesis,
        overwrite=args.overwrite,
    )
    res["ok"] = True
    _emit(res, args.json)
    return 0


def _cmd_intent_validate(args: argparse.Namespace) -> int:
    errors = validate_lyric_intent(args.intent_file)
    payload = {"ok": len(errors) == 0, "errors": errors}
    _emit(payload, args.json)
    return 0 if payload["ok"] else 2


def _cmd_profile_export(args: argparse.Namespace) -> int:
    try:
        if args.bundle:
            result = export_sonic_profile_bundle(
                name=args.name,
                caption_recipe=args.caption,
                bundle_path=args.bundle,
                analysis_path=args.analysis,
                vocal_profile=args.vocal_profile,
                target_lufs=args.target_lufs,
                license_spdx=args.license,
                reference_slice_path=args.reference_slice_file,
                intent_template_path=args.intent_template,
                description=args.description,
            )
            _emit({"ok": True, **result}, args.json)
            return 0
        if not args.out:
            _emit({"ok": False, "error": "Provide --out <sonic-profile.json> or --bundle <out.melos-profile.zip>"}, args.json)
            return 2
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
    except (ValueError, FileNotFoundError) as exc:
        _emit({"ok": False, "error": str(exc)}, args.json)
        return 2
    _emit({"ok": True, "name": profile["name"], "out": Path(args.out).name}, args.json)
    return 0


def _cmd_profile_import(args: argparse.Namespace) -> int:
    dest_dir = args.dest_dir_flag or args.dest_dir
    if not dest_dir:
        _emit({"ok": False, "error": "Provide dest_dir or --dest-dir"}, args.json)
        return 2
    try:
        res = import_sonic_profile(args.profile, dest_dir)
    except (ValueError, FileNotFoundError) as exc:
        _emit({"ok": False, "error": str(exc)}, args.json)
        return 2
    _emit({"ok": True, **res}, args.json)
    return 0




def _cmd_profile_list(args: argparse.Namespace) -> int:
    try:
        report = list_styles(tag=args.tag, styles_dir=args.dir)
    except ValueError as exc:
        _emit({"ok": False, "error": str(exc)}, args.json)
        return 2
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"{report['count']} style(s)" + (f" tagged '{args.tag}'" if args.tag else ""))
        for st in report["styles"]:
            tags = ",".join(st["tags"])
            print(
                f"{st['id']} | {st['genre']} | {st['bpm']} BPM | {st['keyscale']} | "
                f"{st['mood']} | vocals={st['vocal_profile']} | tags={tags}"
            )
            print(f"    {st['description']}")
        print(report["hint"])
    return 0


def _cmd_style_sweep(args: argparse.Namespace) -> int:
    lyrics_path = args.lyrics
    duration_s = args.duration
    if args.quick:
        if not lyrics_path:
            lyrics_path = str(Path(__file__).resolve().parent / "data" / "diction-test-lyrics.txt")
        if duration_s is None:
            duration_s = 30.0
    elif args.test_lyrics:
        lyrics_path = str(Path(__file__).resolve().parent / "data" / "diction-test-lyrics.txt")
    if not lyrics_path:
        _emit({"ok": False, "error": "pass --lyrics <file>, --test-lyrics, or --quick"}, args.json)
        return 2
    try:
        report = style_sweep(
            lyrics_path=lyrics_path,
            profiles=args.profiles,
            styles_dir=args.styles_dir,
            vocal_profile=args.vocal_profile,
            seeds=args.seeds,
            mode=args.mode,
            src_audio=args.src_audio,
            out_dir=args.out_dir,
            dry_run=args.dry_run,
            unload_ollama=args.unload_ollama,
            roster_path=args.roster,
            device=args.device,
            duration_s=duration_s,
        )
    except ValueError as exc:
        _emit({"ok": False, "error": str(exc)}, args.json)
        return 2
    if args.json:
        print(json.dumps(report, indent=2))
    elif report["dry_run"]:
        print(f"dry run: {report['task_count']} task(s) across {len(report['styles'])} style(s)")
        for t in report["tasks"]:
            print(f"{t['task_id']} | vocals={t['vocal_profile']} | {t['job_file']}")
        plan = report["routing_plan"]
        print(f"routing: {plan['mode']} ({plan['reason']})")
        for a in plan["assignments"]:
            print(f"  {a['variant_id']} seed={a['seed']} -> {a['target']}")
    else:
        print(f"style sweep: {len(report['ranked'])} render(s); winner: {report['winner']}")
        for r in report["ranked"]:
            print(f"{r['rank']}. {r['style_id']} seed={r['seed']} qa={r['qa_status']} {r['master_wav'] or ''}")
        print(f"comparison: {report['comparison_json']}, {report['comparison_md']}")
    return 0 if report.get("ok") else 2



def _cmd_produce(args: argparse.Namespace) -> int:
    out_dir = args.out_dir or str(Path(args.job).with_suffix("")) + "_produce"
    from melos.notify import send_notification

    report = run_qa_loop(
        args.job,
        out_dir=out_dir,
        max_attempts=args.max_attempts,
        must_contain=args.must_contain or [],
        max_above_380=args.max_above_380,
        min_lyric_recall=args.min_lyric_recall,
        require_natural_vocals=args.require_natural_vocals,
        no_ship_on_fail=args.no_ship_on_fail,
        allow_best_effort=args.allow_best_effort,
        max_trailing_silence_s=args.max_trailing_silence_s,
        low_register_reference=args.low_register_reference,
        device=args.device,
        separate=not args.no_separate,
        critic=args.critic,
        resume=bool(getattr(args, "resume", False)),
        reroll=bool(getattr(args, "reroll", False)),
    )
    send_notification(
        "done" if report.get("ok") else "failed",
        {"status": report.get("status"), "shipped_file": report.get("shipped_file")},
    )
    if args.json:
        _emit(report, True)
    else:
        print(f"status: {report.get('status')}")
        print(f"attempts_used: {report.get('attempts_used')}")
        print(f"shipped_file: {report.get('shipped_file')}")
        for a in report.get("attempts", []):
            print(
                f"attempt {a['attempt']} seed={a['seed']} {a['status']} "
                f"failures={','.join(a.get('failure_codes', [])) or '-'} "
                f"remediation={','.join(a.get('remediation_applied', [])) or '-'}"
            )
        for na in report.get("next_actions", []):
            print(f"next [{na['code']}]: {na['hint']} ({', '.join(na['actions'])})")
        if report.get("message"):
            print(report["message"])
        for e in report.get("errors", []) or []:
            print(f"error: {e}")
    return int(report.get("exit_code", 0 if report.get("ok") else 3))


def _cmd_where(args: argparse.Namespace) -> int:
    from melos.paths import resolve_where

    from melos.paths import format_where_report

    report = resolve_where(write=not args.no_write_config)
    if args.json:
        _emit(report, True)
    else:
        sys.stdout.write(format_where_report(report))
    return 0 if report.get("ok") else 2


def _cmd_status(args: argparse.Namespace) -> int:
    from melos.job_status import collect_status, format_status_report
    from melos.notify import send_notification

    report = collect_status()
    for job in report.get("jobs") or []:
        if job.get("pid") and not job.get("alive"):
            send_notification("worker_died", {"pid": job.get("pid"), "out_dir": job.get("out_dir")})
    if args.json:
        _emit(report, True)
    else:
        sys.stdout.write(format_status_report(report))
    return 0 if report.get("ok") else 2


def _cmd_clean(args: argparse.Namespace) -> int:
    from melos.clean import format_clean_report, run_clean

    report = run_clean(apply=bool(args.apply))
    if args.json:
        _emit(report, True)
    else:
        sys.stdout.write(format_clean_report(report))
    return 0 if report.get("ok") else 2


def _cmd_projects(args: argparse.Namespace) -> int:
    from melos.paths import list_projects

    from melos.paths import format_projects_report

    report = list_projects()
    if args.json:
        _emit(report, True)
    else:
        sys.stdout.write(format_projects_report(report))
    return 0 if report.get("ok") else 2


def _cmd_agent_test(args: argparse.Namespace) -> int:
    from melos.agent_test import default_model, format_human_report, run_battery

    try:
        report = run_battery(
            backend=args.backend,
            agent=args.agent,
            model=args.model or default_model(),
            scenario_ids=args.scenario or None,
            keep_workspace=args.keep_workspace,
        )
    except ValueError as exc:
        _emit({"ok": False, "error": str(exc), "exit_code": 2}, args.json)
        return 2
    if args.json:
        from melos.human_command import current_argv, enrich_json_payload

        payload = {k: v for k, v in report.items() if k != "_steps"}
        print(json.dumps(enrich_json_payload(payload, current_argv()), indent=2))
    else:
        sys.stdout.write(format_human_report(report))
    return int(report.get("exit_code", 1))


def _cmd_pitch_shift(args: argparse.Namespace) -> int:
    from melos.pitch_guard import PitchShiftGuardrailError, dsp_pitch_shift

    samples, sr = read_wav(args.audio)
    try:
        out, verdict = dsp_pitch_shift(
            samples, sr, args.semitones, allow_unsafe=args.allow_unsafe_pitch_shift
        )
    except PitchShiftGuardrailError as exc:
        _emit(
            {
                "ok": False,
                "code": PitchShiftGuardrailError.code,
                "error": str(exc),
                "recommended_action": "rerender_native_with_low_register_anchor",
                "suggested_command": "melos produce job.json --json",
            },
            args.json,
        )
        return 2
    write_wav(args.out, out, sr)
    _emit({"ok": True, "out": Path(args.out).name, "guardrail": verdict}, args.json)
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="melos",
        description="Melos: local-first, genre-agnostic AI music production CLI.",
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_doc = sub.add_parser("doctor", help="Read-only environment preflight.")
    p_doc.add_argument("--install-dir", help="Optional Melos install root to inspect")
    p_doc.add_argument("--json", action="store_true")
    p_doc.set_defaults(func=_cmd_doctor)

    p_boot = sub.add_parser(
        "bootstrap",
        help="Install pinned ACE-Step 1.5 and verify checkpoint SHA-256 hashes.",
    )
    bg = p_boot.add_mutually_exclusive_group()
    bg.add_argument("--cuda", action="store_true", help="Target NVIDIA CUDA backend")
    bg.add_argument("--rocm", action="store_true", help="Target AMD ROCm backend")
    bg.add_argument("--xpu", action="store_true", help="Target Intel XPU backend")
    bg.add_argument("--cpu", action="store_true", help="Target CPU-only backend")
    bg.add_argument("--vulkan", action="store_true", help="Target Vulkan backend (acestep.cpp)")
    p_boot.add_argument("--from-media", help="Local offline media root (e.g. PITHOS-MODELS)")
    p_boot.add_argument("--install-dir", help="Target Melos install directory")
    p_boot.add_argument("--root", help="Alias for --install-dir")
    p_boot.add_argument("--dry-run", action="store_true", help="Print plan without modifying disk")
    p_boot.add_argument("--verify-only", action="store_true", help="Verify installed checkpoint hashes only")
    p_boot.add_argument("--json", action="store_true")
    p_boot.set_defaults(func=_cmd_bootstrap)

    p_val = sub.add_parser("validate", help="Validate a melos-job/1 JSON file.")
    p_val.add_argument("job", help="Path to job.json")
    p_val.add_argument("--json", action="store_true")
    p_val.add_argument("--progress-jsonl", default=None, help="Write ui-event/1 NDJSON progress to this file")
    p_val.set_defaults(func=_cmd_validate)

    p_run = sub.add_parser("run", help="Render a melos-job/1 job with QA and provenance.")
    p_run.add_argument("job", help="Path to job.json")
    p_run.add_argument("--out-dir", help="Output directory for master, QA, and manifest")
    p_run.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cuda", "rocm", "xpu", "cpu", "vulkan"],
        help="Target accelerator device",
    )
    p_run.add_argument("--unload-ollama", action="store_true", help="Unload Ollama models before rendering")
    p_run.add_argument("--json", action="store_true")
    p_run.set_defaults(func=_cmd_run)

    p_an = sub.add_parser("analyze", help="Pre-calculate and cache analysis.json for a track.")
    p_an.add_argument("audio", help="Path to audio file")
    p_an.add_argument("--out-dir", help="Directory to write analysis.json and cached sidecars")
    p_an.add_argument("--out", help="Alias for --out-dir")
    p_an.add_argument("--vocal-stem", help="Optional separated vocal stem WAV")
    p_an.add_argument("--backing-stem", help="Optional separated backing stem WAV")
    p_an.add_argument("--separate", action="store_true", help="Run audio-separator (BS-RoFormer/MDX) stem caching")
    p_an.add_argument("--transcribe", action="store_true", help="Run faster-whisper word/line caching")
    p_an.add_argument("--force", action="store_true", help="Recompute even if audio SHA-256 cache matches")
    p_an.add_argument("--separator-model", default=DEFAULT_SEPARATOR_MODEL)
    p_an.add_argument("--whisper-model", default=DEFAULT_WHISPER_MODEL)
    p_an.add_argument("--unload-ollama", action="store_true", help="Free Ollama VRAM before running")
    p_an.add_argument("--json", action="store_true")
    p_an.set_defaults(func=_cmd_analyze)

    p_qa = sub.add_parser("qa", help="Run Tier 1 deterministic QA gates with prescriptive hints.")
    p_qa.add_argument("audio", help="Path to audio file")
    p_qa.add_argument("--analysis", help="Cached analysis.json to reuse stems and word timestamps")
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
    p_qa.add_argument("--qa-config", help="Optional job.json or profile.json with qa.* threshold overrides")
    p_qa.add_argument("--critic-out", help="Optional path to write Tier 2 critic.json")
    p_qa.add_argument("--critic-model", default=DEFAULT_CRITIC_MODEL)
    p_qa.add_argument("--critic-url", help="Optional OpenAI-compatible multimodal critic endpoint URL")
    p_qa.add_argument("--unload-ollama", action="store_true")
    p_qa.add_argument("--json", action="store_true")
    p_qa.set_defaults(func=_cmd_qa)

    p_fw = sub.add_parser("fix-word", help="Vocal-only stem splice (optionally via repaint) to repair a phrase.")
    p_fw.add_argument("--src-mix", required=True)
    p_fw.add_argument("--src-vocal", help="Separated source vocal stem (or auto-reused from --analysis)")
    p_fw.add_argument("--patch-vocal", help="Replacement vocal stem (omit when using --repaint)")
    p_fw.add_argument("--out", required=True)
    p_fw.add_argument("--start-s", type=float)
    p_fw.add_argument("--end-s", type=float)
    p_fw.add_argument("--word", help="Target word to look up in --analysis")
    p_fw.add_argument("--analysis", help="Cached analysis.json for word timestamps and vocal stem")
    p_fw.add_argument("--pad-s", type=float, default=0.08)
    p_fw.add_argument("--crossfade-s", type=float, default=0.03)
    p_fw.add_argument("--no-match-rms", action="store_true")
    p_fw.add_argument("--repaint", action="store_true", help="Invoke ACE-Step repaint on the phrase window first")
    p_fw.add_argument("--caption", help="Positive-only caption for repaint")
    p_fw.add_argument("--lyrics", help="Lyrics context for repaint")
    p_fw.add_argument("--seed", type=int, default=42)
    p_fw.add_argument("--device", default="auto", choices=["auto", "cuda", "rocm", "xpu", "cpu", "vulkan"])
    p_fw.add_argument("--qa", action="store_true", help="Run Tier 1 QA on repaired mix")
    p_fw.add_argument("--vocal-profile", default=DEFAULT_VOCAL_PROFILE)
    p_fw.add_argument("--manifest", action="store_true", help="Write melos-provenance/1 manifest.json")
    p_fw.add_argument("--unload-ollama", action="store_true")
    p_fw.add_argument("--json", action="store_true")
    p_fw.set_defaults(func=_cmd_fix_word)

    p_tg = sub.add_parser("tighten-gap", help="Trim an overly long silent gap on beat boundaries.")
    p_tg.add_argument("audio")
    p_tg.add_argument("--out", required=True)
    p_tg.add_argument("--gap-start-s", type=float)
    p_tg.add_argument("--gap-end-s", type=float)
    p_tg.add_argument("--target-gap-s", type=float, default=1.0)
    p_tg.add_argument("--crossfade-s", type=float, default=0.05)
    p_tg.add_argument("--analysis", help="Cached analysis.json for beat grid and silent gaps")
    p_tg.add_argument("--json", action="store_true")
    p_tg.set_defaults(func=_cmd_tighten_gap)

    p_sw = sub.add_parser("cover-sweep", help="Plan or execute a multi-variant cover sweep.")
    p_sw.add_argument("--job", required=True)
    p_sw.add_argument("--out-dir", help="Output directory for variants, comparison.json, comparison.md")
    p_sw.add_argument("--device", default="auto", choices=["auto", "cuda", "rocm", "xpu", "cpu", "vulkan"])
    p_sw.add_argument("--dry-run", action="store_true")
    p_sw.add_argument("--unload-ollama", action="store_true")
    p_sw.add_argument("--json", action="store_true")
    p_sw.set_defaults(func=_cmd_cover_sweep)

    p_vf = sub.add_parser("verify", help="Verify a melos-provenance/1 manifest.json.")
    p_vf.add_argument("manifest")
    p_vf.add_argument("--base-dir", help="Base directory for relative output paths")
    p_vf.add_argument("--json", action="store_true")
    p_vf.add_argument("--progress-jsonl", default=None, help="Write ui-event/1 NDJSON progress to this file")
    p_vf.set_defaults(func=_cmd_verify)

    p_rt = sub.add_parser("route", help="Compute an Adaptive Orchestrator routing plan (Mode C).")
    p_rt.add_argument("job", help="Path to melos-job/1 JSON")
    p_rt.add_argument("--roster", help="Path to melos-workers/1 JSON (default: ~/.hermes/melos-workers.json)")
    p_rt.add_argument("--dry-run", action="store_true")
    p_rt.add_argument("--json", action="store_true")
    p_rt.set_defaults(func=_cmd_route)

    p_int = sub.add_parser("intent", help="Scaffold or validate structured Lyric Intent & Liner Notes.")
    isub = p_int.add_subparsers(dest="intent_cmd", required=True)
    p_ii = isub.add_parser("init", help="Create lyrics/intent.md template in a track directory.")
    p_ii.add_argument("track_dir", help="Track directory")
    p_ii.add_argument("--title", default="Untitled Track")
    p_ii.add_argument("--thesis", default="Summarize the central message and emotional arc of this track.")
    p_ii.add_argument("--overwrite", action="store_true")
    p_ii.add_argument("--json", action="store_true")
    p_ii.set_defaults(func=_cmd_intent_init)
    p_iv = isub.add_parser("validate", help="Validate an intent.md file.")
    p_iv.add_argument("intent_file", help="Path to intent.md")
    p_iv.add_argument("--json", action="store_true")
    p_iv.set_defaults(func=_cmd_intent_validate)

    p_prof = sub.add_parser("profile", help="List, export, or import portable Sonic Profiles.")
    psub = p_prof.add_subparsers(dest="profile_cmd", required=True)

    p_pe = psub.add_parser("export", help="Export a shareable melos-sonic-profile/1 JSON or .melos-profile.zip bundle.")
    p_pe.add_argument("--name", required=True)
    p_pe.add_argument("--caption", required=True)
    p_pe.add_argument("--analysis", help="Optional analysis.json for target baselines")
    p_pe.add_argument("--vocal-profile", default=DEFAULT_VOCAL_PROFILE)
    p_pe.add_argument("--target-lufs", type=float, default=-16.0)
    p_pe.add_argument("--license", default="CC0-1.0")
    p_pe.add_argument("--reference-slice", help="Optional relative filename of CC0/self-recorded slice")
    p_pe.add_argument("--reference-slice-file", help="Path to CC0/self-recorded <=30s WAV to package in --bundle")
    p_pe.add_argument("--intent-template", help="Optional intent.md template to include in --bundle")
    p_pe.add_argument("--description", default="")
    p_pe.add_argument("--out", help="Output path for standalone sonic-profile.json")
    p_pe.add_argument("--bundle", help="Output path for portable .melos-profile.zip bundle")
    p_pe.add_argument("--json", action="store_true")
    p_pe.set_defaults(func=_cmd_profile_export)

    p_pi = psub.add_parser("import", help="Import a Sonic Profile (.json or .melos-profile.zip) into a song project directory.")
    p_pi.add_argument("profile", help="Path to sonic-profile.json or .melos-profile.zip")
    p_pi.add_argument("dest_dir", nargs="?", help="Destination song project directory")
    p_pi.add_argument("--dest-dir", dest="dest_dir_flag", help="Destination song project directory")
    p_pi.add_argument("--json", action="store_true")
    p_pi.set_defaults(func=_cmd_profile_import)

    p_pl = psub.add_parser("list", help="List built-in starter library styles (plus optional custom styles).")
    p_pl.add_argument("--tag", help="Only show styles carrying this tag (e.g. cyberpunk, acoustic)")
    p_pl.add_argument("--dir", help="Optional custom styles directory merged with the built-in library")
    p_pl.add_argument("--json", action="store_true")
    p_pl.set_defaults(func=_cmd_profile_list)

    p_ss = sub.add_parser("style-sweep", help="Batch-test lyrics across the Starter Style Library.")
    p_ss.add_argument("--lyrics", help="Lyrics text file (or pass --test-lyrics / --quick)")
    p_ss.add_argument("--test-lyrics", action="store_true", help="Use built-in diction test lyrics (How now, brown cow? Unique New York!)")
    p_ss.add_argument("--duration", type=float, help="Optional target clip duration in seconds for each style job")
    p_ss.add_argument("--quick", action="store_true", help="Fast 30s style audition using built-in diction test lyrics")
    p_ss.add_argument("--profiles", default="all", help="Comma-separated style ids, or 'all' (default)")
    p_ss.add_argument("--styles-dir", help="Optional custom styles directory merged with the built-in library")
    p_ss.add_argument("--vocal-profile", choices=sorted(VALID_VOCAL_PROFILES), help="Override qa.vocal_profile for every style (e.g. single_female)")
    p_ss.add_argument("--seeds", default="101", help="Comma-separated seeds (default: 101)")
    p_ss.add_argument("--mode", choices=["text2music", "cover"], default="text2music")
    p_ss.add_argument("--src-audio", help="Source audio for --mode cover")
    p_ss.add_argument("--out-dir", help="Output directory (default: ./style-sweep)")
    p_ss.add_argument("--dry-run", action="store_true", help="Write jobs and routing plan without rendering")
    p_ss.add_argument("--unload-ollama", action="store_true", help="Unload Ollama models before rendering")
    p_ss.add_argument("--roster", help="Worker roster for the routing plan (default: ~/.hermes/melos-workers.json)")
    p_ss.add_argument("--device", default="auto")
    p_ss.add_argument("--json", action="store_true")
    p_ss.set_defaults(func=_cmd_style_sweep)

    p_prod = sub.add_parser(
        "produce",
        aliases=["qa-loop"],
        help="Closed-loop render, QA, reject, remediate, and retry until QA passes.",
    )
    p_prod.add_argument("job", help="Path to job.json")
    p_prod.add_argument("--out-dir", help="Output directory for attempts, release, and manifest")
    p_prod.add_argument("--max-attempts", type=int, default=3)
    p_prod.add_argument("--must-contain", action="append", default=[], help="Required lyric word (repeatable)")
    p_prod.add_argument("--max-above-380", type=float, default=0.10, help="Max share of voiced frames above 380 Hz")
    p_prod.add_argument("--min-lyric-recall", type=float, default=0.70)
    p_prod.add_argument(
        "--require-natural-vocals",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Fail takes with formant-mismatch ('elf') vocals (default: true)",
    )
    p_prod.add_argument(
        "--no-ship-on-fail",
        dest="no_ship_on_fail",
        action="store_true",
        default=True,
        help="Refuse to export a release when all attempts fail (default: true)",
    )
    p_prod.add_argument(
        "--ship-on-fail",
        dest="no_ship_on_fail",
        action="store_false",
        help="Allow shipping the best failing attempt (same as --allow-best-effort)",
    )
    p_prod.add_argument("--allow-best-effort", action="store_true", help="Export best failing attempt as best_effort.*")
    p_prod.add_argument("--max-trailing-silence-s", type=float, default=3.0)
    p_prod.add_argument("--low-register-reference", help="Reference slice used when remediation swaps the anchor")
    p_prod.add_argument("--device", default="auto", choices=["auto", "cuda", "rocm", "xpu", "cpu", "vulkan"])
    p_prod.add_argument("--no-separate", action="store_true", help="Skip stem separation; vocal gates run on the mix")
    p_prod.add_argument("--critic", action="store_true", help="Also run the optional Tier 2 critic")
    resume_group = p_prod.add_mutually_exclusive_group()
    resume_group.add_argument("--resume", action="store_true", help="Reuse a passing take or archive previous output and retry")
    resume_group.add_argument("--reroll", action="store_true", help="Archive previous output and render a new take with a new seed")
    p_prod.add_argument("--progress-jsonl", default=None, help="Write ui-event/1 NDJSON progress to this file")
    p_prod.add_argument("--json", action="store_true")
    p_prod.set_defaults(func=_cmd_produce)

    p_tui = sub.add_parser("tui", help="Open the terminal health monitor for a Melos job.")
    p_tui.add_argument("input", nargs="?", default="job.json", help="Melos job file (default: job.json)")
    p_tui.add_argument("--out-dir", help="Output directory shown and used by the TUI")
    p_tui.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cuda", "rocm", "xpu", "cpu", "vulkan"],
        help="Target accelerator device",
    )
    p_tui.add_argument("--max-attempts", type=int, default=3, help="Positive integer forwarded to melos produce")
    p_tui.add_argument("--snapshot", action="store_true", help="Print ui-state/1 JSON and exit")
    p_tui.set_defaults(func=_cmd_tui)

    p_next = sub.add_parser("next", help="Print the guided next action.")
    p_next.add_argument("input", nargs="?", default="job.json")
    p_next.add_argument("--out-dir")
    p_next.add_argument("--json", action="store_true")
    p_next.set_defaults(func=_cmd_next)

    p_where = sub.add_parser("where", help="Print discovered Melos, skill, model, and project paths.")
    p_where.add_argument("--json", action="store_true")
    p_where.add_argument("--no-write-config", action="store_true", help="Do not create or update the shared paths config")
    p_where.set_defaults(func=_cmd_where)

    p_proj = sub.add_parser("projects", help="List song-project tracks from discovered project roots.")
    p_proj.add_argument("--json", action="store_true")
    p_proj.set_defaults(func=_cmd_projects)

    p_status = sub.add_parser("status", help="Show running or detached Melos jobs.")
    p_status.add_argument("--json", action="store_true")
    p_status.set_defaults(func=_cmd_status)

    p_clean = sub.add_parser("clean", help="Prune failed takes and temp files. Dry-run unless --apply.")
    p_clean.add_argument("--dry-run", action="store_true", default=True, help="Show candidates without deleting (default)")
    p_clean.add_argument("--apply", action="store_true", help="Delete the dry-run candidates")
    p_clean.add_argument("--json", action="store_true")
    p_clean.set_defaults(func=_cmd_clean)

    p_at = sub.add_parser(
        "agent-test",
        help="Run the agent-in-the-loop battery graded against expected samples.",
    )
    p_at.add_argument("--backend", choices=["mock", "real"], default="mock", help="mock: tone generator, no GPU; real: ACE-Step")
    p_at.add_argument("--agent", choices=["auto", "hermes", "stub"], default="auto")
    p_at.add_argument("--model", default=None, help="Hermes model override (default: MELOS_AGENT_MODEL or qwen2.5:9b)")
    p_at.add_argument("--scenario", action="append", default=[], help="Scenario id (repeatable)")
    p_at.add_argument("--keep-workspace", action="store_true")
    p_at.add_argument("--json", action="store_true")
    p_at.set_defaults(func=_cmd_agent_test)

    p_ps = sub.add_parser("pitch-shift", help="Guarded DSP pitch shift (refuses shifts beyond +/-2 semitones).")
    p_ps.add_argument("audio", help="Input WAV")
    p_ps.add_argument("--semitones", type=float, required=True)
    p_ps.add_argument("--out", required=True)
    p_ps.add_argument("--allow-unsafe-pitch-shift", action="store_true", help="Explicitly bypass the guardrail")
    p_ps.add_argument("--json", action="store_true")
    p_ps.set_defaults(func=_cmd_pitch_shift)

    return ap


_PROGRESS_STEPS = {
    "validate": "validate",
    "produce": "produce",
    "qa-loop": "produce",
    "verify": "verify",
}
_PROGRESS_RESERVED = {"manifest.json", "shots.json", "job.json", "qa_loop_report.json", "qa.json"}


def _progress_input_paths(args: argparse.Namespace) -> list[Path]:
    paths: list[Path] = []
    for attr in ("job", "manifest", "input"):
        value = getattr(args, attr, None)
        if value:
            paths.append(Path(value))
    return paths


def _validate_progress_path(args: argparse.Namespace, path: Path) -> str | None:
    resolved = path.expanduser().resolve()
    if resolved.name in _PROGRESS_RESERVED:
        return "--progress-jsonl must name a separate event file"
    for candidate in _progress_input_paths(args):
        try:
            if candidate.expanduser().resolve() == resolved:
                return "--progress-jsonl must name a separate event file"
        except OSError:
            continue
    return None


def _cmd_next(args: argparse.Namespace) -> int:
    from melos.mitos_guide import melos_next_payload

    input_path = Path(args.input).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve() if args.out_dir else (input_path.parent / f"{input_path.stem}_produce")
    payload = melos_next_payload({"input": str(input_path), "out_dir": str(out_dir)})
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(payload["action"]["what"])
    return 0 if payload.get("ok") else 1


def _cmd_tui(args: argparse.Namespace) -> int:
    from melos.ui_manifest import load_state

    if int(args.max_attempts) < 1:
        print("melos tui: --max-attempts must be a positive integer", file=sys.stderr)
        return 2
    input_path = Path(args.input).expanduser()
    try:
        resolved_input = input_path.resolve()
        project_dir = resolved_input.parent
        out_dir = (
            Path(args.out_dir).expanduser().resolve()
            if args.out_dir
            else (project_dir / f"{resolved_input.stem}_produce")
        )
        state = load_state(resolved_input, out_dir, device=args.device)
    except ValueError as exc:
        print(f"melos tui: {exc}", file=sys.stderr)
        return 2
    if args.snapshot:
        from melos.human_command import current_argv, enrich_json_payload

        print(json.dumps(enrich_json_payload(state, current_argv()), indent=2))
        return 0
    if not sys.stdin.isatty() or not sys.stdout.isatty():
        print("melos tui requires an interactive terminal; use --snapshot for JSON state", file=sys.stderr)
        return 2
    try:
        import textual  # noqa: F401
    except ImportError:
        print(
            'melos tui requires the optional Textual dependency. Install it from the Melos checkout with: python -m pip install -e ".[tui]"',
            file=sys.stderr,
        )
        return 2
    config = {
        "input": str(resolved_input),
        "out_dir": str(out_dir),
        "device": args.device,
        "max_attempts": int(args.max_attempts),
    }
    from melos.tui import run_app

    return int(run_app(config) or 0)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    raw_argv = list(argv) if argv is not None else sys.argv[1:]
    os.environ["MELOS_CLI_ARGV"] = "\x1f".join(raw_argv)
    if getattr(args, "cmd", None) == "tui" and int(getattr(args, "max_attempts", 3)) < 1:
        parser.error("--max-attempts must be a positive integer")
    progress_path = getattr(args, "progress_jsonl", None)
    if not progress_path:
        return int(args.func(args))
    event_path = Path(progress_path)
    error = _validate_progress_path(args, event_path)
    if error:
        print(error, file=sys.stderr)
        return 2
    step = _PROGRESS_STEPS.get(getattr(args, "cmd", ""), getattr(args, "cmd", "produce"))
    import signal
    import threading

    from melos.ui_state import event_session

    previous_term = None

    def _on_term(signum, frame):  # noqa: ARG001
        raise KeyboardInterrupt

    in_main = False
    try:
        in_main = threading.current_thread() is threading.main_thread()
    except Exception:  # noqa: BLE001
        in_main = False
    if in_main:
        previous_term = signal.getsignal(signal.SIGTERM)
        signal.signal(signal.SIGTERM, _on_term)
    try:
        with event_session(event_path, step) as writer:
            writer.emit("run_started")
            try:
                code = int(args.func(args))
            except KeyboardInterrupt:
                writer.emit("run_finished", exit_code=130, cancelled=True)
                raise
            except Exception as exc:
                writer.emit("run_finished", exit_code=1, message=exc.__class__.__name__)
                raise
            writer.emit("run_finished", exit_code=code)
            return code
    finally:
        if in_main and previous_term is not None:
            signal.signal(signal.SIGTERM, previous_term)


if __name__ == "__main__":
    sys.exit(main())
