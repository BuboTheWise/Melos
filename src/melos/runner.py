"""Job runner, linear mastering, multi-variant sweeps, and engine-backed fix-word.

Wires ACE-Step 1.5 execution into melos run, melos cover-sweep, and melos fix-word
with automatic Ollama VRAM handoff (keep_alive: 0), pure linear mastering to
target_lufs with -1.0 dBTP true-peak ceiling, clean unwatermarked exports,
Tier 1 QA evaluation, and verifiable melos-provenance/1 manifests.
"""

from __future__ import annotations

import copy
import gc
import json
import shutil
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from melos.analyze import load_cached_analysis
from melos.audio_io import export_clean_audio, measure_lufs, read_wav, to_mono, write_wav
from melos.engine import (
    EngineBackend,
    EngineRequest,
    SubprocessAceStepBackend,
    check_reference_audio_warnings,
    resolve_device,
    resolve_engine_backend,
)
from melos.provenance import build_manifest, verify_manifest, write_manifest
from melos.qa import check_edit_integrity, evaluate_audio
from melos.schema import DEFAULT_VOCAL_PROFILE, validate_job
from melos.splice import splice_vocal_stem
from melos.vram import vram_handoff


def linear_master(
    samples: np.ndarray,
    sr: int,
    *,
    target_lufs: float = -16.0,
    true_peak_ceiling_dbtp: float = -1.0,
    pitch_shift_semitones: float | None = None,
    allow_unsafe_pitch_shift: bool = False,
    qa_config: dict[str, Any] | None = None,
) -> tuple[np.ndarray, dict[str, float]]:
    """Apply pure linear gain to target_lufs while enforcing true-peak ceiling.

    Mastering never pitch-shifts by default. If a caller requests a DSP pitch
    shift, it is refused when it exceeds +/-2.0 semitones unless
    allow_unsafe_pitch_shift is set (formant-mismatch "elf" guardrail).
    """
    if pitch_shift_semitones is not None:
        from melos.pitch_guard import assert_dsp_pitch_shift_allowed

        assert_dsp_pitch_shift_allowed(
            float(pitch_shift_semitones),
            allow_unsafe=allow_unsafe_pitch_shift,
            qa_config=qa_config,
        )
    x = np.asarray(samples, dtype=np.float32)
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tf:
        write_wav(tf.name, x, sr)
        measured = measure_lufs(tf.name)

    in_lufs = float(measured["integrated_lufs"])
    in_peak = float(np.max(np.abs(x)) + 1e-12)
    in_peak_db = 20.0 * float(np.log10(in_peak))

    gain_db = target_lufs - in_lufs
    max_gain_db = true_peak_ceiling_dbtp - in_peak_db
    applied_gain_db = min(gain_db, max_gain_db)
    applied_gain_db = float(np.clip(applied_gain_db, -30.0, 24.0))

    lin = float(10.0 ** (applied_gain_db / 20.0))
    mastered = np.clip(x * lin, -1.0, 1.0).astype(np.float32)

    out_peak = float(np.max(np.abs(mastered)) + 1e-12)
    out_peak_db = round(20.0 * float(np.log10(out_peak)), 2)
    return mastered, {
        "input_lufs": round(in_lufs, 2),
        "target_lufs": round(target_lufs, 2),
        "applied_gain_db": round(applied_gain_db, 2),
        "output_peak_dbtp": out_peak_db,
        "true_peak_ceiling_dbtp": round(true_peak_ceiling_dbtp, 2),
    }


def concat_parts(
    part_arrays: list[np.ndarray],
    sr: int,
    *,
    crossfade_s: float = 0.05,
) -> np.ndarray:
    """Concatenate rendered parts with linear equal-power crossfades."""
    if not part_arrays:
        raise ValueError("No audio parts to concatenate")
    if len(part_arrays) == 1:
        return part_arrays[0]

    first = part_arrays[0]
    n_ch = first.shape[1] if first.ndim == 2 else 1

    def _match_ch(arr: np.ndarray) -> np.ndarray:
        if n_ch == 1:
            return to_mono(arr)
        if arr.ndim == 1:
            return np.stack([arr] * n_ch, axis=-1)
        return arr[:, :n_ch]

    out = _match_ch(first).astype(np.float32)
    xf = max(1, int(round(crossfade_s * sr)))
    for nxt_raw in part_arrays[1:]:
        nxt = _match_ch(nxt_raw).astype(np.float32)
        fade = min(xf, len(out) // 2, len(nxt) // 2)
        if fade <= 1:
            out = np.concatenate([out, nxt], axis=0)
            continue
        t = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        if n_ch > 1:
            t = t[:, None]
        blended = out[-fade:] * (1.0 - t) + nxt[:fade] * t
        out = np.concatenate([out[:-fade], blended, nxt[fade:]], axis=0)
    return np.clip(out, -1.0, 1.0)


def _splice_repaint_window(
    src_samples: np.ndarray,
    repainted_samples: np.ndarray,
    sr: int,
    start_s: float,
    end_s: float,
    crossfade_s: float = 0.03,
) -> np.ndarray:
    """Splice only [start_s, end_s] from repainted_samples back into src_samples."""
    n = min(len(src_samples), len(repainted_samples))
    src = src_samples[:n].astype(np.float32)
    rep = repainted_samples[:n].astype(np.float32)
    if src.ndim != rep.ndim:
        if src.ndim == 1:
            rep = to_mono(rep)
        else:
            rep = np.stack([to_mono(rep)] * src.shape[1], axis=-1)

    i0 = max(0, min(n, int(round(start_s * sr))))
    i1 = n if end_s < 0 else max(i0, min(n, int(round(end_s * sr))))
    if i1 <= i0:
        return src

    xf = min(int(round(crossfade_s * sr)), (i1 - i0) // 2)
    mask = np.zeros(n, dtype=np.float32)
    mask[i0:i1] = 1.0
    if xf > 0:
        ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, xf, dtype=np.float32)))
        mask[i0 : i0 + xf] = ramp
        mask[i1 - xf : i1] = ramp[::-1]
    if src.ndim == 2:
        mask = mask[:, None]
    return np.clip(src * (1.0 - mask) + rep * mask, -1.0, 1.0)


def _resolve_path(val: str | None, job_dir: Path | None) -> Path | None:
    if not val:
        return None
    p = Path(val)
    if p.is_file() or job_dir is None:
        return p
    cand = job_dir / p
    return cand if cand.is_file() else p


def _export_review(master_wav: Path, out_dir: Path) -> Path:
    """Export clean unwatermarked review encode (MP3 when encoder exists, else WAV)."""
    if shutil.which("ffmpeg"):
        mp3_path = out_dir / "review.mp3"
        try:
            export_clean_audio(master_wav, mp3_path, bitrate="192k")
            if mp3_path.is_file() and mp3_path.stat().st_size > 0:
                return mp3_path
        except Exception:
            mp3_path.unlink(missing_ok=True)
        wav_path = out_dir / "review.wav"
        export_clean_audio(master_wav, wav_path)
        return wav_path
    review_wav = out_dir / "review.wav"
    shutil.copy2(master_wav, review_wav)
    return review_wav


def _load_job(job_or_path: dict[str, Any] | str | Path) -> tuple[dict[str, Any], Path | None]:
    if isinstance(job_or_path, dict):
        return copy.deepcopy(job_or_path), None
    jp = Path(job_or_path)
    return json.loads(jp.read_text(encoding="utf-8")), jp


def run_job(
    job_or_path: dict[str, Any] | str | Path,
    *,
    out_dir: str | Path,
    device: str = "auto",
    unload_ollama: bool = True,
    backend: EngineBackend | None = None,
    install_dir: str | Path | None = None,
    render_label: str | None = None,
) -> dict[str, Any]:
    """Execute a validated melos-job/1 (text2music, cover, or repaint)."""
    job, job_path = _load_job(job_or_path)
    errors = validate_job(job)
    if errors:
        return {"ok": False, "errors": errors}

    job_dir = job_path.parent if job_path is not None else None
    od = Path(out_dir)
    od.mkdir(parents=True, exist_ok=True)

    saved_job_path = od / "job.json"
    saved_job_path.write_text(json.dumps(job, indent=2) + "\n", encoding="utf-8")

    eng: EngineBackend = (
        backend
        if backend is not None
        else resolve_engine_backend(install_dir=install_dir)
    )
    resolved_dev = resolve_device(device)

    mode = str(job["mode"])
    caption = str(job["caption"])
    seeds = list(job["seeds"])
    seed = int(seeds[0])
    target_lufs = float(job.get("target_lufs", -16.0))
    qa_cfg = job.get("qa") or {}
    vocal_profile = str(qa_cfg.get("vocal_profile", DEFAULT_VOCAL_PROFILE))
    lufs_tol = float(qa_cfg.get("lufs_tolerance", 1.5))

    ref_audio = _resolve_path(job.get("reference_audio"), job_dir)
    north_star = _resolve_path(job.get("north_star"), job_dir)

    warnings: list[str] = check_reference_audio_warnings(ref_audio)
    part_arrays: list[np.ndarray] = []
    part_sr: int | None = None
    engine_name = "ace-step-1.5"
    engine_commit: str | None = None
    all_lyrics: list[str] = []
    repaint_src_for_qa: Path | None = None
    repaint_win_for_qa: tuple[float, float] | None = None

    with vram_handoff(enabled=unload_ollama) as handoff:
        for idx, part in enumerate(job["parts"]):
            pid = str(part["id"])
            lyrics = str(part.get("lyrics", ""))
            if lyrics:
                all_lyrics.append(lyrics)
            src_audio = _resolve_path(part.get("src_audio"), job_dir)
            part_wav = od / f"part_{idx:02d}_{pid}.wav"

            req = EngineRequest(
                mode=mode,
                caption=caption,
                lyrics=lyrics,
                seed=seed,
                out_wav=part_wav,
                part_id=pid,
                duration_s=part.get("duration_s"),
                bpm=job.get("bpm"),
                keyscale=job.get("keyscale"),
                src_audio=src_audio,
                reference_audio=ref_audio,
                audio_cover_strength=part.get(
                    "audio_cover_strength", job.get("audio_cover_strength")
                ),
                inference_steps=job.get("inference_steps"),
                shift=job.get("shift"),
                repainting_start=part.get("repainting_start"),
                repainting_end=part.get("repainting_end"),
                device=resolved_dev,
            )
            res = eng.render(req)
            engine_name = res.engine_name
            engine_commit = res.engine_commit
            warnings.extend(res.warnings)

            samples, sr = read_wav(res.out_wav)
            if part_sr is None:
                part_sr = sr

            # FR-3: For surgical repaint, preserve untouched spans outside window
            if mode == "repaint" and src_audio is not None and src_audio.is_file():
                r_start = float(part.get("repainting_start", 0.0))
                r_end = float(part.get("repainting_end", -1.0))
                src_samples, _ = read_wav(src_audio)
                eff_end = len(src_samples) / sr if r_end < 0 else r_end
                integ = check_edit_integrity(src_samples, samples, sr, r_start, eff_end)
                if integ["status"] != "pass":
                    samples = _splice_repaint_window(
                        src_samples, samples, sr, r_start, eff_end
                    )
                    write_wav(part_wav, samples, sr)
                    warnings.append(
                        f"Repaint part '{pid}' drifted outside [{r_start:.2f}s, {eff_end:.2f}s]; "
                        "spliced repainted window cleanly back into src_audio."
                    )
                if repaint_src_for_qa is None:
                    repaint_src_for_qa = src_audio
                    repaint_win_for_qa = (r_start, eff_end)

            part_arrays.append(samples)
            gc.collect()

    assert part_sr is not None
    combined = concat_parts(part_arrays, part_sr)
    mastered, master_stats = linear_master(
        combined, part_sr, target_lufs=target_lufs, true_peak_ceiling_dbtp=-1.0
    )
    master_wav = od / "master.wav"
    write_wav(master_wav, mastered, part_sr)

    review_path = _export_review(master_wav, od)

    qa_report = evaluate_audio(
        master_wav,
        north_star=north_star if north_star and north_star.is_file() else None,
        vocal_profile=vocal_profile,
        target_lufs=target_lufs,
        lufs_tolerance=lufs_tol,
        edit_source=repaint_src_for_qa,
        edit_window=repaint_win_for_qa,
        qa_config=qa_cfg,
    )
    qa_path = od / "qa.json"
    qa_path.write_text(json.dumps(qa_report, indent=2) + "\n", encoding="utf-8")

    manifest = build_manifest(
        track=str(job["track"]),
        render=render_label or str(job["version"]),
        outputs=[master_wav, review_path],
        base_dir=od,
        job_path=saved_job_path,
        caption=caption,
        lyrics="\n\n".join(all_lyrics),
        seeds=[seed],
        engine_name=engine_name,
        engine_commit=engine_commit,
        qa_path=qa_path,
        qa_status=str(qa_report["status"]),
        backend=resolved_dev,
    )
    manifest_path = write_manifest(manifest, od / "manifest.json")
    verify_res = verify_manifest(manifest_path, base_dir=od)

    return {
        "ok": bool(verify_res["ok"]),
        "job_id": job["job_id"],
        "track": job["track"],
        "version": job["version"],
        "mode": mode,
        "device": resolved_dev,
        "master_wav": master_wav.name,
        "review_file": review_path.name,
        "qa_file": qa_path.name,
        "qa_status": qa_report["status"],
        "failed_gates": qa_report.get("failed_gates", []),
        "mastering": master_stats,
        "manifest_file": manifest_path.name,
        "manifest_verified": verify_res["ok"],
        "warnings": warnings,
        "vram_handoff": handoff,
        "qa": qa_report,
    }


def rank_variants(variant_results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Rank sweep variants: passing first, fewer failed gates, higher north-star sim."""

    def _sort_key(item: dict[str, Any]) -> tuple[int, int, float, float]:
        passed = 0 if item.get("qa_status") == "pass" else 1
        failed_count = len(item.get("failed_gates") or [])
        qa = item.get("qa") or {}
        gates = qa.get("gates") or {}
        sim = (gates.get("north_star_similarity") or {}).get("cosine_similarity")
        sim_score = -float(sim) if sim is not None else 0.0
        lufs_gate = gates.get("loudness") or {}
        in_lufs = lufs_gate.get("integrated_lufs")
        tgt_lufs = lufs_gate.get("target_lufs", -16.0)
        lufs_err = abs(float(in_lufs) - float(tgt_lufs)) if in_lufs is not None else 99.0
        return (passed, failed_count, sim_score, lufs_err)

    ranked = sorted(variant_results, key=_sort_key)
    for idx, item in enumerate(ranked, start=1):
        item["rank"] = idx
    return ranked


def _render_comparison_md(job: dict[str, Any], ranked: list[dict[str, Any]]) -> str:
    bt = chr(96)
    lines = [
        f"# Cover Sweep Comparison -- {job['track']} ({job['version']})",
        "",
        f"- **Job ID:** {bt}{job['job_id']}{bt}",
        f"- **Mode:** {bt}{job['mode']}{bt}",
        f"- **Variants evaluated:** {len(ranked)}",
        "",
        "| Rank | Variant | QA Status | Failed Gates | LUFS | Peak (dBTP) | North-Star Sim |",
        "|---:|---|---|---:|---:|---:|---:|",
    ]
    for r in ranked:
        qa = r.get("qa") or {}
        gates = qa.get("gates") or {}
        lufs = (gates.get("loudness") or {}).get("integrated_lufs")
        peak = (gates.get("loudness") or {}).get("true_peak_dbtp")
        sim = (gates.get("north_star_similarity") or {}).get("cosine_similarity")
        lufs_s = f"{lufs:.2f}" if lufs is not None else "n/a"
        peak_s = f"{peak:.2f}" if peak is not None else "n/a"
        sim_s = f"{sim:.4f}" if sim is not None else "n/a"
        lines.append(
            f"| {r['rank']} | {bt}{r['variant_id']}{bt} | {bt}{r['qa_status']}{bt} | "
            f"{len(r.get('failed_gates') or [])} | {lufs_s} | {peak_s} | {sim_s} |"        )
    lines.append("")
    return "\n".join(lines)


def _apply_variant_overrides(
    base_job: dict[str, Any], variant: dict[str, Any], seed: int
) -> dict[str, Any]:
    sub = copy.deepcopy(base_job)
    sub.pop("variants", None)
    sub["seeds"] = [seed]
    for key in ("caption", "audio_cover_strength", "reference_audio", "inference_steps", "shift", "qa"):
        if key in variant:
            sub[key] = copy.deepcopy(variant[key])
    if "repainting_start" in variant or "repainting_end" in variant:
        for part in sub["parts"]:
            if "repainting_start" in variant:
                part["repainting_start"] = variant["repainting_start"]
            if "repainting_end" in variant:
                part["repainting_end"] = variant["repainting_end"]
    return sub


def run_cover_sweep(
    job_or_path: dict[str, Any] | str | Path,
    *,
    out_dir: str | Path | None = None,
    device: str = "auto",
    unload_ollama: bool = True,
    backend: EngineBackend | None = None,
    dry_run: bool = False,
    install_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Plan (--dry-run) or execute a multi-variant cover sweep and rank outputs."""
    job, job_path = _load_job(job_or_path)
    errors = validate_job(job)
    if errors:
        return {"ok": False, "errors": errors}

    variants = job.get("variants") or [{"id": "base"}]
    tasks: list[dict[str, Any]] = []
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

    if dry_run:
        return {
            "ok": True,
            "dry_run": True,
            "job_id": job["job_id"],
            "mode": job["mode"],
            "task_count": len(tasks),
            "tasks": tasks,
        }

    od = Path(out_dir) if out_dir is not None else Path("sweep_out")
    od.mkdir(parents=True, exist_ok=True)
    variants_root = od / "variants"
    variants_root.mkdir(parents=True, exist_ok=True)

    with vram_handoff(enabled=unload_ollama) as handoff:
        variant_summaries: list[dict[str, Any]] = []
        for v in variants:
            vid = str(v["id"])
            v_seeds = v.get("seeds") or job["seeds"]
            for seed in v_seeds:
                run_id = vid if len(v_seeds) == 1 else f"{vid}_s{seed}"
                v_job = _apply_variant_overrides(job, v, int(seed))
                v_dir = variants_root / run_id
                if job_path is not None:
                    job_dir = job_path.parent
                    for part in v_job["parts"]:
                        if part.get("src_audio"):
                            rp = _resolve_path(part["src_audio"], job_dir)
                            if rp is not None:
                                part["src_audio"] = str(rp)
                    for k in ("reference_audio", "north_star"):
                        if v_job.get(k):
                            rp = _resolve_path(v_job[k], job_dir)
                            if rp is not None:
                                v_job[k] = str(rp)

                res = run_job(
                    v_job,
                    out_dir=v_dir,
                    device=device,
                    unload_ollama=False,
                    backend=backend,
                    install_dir=install_dir,
                    render_label=f"{job['version']}-{run_id}",
                )
                variant_summaries.append(
                    {
                        "variant_id": run_id,
                        "seed": int(seed),
                        "dir": f"variants/{run_id}",
                        "ok": res["ok"],
                        "qa_status": res.get("qa_status", "fail"),
                        "failed_gates": res.get("failed_gates", []),
                        "master_wav": f"variants/{run_id}/{res.get('master_wav', 'master.wav')}",
                        "manifest_file": f"variants/{run_id}/{res.get('manifest_file', 'manifest.json')}",
                        "qa": res.get("qa"),
                    }
                )

    ranked = rank_variants(variant_summaries)
    comparison = {
        "schema": "melos-comparison/1",
        "job_id": job["job_id"],
        "track": job["track"],
        "version": job["version"],
        "mode": job["mode"],
        "variant_count": len(ranked),
        "winner": ranked[0]["variant_id"] if ranked else None,
        "ranked": [
            {k: v for k, v in r.items() if k != "qa"} for r in ranked
        ],
    }
    comp_json = od / "comparison.json"
    comp_md = od / "comparison.md"
    comp_json.write_text(json.dumps(comparison, indent=2) + "\n", encoding="utf-8")
    comp_md.write_text(_render_comparison_md(job, ranked), encoding="utf-8")

    return {
        "ok": True,
        "dry_run": False,
        "job_id": job["job_id"],
        "mode": job["mode"],
        "task_count": len(tasks),
        "variant_count": len(ranked),
        "winner": comparison["winner"],
        "comparison_json": comp_json.name,
        "comparison_md": comp_md.name,
        "ranked": comparison["ranked"],
        "vram_handoff": handoff,
    }


def run_fix_word(
    *,
    src_mix: str | Path,
    out_wav: str | Path,
    src_vocal: str | Path | None = None,
    patch_vocal: str | Path | None = None,
    analysis_path: str | Path | None = None,
    word: str | None = None,
    start_s: float | None = None,
    end_s: float | None = None,
    pad_s: float = 0.08,
    crossfade_s: float = 0.03,
    match_rms: bool = True,
    repaint: bool = False,
    caption: str = "",
    lyrics: str = "",
    seed: int = 42,
    device: str = "auto",
    unload_ollama: bool = True,
    backend: EngineBackend | None = None,
    install_dir: str | Path | None = None,
    run_qa: bool = False,
    vocal_profile: str = DEFAULT_VOCAL_PROFILE,
    write_provenance: bool = False,
) -> dict[str, Any]:
    """Repair a phrase via vocal-only stem splice, optionally invoking repaint first."""
    cached_info: dict[str, Any] | None = None
    resolved_src_vocal: Path | None = Path(src_vocal) if src_vocal is not None else None

    if analysis_path is not None:
        cached_info = load_cached_analysis(analysis_path, expected_audio=src_mix)
        if resolved_src_vocal is None and cached_info["vocal_stem_path"] is not None:
            resolved_src_vocal = cached_info["vocal_stem_path"]
        if (start_s is None or end_s is None) and word:
            target = word.strip().lower().strip(".,!?")
            for w in cached_info["words"]:
                if str(w.get("word", "")).strip().lower().strip(".,!?") == target:
                    start_s = max(0.0, float(w["start"]) - pad_s)
                    end_s = float(w["end"]) + pad_s
                    break

    if start_s is None or end_s is None:
        return {
            "ok": False,
            "error": "Provide --start-s and --end-s, or --word with --analysis containing word timestamps.",
        }

    if resolved_src_vocal is None or not resolved_src_vocal.is_file():
        return {
            "ok": False,
            "error": "Provide --src-vocal or --analysis with cached stems/vocals.wav.",
        }

    out_p = Path(out_wav)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    resolved_patch_vocal: Path | None = Path(patch_vocal) if patch_vocal is not None else None

    with vram_handoff(enabled=unload_ollama) as handoff:
        if repaint or (resolved_patch_vocal is None and backend is not None):
            eng: EngineBackend = (
                backend
                if backend is not None
                else SubprocessAceStepBackend(install_dir=install_dir)
            )
            repainted_wav = out_p.with_suffix(".repainted.wav")
            req = EngineRequest(
                mode="repaint",
                caption=caption or "clean vocal repaint",
                lyrics=lyrics or (word or ""),
                seed=seed,
                out_wav=repainted_wav,
                part_id="fix-word",
                src_audio=resolved_src_vocal,
                repainting_start=start_s,
                repainting_end=end_s,
                device=resolve_device(device),
            )
            eng.render(req)
            resolved_patch_vocal = repainted_wav

        if resolved_patch_vocal is None or not resolved_patch_vocal.is_file():
            return {
                "ok": False,
                "error": "Provide --patch-vocal or enable --repaint to generate a patch window.",
            }

        mix_arr, sr = read_wav(src_mix)
        src_voc_arr, _ = read_wav(resolved_src_vocal)
        patch_voc_arr, _ = read_wav(resolved_patch_vocal)
        res = splice_vocal_stem(
            mix_arr,
            src_voc_arr,
            patch_voc_arr,
            sr,
            start_s=start_s,
            end_s=end_s,
            crossfade_s=crossfade_s,
            match_rms=match_rms,
        )
        write_wav(out_p, res["mix"], sr)

    payload: dict[str, Any] = {
        "ok": True,
        "out": out_p.name,
        "start_s": res["start_s"],
        "end_s": res["end_s"],
        "gain_db": res["gain_db"],
        "max_boundary_jump": res["max_boundary_jump"],
        "used_repaint": bool(repaint or (patch_vocal is None and backend is not None)),
        "used_cached_analysis": cached_info is not None,
    }
    if cached_info is not None and cached_info["sha256_match"] is not None:
        payload["analysis_sha256_match"] = cached_info["sha256_match"]

    qa_path: Path | None = None
    qa_status: str | None = None
    if run_qa:
        qa_rep = evaluate_audio(
            out_p,
            vocal_profile=vocal_profile,
            edit_source=src_mix,
            edit_window=(res["start_s"], res["end_s"]),
        )
        qa_path = out_p.with_suffix(".qa.json")
        qa_path.write_text(json.dumps(qa_rep, indent=2) + "\n", encoding="utf-8")
        qa_status = str(qa_rep["status"])
        payload["qa_status"] = qa_status
        payload["qa_file"] = qa_path.name

    if write_provenance:
        manifest = build_manifest(
            track=Path(src_mix).stem,
            render=out_p.stem,
            outputs=[out_p],
            base_dir=out_p.parent,
            caption=caption or None,
            lyrics=lyrics or word or None,
            seeds=[seed] if payload["used_repaint"] else [],
            qa_path=qa_path,
            qa_status=qa_status,
            backend=resolve_device(device),
        )
        m_path = write_manifest(manifest, out_p.parent / "manifest.json")
        payload["manifest_file"] = m_path.name
        payload["manifest_verified"] = verify_manifest(m_path, base_dir=out_p.parent)["ok"]

    if unload_ollama:
        payload["vram_handoff"] = handoff
    return payload
