"""North-star analysis and cached diagnostics (melos analyze).

Pre-calculates and caches a versioned melos-analysis/1 JSON containing:
- tempo and beat grid
- silent-gap map with beat-aligned cut suggestions
- optional non-Meta stem separation via audio-separator (BS-RoFormer / Mel-RoFormer / MDX)
- optional local faster-whisper word & line timestamps (lines.json, lines.srt, lines.words.json)
- per-section vocal F0, F1/F2/F3 formants, high-note share, backing grit, and loudness baselines

All paths written into analysis.json are strictly relative filenames (OPSEC).
All separator and transcription model IDs are validated through check_model_policy (LIC-2).
"""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
from pathlib import Path
from typing import Any, Callable

import numpy as np

from melos.audio_io import measure_lufs, read_wav, to_mono, write_wav
from melos.provenance import sha256_file
from melos.qa import analyze_vocal_windows, check_backing_grit, check_register
from melos.schema import ANALYSIS_SCHEMA, check_model_policy


def _resolve_pinned_separator() -> Path:
    """Resolve separator model from pinned layout at install_dir/checkpoints/separator/.

    This resolves to a relative path within the pinned engine layout (not hardcoded).
    See pins.json for role-based model specification.
    """
    try:
        import melos.paths as pms
        base = Path(pms.install_dir())
        sep_path = base / "checkpoints" / "separator"
        if not sep_path.exists():
            # Fall back to relative filename from docs/specs/engine-pins.json
            return Path("model_bs_roformer_ep_317_sdr_12.9755.ckpt")
        
        items = list(sep_path.iterdir())
        if items:
            # Return first available model as relative path reference
            return items[0].name if items[0].is_file() else str(items[0])
    except Exception:
        pass
    return Path("model_bs_roformer_ep_317_sdr_12.9755.ckpt")


def _resolve_pinned_whisper() -> Path:
    """Resolve whisper model from pinned layout at install_dir/checkpoints/whisper/.

    This resolves to a relative path within the pinned engine layout (not hardcoded).
    See pins.json for role-based model specification.
    """
    try:
        import melos.paths as pms
        base = Path(pms.install_dir())
        whisper_path = base / "checkpoints" / "whisper"
        if not whisper_path.exists():
            # Fall back to relative filename from docs/specs/engine-pins.json
            return Path("faster-whisper-small/model.bin")
        
        items = list(whisper_path.iterdir())
        if items:
            # Return first available model directory or file as relative path reference
            item = items[0]
            return (item.name if item.is_dir() else item.name) + ("/model.bin" if item.is_dir() else "")
    except Exception:
        pass
    return Path("faster-whisper-small/model.bin")


DEFAULT_SEPARATOR_MODEL = str(_resolve_pinned_separator())
DEFAULT_WHISPER_MODEL = str(_resolve_pinned_whisper())

SeparatorFn = Callable[[Path, Path, str], tuple[Path, Path]]
TranscriberFn = Callable[[Path, str], tuple[list[dict[str, Any]], list[dict[str, Any]]]]


def estimate_beat_grid(
    samples: np.ndarray,
    sr: int,
    *,
    min_bpm: float = 60.0,
    max_bpm: float = 180.0,
) -> dict[str, Any]:
    """Estimate tempo (BPM) and beat timestamps from onset-envelope autocorrelation."""
    mono = to_mono(samples)
    hop = max(1, int(0.01 * sr))  # 10 ms
    frame = hop * 2
    n_frames = max(0, (len(mono) - frame) // hop)
    if n_frames < 20:
        return {"bpm": None, "beat_period_s": None, "beats_s": []}

    env = np.empty(n_frames, dtype=np.float64)
    for i in range(n_frames):
        seg = mono[i * hop : i * hop + frame]
        env[i] = float(np.sqrt(np.mean(seg * seg)))
    onset = np.maximum(0.0, np.diff(env, prepend=env[0]))
    onset -= np.mean(onset)
    if float(np.std(onset)) < 1e-8:
        return {"bpm": None, "beat_period_s": None, "beats_s": []}

    fps = sr / hop
    min_lag = max(1, int(round(fps * 60.0 / max_bpm)))
    max_lag = min(len(onset) - 1, int(round(fps * 60.0 / min_bpm)))
    if max_lag <= min_lag:
        return {"bpm": None, "beat_period_s": None, "beats_s": []}

    ac = np.correlate(onset, onset, mode="full")[len(onset) - 1 :]
    best_lag = min_lag + int(np.argmax(ac[min_lag : max_lag + 1]))
    period_s = best_lag / fps
    bpm = 60.0 / period_s

    # Phase-align beat 0 to strongest onset in first period
    first_period_frames = max(1, min(len(onset), best_lag))
    phase_frame = int(np.argmax(onset[:first_period_frames]))
    t0 = phase_frame / fps
    dur_s = len(mono) / sr
    beats = []
    t = t0
    while t < dur_s:
        beats.append(round(t, 3))
        t += period_s

    return {
        "bpm": round(bpm, 2),
        "beat_period_s": round(period_s, 4),
        "beats_s": beats,
    }


def _nearest_beat(t: float, beats: list[float], max_snap_s: float = 0.5) -> float:
    if not beats:
        return t
    best = min(beats, key=lambda b: abs(b - t))
    return best if abs(best - t) <= max_snap_s else t


def detect_silent_gaps(
    samples: np.ndarray,
    sr: int,
    *,
    threshold_db: float = -45.0,
    min_gap_s: float = 1.5,
    beats: list[float] | None = None,
    target_gap_s: float = 1.0,
) -> list[dict[str, Any]]:
    """Return low-energy spans >= min_gap_s with optional beat-aligned cut suggestions."""
    mono = to_mono(samples)
    hop = max(1, int(0.05 * sr))
    n = len(mono) // hop
    if n == 0:
        return []
    dbs = np.empty(n, dtype=np.float64)
    for i in range(n):
        seg = mono[i * hop : (i + 1) * hop]
        rms = float(np.sqrt(np.mean(seg * seg) + 1e-12))
        dbs[i] = 20.0 * np.log10(rms)

    gaps: list[dict[str, Any]] = []
    in_gap = False
    gap_start = 0
    for i in range(n + 1):
        low = i < n and dbs[i] < threshold_db
        if low and not in_gap:
            in_gap = True
            gap_start = i
        elif not low and in_gap:
            start_s = gap_start * hop / sr
            end_s = i * hop / sr
            dur = end_s - start_s
            if dur >= min_gap_s:
                entry: dict[str, Any] = {
                    "start_s": round(start_s, 3),
                    "end_s": round(end_s, 3),
                    "duration_s": round(dur, 3),
                    "mean_db": round(float(np.mean(dbs[gap_start:i])), 2),
                }
                if dur > target_gap_s:
                    raw_cut_start = start_s + target_gap_s * 0.5
                    raw_cut_end = end_s - target_gap_s * 0.5
                    if beats:
                        cut_start = _nearest_beat(raw_cut_start, beats)
                        cut_end = _nearest_beat(raw_cut_end, beats)
                        if cut_end <= cut_start:
                            cut_start, cut_end = raw_cut_start, raw_cut_end
                    else:
                        cut_start, cut_end = raw_cut_start, raw_cut_end
                    entry["suggested_cut_start_s"] = round(cut_start, 3)
                    entry["suggested_cut_end_s"] = round(cut_end, 3)
                    entry["suggested_remove_s"] = round(max(0.0, cut_end - cut_start), 3)
                gaps.append(entry)
            in_gap = False
    return gaps


def _format_srt_ts(sec: float) -> str:
    ms = max(0, int(round(sec * 1000.0)))
    h, rem = divmod(ms, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, ms_part = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms_part:03d}"


def write_transcript_sidecars(
    words: list[dict[str, Any]],
    lines: list[dict[str, Any]],
    out_dir: str | Path,
) -> dict[str, str]:
    """Write lines.json, lines.srt, and lines.words.json with relative filenames."""
    od = Path(out_dir)
    od.mkdir(parents=True, exist_ok=True)

    # Synthesize line groupings from words if lines were not supplied
    if not lines and words:
        grouped: list[dict[str, Any]] = []
        cur: list[dict[str, Any]] = []
        for w in words:
            if cur and float(w["start"]) - float(cur[-1]["end"]) > 1.0:
                grouped.append(
                    {
                        "start": round(float(cur[0]["start"]), 3),
                        "end": round(float(cur[-1]["end"]), 3),
                        "text": " ".join(str(x["word"]).strip() for x in cur),
                    }
                )
                cur = []
            cur.append(w)
        if cur:
            grouped.append(
                {
                    "start": round(float(cur[0]["start"]), 3),
                    "end": round(float(cur[-1]["end"]), 3),
                    "text": " ".join(str(x["word"]).strip() for x in cur),
                }
            )
        lines = grouped

    (od / "lines.json").write_text(json.dumps(lines, indent=2) + "\n", encoding="utf-8")
    (od / "lines.words.json").write_text(
        json.dumps(words, indent=2) + "\n", encoding="utf-8"
    )

    srt_blocks: list[str] = []
    for idx, ln in enumerate(lines, start=1):
        srt_blocks.append(
            f"{idx}\n{_format_srt_ts(float(ln['start']))} --> "
            f"{_format_srt_ts(float(ln['end']))}\n{str(ln['text']).strip()}\n"
        )
    (od / "lines.srt").write_text("\n".join(srt_blocks), encoding="utf-8")

    return {
        "lines_json": "lines.json",
        "lines_srt": "lines.srt",
        "words_json": "lines.words.json",
    }


def separate_stems(
    audio_path: str | Path,
    out_dir: str | Path,
    *,
    model_name: str = DEFAULT_SEPARATOR_MODEL,
    separator_fn: SeparatorFn | None = None,
) -> dict[str, Any]:
    """Run non-Meta stem separation via audio-separator (BS-RoFormer/Mel-RoFormer/MDX).

    Enforces LIC-2 through check_model_policy: any Meta/Demucs/Google model ID
    raises ValueError immediately.
    """
    violation = check_model_policy(model_name)
    if violation:
        raise ValueError(f"Separator model refused by LIC-2 policy: {violation}")

    p = Path(audio_path)
    stems_dir = Path(out_dir) / "stems"
    stems_dir.mkdir(parents=True, exist_ok=True)
    voc_dst = stems_dir / "vocals.wav"
    back_dst = stems_dir / "backing.wav"

    if separator_fn is not None:
        v_path, b_path = separator_fn(p, stems_dir, model_name)
        if Path(v_path).resolve() != voc_dst.resolve():
            shutil.copy2(v_path, voc_dst)
        if Path(b_path).resolve() != back_dst.resolve():
            shutil.copy2(b_path, back_dst)
        return {
            "status": "cached",
            "model": model_name,
            "vocals": "stems/vocals.wav",
            "backing": "stems/backing.wav",
        }

    if importlib.util.find_spec("audio_separator") is None:
        return {
            "status": "unavailable",
            "reason": "audio-separator not installed (install optional extra: pip install melos[separator])",
            "model": model_name,
            "vocals": None,
            "backing": None,
        }

    from audio_separator.separator import Separator  # type: ignore[import-not-found]

    sep = Separator(output_dir=str(stems_dir), output_format="WAV")
    sep.load_model(model_filename=model_name)
    outputs = [Path(stems_dir / o) if not Path(o).is_absolute() else Path(o) for o in sep.separate(str(p))]

    voc_found: Path | None = None
    back_found: Path | None = None
    for out_p in outputs:
        lower = out_p.name.lower()
        if "vocal" in lower and voc_found is None:
            voc_found = out_p
        elif ("instrumental" in lower or "no_vocal" in lower or "backing" in lower) and back_found is None:
            back_found = out_p

    if voc_found is None or back_found is None:
        return {
            "status": "error",
            "reason": "audio-separator did not emit both vocal and instrumental stems",
            "model": model_name,
            "vocals": None,
            "backing": None,
        }

    if voc_found.resolve() != voc_dst.resolve():
        shutil.move(str(voc_found), str(voc_dst))
    if back_found.resolve() != back_dst.resolve():
        shutil.move(str(back_found), str(back_dst))

    return {
        "status": "cached",
        "model": model_name,
        "vocals": "stems/vocals.wav",
        "backing": "stems/backing.wav",
    }


def transcribe_words(
    audio_path: str | Path,
    out_dir: str | Path,
    *,
    model_name: str = DEFAULT_WHISPER_MODEL,
    transcriber_fn: TranscriberFn | None = None,
) -> dict[str, Any]:
    """Run local faster-whisper word & line transcription and write sidecars."""
    violation = check_model_policy(model_name)
    if violation:
        raise ValueError(f"Transcription model refused by LIC-2 policy: {violation}")

    p = Path(audio_path)
    od = Path(out_dir)
    od.mkdir(parents=True, exist_ok=True)

    if transcriber_fn is not None:
        words, lines = transcriber_fn(p, model_name)
        files = write_transcript_sidecars(words, lines, od)
        return {
            "status": "cached",
            "model": model_name,
            "words": words,
            "lines": lines,
            **files,
        }

    if importlib.util.find_spec("faster_whisper") is None:
        return {
            "status": "unavailable",
            "reason": "faster-whisper not installed (install optional extra: pip install melos[whisper])",
            "model": model_name,
            "words": [],
            "lines": [],
            "lines_json": None,
            "lines_srt": None,
            "words_json": None,
        }

    from faster_whisper import WhisperModel  # type: ignore[import-not-found]

    offline = os.environ.get("HF_HUB_OFFLINE", "") == "1"
    model = WhisperModel(model_name, device="auto", local_files_only=offline)
    segments, _ = model.transcribe(str(p), word_timestamps=True)
    words: list[dict[str, Any]] = []
    lines: list[dict[str, Any]] = []
    for seg in segments:
        lines.append(
            {
                "start": round(float(seg.start), 3),
                "end": round(float(seg.end), 3),
                "text": str(seg.text).strip(),
            }
        )
        for w in seg.words or []:
            words.append(
                {
                    "word": str(w.word).strip(),
                    "start": round(float(w.start), 3),
                    "end": round(float(w.end), 3),
                }
            )
    files = write_transcript_sidecars(words, lines, od)
    return {
        "status": "cached",
        "model": model_name,
        "words": words,
        "lines": lines,
        **files,
    }


def load_cached_analysis(
    analysis_path: str | Path,
    expected_audio: str | Path | None = None,
) -> dict[str, Any]:
    """Load analysis.json and resolve relative cached stems/words in memory."""
    ap = Path(analysis_path)
    base = ap.parent
    data: dict[str, Any] = json.loads(ap.read_text(encoding="utf-8"))

    sha_match: bool | None = None
    if expected_audio is not None and Path(expected_audio).is_file():
        sha_match = data.get("audio_sha256") == sha256_file(expected_audio)

    stems = data.get("stems") or {}
    voc_rel = stems.get("vocals")
    back_rel = stems.get("backing")
    voc_path = (base / voc_rel) if voc_rel and (base / voc_rel).is_file() else None
    back_path = (base / back_rel) if back_rel and (base / back_rel).is_file() else None

    words = list(data.get("words") or [])
    if not words:
        tr = data.get("transcript") or {}
        wj = tr.get("words_json")
        if wj and (base / wj).is_file():
            words = json.loads((base / wj).read_text(encoding="utf-8"))

    return {
        "data": data,
        "sha256_match": sha_match,
        "vocal_stem_path": voc_path,
        "backing_stem_path": back_path,
        "words": words,
    }


def analyze_track(
    audio_path: str | Path,
    *,
    out_dir: str | Path | None = None,
    vocal_stem: str | Path | None = None,
    backing_stem: str | Path | None = None,
    words: list[dict[str, Any]] | None = None,
    section_len_s: float = 15.0,
    separate: bool = False,
    transcribe: bool = False,
    force: bool = False,
    separator_model: str = DEFAULT_SEPARATOR_MODEL,
    whisper_model: str = DEFAULT_WHISPER_MODEL,
    separator_fn: SeparatorFn | None = None,
    transcriber_fn: TranscriberFn | None = None,
) -> dict[str, Any]:
    """Compute and optionally cache analysis.json for a north star or track."""
    # Enforce LIC-2 eagerly even if cache hits or separation is skipped
    for label, mid in (("separator", separator_model), ("whisper", whisper_model)):
        pol = check_model_policy(mid)
        if pol:
            raise ValueError(f"{label} model refused by LIC-2 policy: {pol}")

    p = Path(audio_path)
    audio_sha = sha256_file(p)

    # Check SHA-256 cache hit before doing any heavy DSP/ML work
    if out_dir is not None and not force:
        od = Path(out_dir)
        cached_path = od / "analysis.json"
        if cached_path.is_file():
            cached = json.loads(cached_path.read_text(encoding="utf-8"))
            if cached.get("audio_sha256") == audio_sha:
                stems_ok = (not separate) or (
                    (cached.get("stems") or {}).get("status") == "cached"
                    and (od / cached["stems"]["vocals"]).is_file()
                    and (od / cached["stems"]["backing"]).is_file()
                )
                trans_ok = (not transcribe) or (
                    (cached.get("transcript") or {}).get("status") == "cached"
                    and (od / cached["transcript"]["words_json"]).is_file()
                )
                if stems_ok and trans_ok:
                    cached["cache_hit"] = True
                    return cached

    mix, sr = read_wav(p)
    channels = mix.shape[1] if mix.ndim == 2 else 1
    duration_s = round(len(mix) / sr, 3)

    stems_info: dict[str, Any] = {
        "status": "not_requested",
        "model": separator_model,
        "vocals": None,
        "backing": None,
    }
    resolved_voc: Path | None = Path(vocal_stem) if vocal_stem is not None else None
    resolved_back: Path | None = Path(backing_stem) if backing_stem is not None else None

    if resolved_voc is not None or resolved_back is not None:
        stems_info["status"] = "provided"
        if out_dir is not None:
            stems_dir = Path(out_dir) / "stems"
            stems_dir.mkdir(parents=True, exist_ok=True)
            if resolved_voc is not None:
                v_dst = stems_dir / "vocals.wav"
                if resolved_voc.resolve() != v_dst.resolve():
                    shutil.copy2(resolved_voc, v_dst)
                stems_info["vocals"] = "stems/vocals.wav"
            if resolved_back is not None:
                b_dst = stems_dir / "backing.wav"
                if resolved_back.resolve() != b_dst.resolve():
                    shutil.copy2(resolved_back, b_dst)
                stems_info["backing"] = "stems/backing.wav"
    elif separate and out_dir is not None:
        stems_info = separate_stems(
            p, out_dir, model_name=separator_model, separator_fn=separator_fn
        )
        if stems_info.get("vocals"):
            resolved_voc = Path(out_dir) / stems_info["vocals"]
        if stems_info.get("backing"):
            resolved_back = Path(out_dir) / stems_info["backing"]

    transcript_info: dict[str, Any] = {
        "status": "not_requested",
        "model": whisper_model,
        "lines_json": None,
        "lines_srt": None,
        "words_json": None,
    }
    resolved_words: list[dict[str, Any]] = list(words or [])
    if resolved_words and out_dir is not None:
        files = write_transcript_sidecars(resolved_words, [], out_dir)
        transcript_info = {"status": "provided", "model": whisper_model, **files}
    elif transcribe and out_dir is not None:
        trans_src = resolved_voc if resolved_voc is not None else p
        t_res = transcribe_words(
            trans_src, out_dir, model_name=whisper_model, transcriber_fn=transcriber_fn
        )
        resolved_words = list(t_res.get("words") or [])
        transcript_info = {
            "status": t_res["status"],
            "model": whisper_model,
            "lines_json": t_res.get("lines_json"),
            "lines_srt": t_res.get("lines_srt"),
            "words_json": t_res.get("words_json"),
        }
        if t_res.get("reason"):
            transcript_info["reason"] = t_res["reason"]

    beat_grid = estimate_beat_grid(mix, sr)
    silent_gaps = detect_silent_gaps(mix, sr, beats=beat_grid.get("beats_s"))
    loudness = measure_lufs(p)

    voc_samples = read_wav(resolved_voc)[0] if resolved_voc is not None else mix
    back_samples = read_wav(resolved_back)[0] if resolved_back is not None else mix

    reg = check_register(voc_samples, sr)
    grit = check_backing_grit(back_samples, sr)
    windows = analyze_vocal_windows(voc_samples, sr)

    # Per-section summaries (F0, F1/F2/F3 formants, high-note share, grit, RMS)
    sections: list[dict[str, Any]] = []
    mono_back = to_mono(back_samples)
    mono_mix = to_mono(mix)
    t = 0.0
    sec_idx = 0
    while t < duration_s:
        sec_end = min(duration_s, t + section_len_s)
        sec_wins = [w for w in windows if t <= w["start_s"] < sec_end]
        f0s = [w["f0_median_hz"] for w in sec_wins if w.get("f0_median_hz") is not None]
        f1s = [w["f1_hz"] for w in sec_wins if w.get("f1_hz") is not None]
        f2s = [w["f2_hz"] for w in sec_wins if w.get("f2_hz") is not None]
        f3s = [w["f3_hz"] for w in sec_wins if w.get("f3_hz") is not None]
        cens = [w["centroid_hz"] for w in sec_wins if w.get("centroid_hz") is not None]

        i0 = int(t * sr)
        i1 = min(len(mono_mix), int(sec_end * sr))
        sec_rms_db: float | None = None
        if i1 > i0:
            rms = float(np.sqrt(np.mean(mono_mix[i0:i1] ** 2) + 1e-12))
            sec_rms_db = round(20.0 * float(np.log10(rms)), 2)

        sec_grit = (
            check_backing_grit(mono_back[i0:min(len(mono_back), i1)], sr)
            if i1 - i0 >= 512
            else {"grit_2k_6k_share": None}
        )
        high_share = (
            round(float(np.mean([1.0 if f >= 330.0 else 0.0 for f in f0s])), 4)
            if f0s
            else 0.0
        )

        sections.append(
            {
                "id": f"sec-{sec_idx:02d}",
                "start_s": round(t, 2),
                "end_s": round(sec_end, 2),
                "f0_median_hz": round(float(np.median(f0s)), 1) if f0s else None,
                "f1_median_hz": round(float(np.median(f1s)), 1) if f1s else None,
                "f2_median_hz": round(float(np.median(f2s)), 1) if f2s else None,
                "f3_median_hz": round(float(np.median(f3s)), 1) if f3s else None,
                "centroid_hz": round(float(np.median(cens)), 1) if cens else None,
                "high_note_share": high_share,
                "grit_2k_6k_share": sec_grit.get("grit_2k_6k_share"),
                "rms_db": sec_rms_db,
                "whispered_windows": sum(1 for w in sec_wins if w.get("is_whispered")),
            }
        )
        t = sec_end
        sec_idx += 1

    analysis: dict[str, Any] = {
        "schema": ANALYSIS_SCHEMA,
        "audio_file": p.name,
        "audio_sha256": audio_sha,
        "duration_s": duration_s,
        "sample_rate": sr,
        "channels": channels,
        "beat_grid": beat_grid,
        "silent_gaps": silent_gaps,
        "stems": stems_info,
        "transcript": transcript_info,
        "baselines": {
            "median_f0_hz": reg.get("median_f0_hz"),
            "high_note_share": reg.get("high_note_share"),
            "grit_2k_6k_share": grit.get("grit_2k_6k_share"),
            "backing_flatness": grit.get("flatness"),
            "integrated_lufs": loudness.get("integrated_lufs"),
            "true_peak_dbtp": loudness.get("true_peak_dbtp"),
        },
        "sections": sections,
        "words": resolved_words,
        "cache_hit": False,
    }

    if out_dir is not None:
        od = Path(out_dir)
        od.mkdir(parents=True, exist_ok=True)
        out_path = od / "analysis.json"
        # Persist without ephemeral cache_hit flag
        to_write = {k: v for k, v in analysis.items() if k != "cache_hit"}
        out_path.write_text(json.dumps(to_write, indent=2) + "\n", encoding="utf-8")
        analysis["analysis_path"] = out_path.name

    return analysis
