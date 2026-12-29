"""Closed-loop QA-and-retry engine: render, QA, reject, remediate, retry.

Exposed as `melos produce` (alias `melos qa-loop`) and as
`melos.orchestrator.run_qa_loop`.

One deterministic verb for small local models:

1. Unload Ollama models (keep_alive: 0) before heavy render / separation.
2. Render a candidate with a deterministic seed for this attempt.
3. Run full Tier 1 QA (naturalness, piercing register, lyrics, anchors,
   voice profile, trailing silence, clipping / seams) plus optional Tier 2 critic.
4. Record every attempt in the sidecar manifest.json `attempts` list.
5. PASS -> master, strip tags, export release, return success.
6. FAIL with attempts left -> apply the deterministic remediation for the
   highest-priority failure code and loop.
7. All attempts fail -> do not export a release (unless allow_best_effort),
   return a prescriptive report and a non-zero exit.
"""

from __future__ import annotations

import copy
import json
import re
import shutil
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np

from melos.analyze import separate_stems, transcribe_words
from melos.audio_io import export_clean_audio, read_wav, to_mono, write_wav
from melos.critic import run_audio_critic
from melos.engine import EngineBackend
from melos.mock_engine import MockToneBackend, make_mock_analyzer, mock_engine_enabled
from melos.provenance import atomic_write_json, build_manifest, write_manifest
from melos.qa import check_lyrics_alignment, estimate_f0_autocorr, evaluate_audio
from melos.qa_detail import findings_from_report
from melos.runner import run_job
from melos.schema import check_positive_caption, validate_job
from melos.ui_state import current_writer, emit_item, emit_targets
from melos.vram import vram_handoff

LOOP_SCHEMA = "melos-qa-loop/1"

# Failure codes
PIERCING_HIGH_OCTAVE = "PIERCING_HIGH_OCTAVE"
LYRIC_RECALL_LOW = "LYRIC_RECALL_LOW"
MISSING_REQUIRED_ANCHOR = "MISSING_REQUIRED_ANCHOR"
LYRIC_QA_UNAVAILABLE = "LYRIC_QA_UNAVAILABLE"
BRIDGE_GENDER_MISMATCH = "BRIDGE_GENDER_MISMATCH"
TRAILING_SILENCE_LONG = "TRAILING_SILENCE_LONG"
CLIPPING_OR_SEAM = "CLIPPING_OR_SEAM"
VOCAL_FORMANT_MISMATCH = "VOCAL_FORMANT_MISMATCH"
VOCAL_TOO_CONTINUOUS = "VOCAL_TOO_CONTINUOUS"
PHRASE_TOO_LONG = "PHRASE_TOO_LONG"
MELODY_TOO_BOUNCY = "MELODY_TOO_BOUNCY"
BACKING_NOT_PERCUSSIVE = "BACKING_NOT_PERCUSSIVE"
RENDER_FAILED = "RENDER_FAILED"
QA_GATE_FAILED = "QA_GATE_FAILED"

FAILURE_PRIORITY = [
    VOCAL_FORMANT_MISMATCH,
    PIERCING_HIGH_OCTAVE,
    MISSING_REQUIRED_ANCHOR,
    LYRIC_RECALL_LOW,
    LYRIC_QA_UNAVAILABLE,
    BRIDGE_GENDER_MISMATCH,
    VOCAL_TOO_CONTINUOUS,
    PHRASE_TOO_LONG,
    MELODY_TOO_BOUNCY,
    BACKING_NOT_PERCUSSIVE,
    CLIPPING_OR_SEAM,
    TRAILING_SILENCE_LONG,
    RENDER_FAILED,
    QA_GATE_FAILED,
]

# Remediation actions
REROLL_SEED = "reroll_seed"
STRENGTHEN_LOW_REGISTER_CAPTION = "strengthen_low_register_caption"
RAISE_VOCAL_PROMINENCE = "raise_vocal_prominence"
SWAP_REFERENCE_ANCHOR = "swap_reference_anchor"
TRIM_SILENCE = "trim_silence"
FORBID_LARGE_DSP_PITCH_SHIFT = "forbid_large_dsp_pitch_shift"
REMASTER_LINEAR = "remaster_linear"
SHORTEN_LYRIC_LINES = "shorten_lyric_lines_and_add_rests"
FLATTEN_DELIVERY_CAPTION = "flatten_delivery_caption"
PUNCH_BACKING_CAPTION = "punch_backing_caption"

LOW_REGISTER_PHRASE = "low grounded chest-voice register, warm low alto delivery"
PROMINENCE_PHRASE = "upfront prominent lead vocal, crisp clear diction, every lyric line sung in order"
NATURAL_TIMBRE_PHRASE = "natural unprocessed human vocal timbre, consistent vocal tract resonance"
CLIPPED_PHRASE_PHRASE = "short clipped vocal phrases, clear rests between lines, sparse vocal phrasing"
FLAT_DELIVERY_PHRASE = "flat deadpan chant-like delivery on a steady pitch, dry close-mic vocal"
PUNCH_BACKING_PHRASE = "dry staccato mechanical drums, tight punchy bass, short distorted guitar stabs"

DEFAULT_MAX_ATTEMPTS = 3
DEFAULT_MAX_ABOVE_380 = 0.10
DEFAULT_MIN_LYRIC_RECALL = 0.70
DEFAULT_MAX_TRAILING_SILENCE_S = 3.0

Analyzer = Callable[[Path, Path], dict[str, Any]]


def _append_phrase(caption: str, phrase: str) -> str:
    if phrase.lower() in caption.lower():
        return caption
    base = caption.rstrip().rstrip(",")
    candidate = f"{base}, {phrase}"
    if check_positive_caption(candidate):
        return caption
    return candidate


def measure_register(vocal: np.ndarray, sr: int, high_hz: float = 380.0) -> dict[str, Any]:
    mono = to_mono(vocal)
    frame_n = max(int(0.04 * sr), 256)
    hop_n = max(int(0.02 * sr), 128)
    f0s: list[float] = []
    for pos in range(0, max(1, len(mono) - frame_n + 1), hop_n):
        f0, _ = estimate_f0_autocorr(mono[pos : pos + frame_n], sr)
        if f0 is not None:
            f0s.append(f0)
    if not f0s:
        return {"median_f0_hz": None, "above_share": 0.0, "voiced_frames": 0}
    arr = np.asarray(f0s)
    return {
        "median_f0_hz": round(float(np.median(arr)), 1),
        "above_share": round(float(np.mean(arr > high_hz)), 4),
        "voiced_frames": int(len(arr)),
    }


def measure_trailing_silence(mix: np.ndarray, sr: int, rel_db: float = 40.0) -> float:
    mono = to_mono(mix).astype(np.float64)
    if len(mono) == 0:
        return 0.0
    win = max(1, int(0.05 * sr))
    n = len(mono) // win
    if n == 0:
        return 0.0
    frames = mono[: n * win].reshape(n, win)
    rms = np.sqrt(np.mean(frames**2, axis=1) + 1e-18)
    db = 20.0 * np.log10(rms + 1e-12)
    thresh = max(float(np.max(db)) - rel_db, -60.0)
    active = np.nonzero(db > thresh)[0]
    if len(active) == 0:
        return round(len(mono) / sr, 3)
    tail_frames = n - 1 - int(active[-1])
    return round(tail_frames * win / sr, 3)


def trim_trailing_silence(samples: np.ndarray, sr: int, keep_s: float = 0.5, rel_db: float = 40.0) -> np.ndarray:
    mono = to_mono(samples).astype(np.float64)
    win = max(1, int(0.05 * sr))
    n = len(mono) // win
    if n == 0:
        return samples
    frames = mono[: n * win].reshape(n, win)
    db = 20.0 * np.log10(np.sqrt(np.mean(frames**2, axis=1) + 1e-18) + 1e-12)
    thresh = max(float(np.max(db)) - rel_db, -60.0)
    active = np.nonzero(db > thresh)[0]
    if len(active) == 0:
        return samples
    end = min(len(samples), (int(active[-1]) + 1) * win + int(keep_s * sr))
    out = samples[:end].copy()
    fade = min(int(0.05 * sr), len(out))
    if fade > 1:
        ramp = np.linspace(1.0, 0.0, fade, dtype=np.float32)
        if out.ndim == 2:
            ramp = ramp[:, None]
        out[-fade:] = out[-fade:] * ramp
    return out


def detect_clipping_or_seam(mix: np.ndarray, sr: int) -> dict[str, Any]:
    mono = to_mono(mix).astype(np.float64)
    if len(mono) < 4:
        return {"clipped": False, "seam": False, "clipped_share": 0.0, "max_jump_ratio": 0.0}
    clipped_share = float(np.mean(np.abs(mono) >= 0.999))
    diff = np.abs(np.diff(mono))
    med = float(np.median(diff)) + 1e-9
    # A splice seam is a single-sample jump far above typical sample-to-sample change
    # and large in absolute terms.
    big = (diff > 60.0 * med) & (diff > 0.5)
    return {
        "clipped": clipped_share > 0.0005,
        "seam": bool(np.any(big)),
        "clipped_share": round(clipped_share, 6),
        "max_jump_ratio": round(float(np.max(diff)) / med, 2),
        "seam_count": int(np.sum(big)),
    }


def _default_analyzer(audio: Path, work: Path, separate: bool, transcribe: bool) -> dict[str, Any]:
    out: dict[str, Any] = {"vocal_stem": None, "backing_stem": None, "words": None, "notes": []}
    if separate:
        with vram_handoff(enabled=True):
            sep = separate_stems(audio, work)
        if sep.get("status") == "cached" and sep.get("vocals"):
            out["vocal_stem"] = work / str(sep["vocals"])
            backing = sep.get("no_vocals") or sep.get("backing") or sep.get("instrumental")
            if backing and (work / str(backing)).is_file():
                out["backing_stem"] = work / str(backing)
        else:
            out["notes"].append(f"stem separation {sep.get('status')}: vocal gates run on the mix")
    if transcribe:
        with vram_handoff(enabled=True):
            tr = transcribe_words(out["vocal_stem"] or audio, work)
        if tr.get("status") == "cached":
            out["words"] = tr.get("words") or []
        else:
            out["notes"].append(f"transcription {tr.get('status')}")
    return out


def _job_lyrics(job: dict[str, Any]) -> str:
    return "\n".join(str(p.get("lyrics", "")) for p in job.get("parts", []) if p.get("lyrics"))


def evaluate_candidate(
    master_wav: Path,
    job: dict[str, Any],
    *,
    work_dir: Path,
    must_contain: list[str],
    max_above_380: float,
    min_lyric_recall: float,
    require_natural_vocals: bool,
    max_trailing_silence_s: float,
    analyzer: Analyzer | None,
    separate: bool,
    critic: bool,
) -> dict[str, Any]:
    qa_cfg = dict(job.get("qa") or {})
    qa_cfg["require_natural_vocals"] = require_natural_vocals
    lyrics = _job_lyrics(job)
    instrumental = str(qa_cfg.get("vocal_profile", "any")) == "instrumental"

    if analyzer is not None:
        analysis = analyzer(master_wav, work_dir)
    else:
        analysis = _default_analyzer(
            master_wav, work_dir, separate=separate and not instrumental, transcribe=bool(lyrics) and not instrumental
        )
    vocal_stem = analysis.get("vocal_stem")
    backing_stem = analysis.get("backing_stem")
    words = analysis.get("words")
    backing_ok = backing_stem is not None and Path(backing_stem).is_file()

    tier1 = evaluate_audio(
        master_wav,
        vocal_stem=vocal_stem,
        backing_stem=backing_stem if backing_ok else None,
        vocal_profile=str(qa_cfg.get("vocal_profile", "any")),
        target_lufs=float(job.get("target_lufs", -16.0)),
        qa_config=qa_cfg,
    )

    mix, sr = read_wav(master_wav)
    if vocal_stem is not None and Path(vocal_stem).is_file():
        vocal, vsr = read_wav(vocal_stem)
    else:
        vocal, vsr = mix, sr

    codes: list[str] = []
    checks: dict[str, Any] = {}

    nat = tier1["gates"].get("vocal_naturalness", {})
    if require_natural_vocals and nat.get("status") == "fail":
        codes.append(VOCAL_FORMANT_MISMATCH)
    checks["vocal_naturalness"] = {
        "status": nat.get("status"),
        "mismatch_share": nat.get("mismatch_share"),
        "flagged_windows": nat.get("flagged_windows"),
        "max_mismatch_share": nat.get("max_mismatch_share"),
    }

    if not instrumental:
        reg = measure_register(vocal, vsr, 380.0)
        reg_fail = reg["voiced_frames"] > 0 and reg["above_share"] > max_above_380
        reg["status"] = "fail" if reg_fail else "pass"
        reg["max_above_380"] = max_above_380
        checks["piercing_register"] = reg
        if reg_fail:
            codes.append(PIERCING_HIGH_OCTAVE)

    lyric_required = bool(lyrics) and not instrumental
    if lyric_required or must_contain:
        if words is None:
            checks["lyrics"] = {"status": "unavailable"}
            codes.append(LYRIC_QA_UNAVAILABLE)
        else:
            lyr = check_lyrics_alignment(
                words,
                lyrics or " ".join(must_contain),
                target_words=must_contain or None,
                min_coverage=min_lyric_recall,
            )
            checks["lyrics"] = lyr
            if lyr.get("missing_target_words"):
                codes.append(MISSING_REQUIRED_ANCHOR)
            if float(lyr.get("coverage", 0.0)) < min_lyric_recall:
                codes.append(LYRIC_RECALL_LOW)

    vp = tier1["gates"].get("voice_profile", {})
    if vp.get("status") == "fail":
        codes.append(BRIDGE_GENDER_MISMATCH)
    checks["voice_profile"] = {"status": vp.get("status"), "detail": vp.get("detail")}

    tail = measure_trailing_silence(mix, sr)
    tail_fail = tail > max_trailing_silence_s
    checks["trailing_silence"] = {
        "status": "fail" if tail_fail else "pass",
        "trailing_silence_s": tail,
        "max_trailing_silence_s": max_trailing_silence_s,
    }
    if tail_fail:
        codes.append(TRAILING_SILENCE_LONG)

    cs = detect_clipping_or_seam(mix, sr)
    loud = tier1["gates"].get("loudness", {})
    tp_fail = float(loud.get("true_peak_dbtp", -99.0)) > float(loud.get("max_true_peak_dbtp", -1.0))
    cs_fail = bool(cs["clipped"] or cs["seam"] or tp_fail)
    cs["status"] = "fail" if cs_fail else "pass"
    cs["true_peak_dbtp"] = loud.get("true_peak_dbtp")
    checks["clipping_or_seam"] = cs
    checks["loudness"] = {
        "status": loud.get("status"),
        "integrated_lufs": loud.get("integrated_lufs"),
        "target_lufs": loud.get("target_lufs"),
        "tolerance_lufs": loud.get("tolerance_lufs"),
        "true_peak_dbtp": loud.get("true_peak_dbtp"),
        "max_true_peak_dbtp": loud.get("max_true_peak_dbtp"),
        "detail": loud.get("detail"),
    }
    if cs_fail:
        codes.append(CLIPPING_OR_SEAM)

    phr = tier1["gates"].get("phrasing_punch")
    if phr is not None:
        checks["phrasing_punch"] = {
            k: phr.get(k)
            for k in (
                "status",
                "failure_codes",
                "voiced_duty",
                "median_phrase_s",
                "median_within_phrase_semitones",
                "backing_percussive_ratio",
                "backing_source",
                "limits",
            )
        }
        if phr.get("status") == "fail":
            codes.extend(phr.get("failure_codes", []))

    # Other Tier 1 failures (north star, grit, edit integrity, loudness level)
    other = [
        g
        for g in tier1.get("failed_gates", [])
        if g not in {"vocal_naturalness", "voice_profile", "loudness", "phrasing_punch"}
    ]
    if "loudness" in tier1.get("failed_gates", []) and not tp_fail:
        other.append("loudness")
    if other:
        codes.append(QA_GATE_FAILED)
    checks["other_failed_gates"] = other

    ordered = [c for c in FAILURE_PRIORITY if c in codes]
    result: dict[str, Any] = {
        "status": "pass" if not ordered else "fail",
        "failure_codes": ordered,
        "checks": checks,
        "tier1": tier1,
        "analysis_notes": analysis.get("notes", []),
        "vocal_stem_used": vocal_stem is not None,
    }
    result["qa_findings"] = findings_from_report(result)
    if critic:
        try:
            result["critic"] = run_audio_critic(tier1, candidate_path=str(master_wav))
        except Exception as exc:  # critic advises only
            result["critic"] = {"status": "unavailable", "detail": str(exc)}
    return result


def score_candidate(ev: dict[str, Any]) -> float:
    """Higher is better. Passing candidates always outrank failing ones."""
    codes = ev.get("failure_codes", [])
    lyr = ev.get("checks", {}).get("lyrics", {})
    recall = float(lyr.get("coverage", 0.0) or 0.0) if isinstance(lyr, dict) else 0.0
    return round((100.0 if not codes else 0.0) + recall * 10.0 - 5.0 * len(codes), 4)


def remediation_for(code: str, state: dict[str, Any]) -> list[str]:
    if code == VOCAL_FORMANT_MISMATCH:
        return [FORBID_LARGE_DSP_PITCH_SHIFT, "rerender_native", REROLL_SEED]
    if code == PIERCING_HIGH_OCTAVE:
        acts = [STRENGTHEN_LOW_REGISTER_CAPTION]
        if state.get("low_register_reference"):
            acts.append(SWAP_REFERENCE_ANCHOR)
        return acts + [FORBID_LARGE_DSP_PITCH_SHIFT, REROLL_SEED]
    if code in {MISSING_REQUIRED_ANCHOR, LYRIC_RECALL_LOW}:
        return [RAISE_VOCAL_PROMINENCE, REROLL_SEED]
    if code == LYRIC_QA_UNAVAILABLE:
        return ["install_faster_whisper_or_pass_transcript"]
    if code == BRIDGE_GENDER_MISMATCH:
        acts = [SWAP_REFERENCE_ANCHOR] if state.get("low_register_reference") else []
        return acts + [REROLL_SEED]
    if code == TRAILING_SILENCE_LONG:
        return [TRIM_SILENCE]
    if code == CLIPPING_OR_SEAM:
        return [REMASTER_LINEAR, REROLL_SEED]
    if code in {VOCAL_TOO_CONTINUOUS, PHRASE_TOO_LONG}:
        return [SHORTEN_LYRIC_LINES, REROLL_SEED]
    if code == MELODY_TOO_BOUNCY:
        return [FLATTEN_DELIVERY_CAPTION, REROLL_SEED]
    if code == BACKING_NOT_PERCUSSIVE:
        return [PUNCH_BACKING_CAPTION, REROLL_SEED]
    return [REROLL_SEED]


HINTS = {
    VOCAL_FORMANT_MISMATCH: "Formant-mismatch ('elf') vocal. Do not DSP pitch-shift; re-render natively with a low-register reference anchor.",
    PIERCING_HIGH_OCTAVE: "Too much vocal pitch above 380 Hz. Add a low-register phrase to the caption and anchor with a low-register reference slice, then use the next seed.",
    MISSING_REQUIRED_ANCHOR: "A required lyric word was not heard. Make the lead vocal upfront with crisp diction and sing lines in order, then use the next seed.",
    LYRIC_RECALL_LOW: "Lyric recall is below the minimum. Raise vocal prominence and diction, then use the next seed.",
    LYRIC_QA_UNAVAILABLE: "Lyrics could not be verified because no transcript is available. Install faster-whisper (pip install 'melos[whisper]') and rerun.",
    BRIDGE_GENDER_MISMATCH: "Voice profile does not match qa.vocal_profile. Anchor with a reference slice of the intended voice and use the next seed.",
    TRAILING_SILENCE_LONG: "Trailing silence is too long. Run melos tighten-gap or let the loop trim it.",
    CLIPPING_OR_SEAM: "Clipping or a splice seam was detected. Re-master linearly or re-splice the vocal stem with melos fix-word.",
    RENDER_FAILED: "The render failed. Check melos doctor --json.",
    QA_GATE_FAILED: "Another Tier 1 gate failed. Read tier1.hints for the exact gate.",
    VOCAL_TOO_CONTINUOUS: (
        "The vocal sings almost continuously. Shorten lyric lines to 4-7 words, add instrumental "
        "rests between lines, and tighten the caption toward clipped phrases with space between lines."
    ),
    PHRASE_TOO_LONG: (
        "Vocal phrases run too long. Split long lines into short 4-7 word bursts separated by rests, "
        "and ask for short clipped phrasing in the caption."
    ),
    MELODY_TOO_BOUNCY: (
        "Pitch moves too much inside phrases (sing-song melody). Tighten the caption toward flat "
        "deadpan chant-like delivery on a steady pitch, and keep lines short."
    ),
    BACKING_NOT_PERCUSSIVE: (
        "The backing lacks percussive punch. Tighten the caption toward dry staccato mechanical "
        "drums, tight punchy bass, and short distorted guitar stabs."
    ),
}


def _seed_for(job: dict[str, Any], attempt: int) -> int:
    seeds = [int(s) for s in job.get("seeds") or [0]]
    idx = attempt - 1
    if idx < len(seeds):
        return seeds[idx]
    return seeds[-1] + (idx - len(seeds) + 1)


ATTEMPT_DIR_RE = re.compile(r"^attempt_(\d+)$")
HISTORY_TAKE_RE = re.compile(r"^take_(\d+)$")
ARCHIVE_NAMES = (
    "manifest.json",
    "qa_loop_report.json",
    "release.mp3",
    "release.wav",
    "best_effort.mp3",
    "best_effort.wav",
)


def _progress(message: str) -> None:
    if current_writer() is None:
        return
    print(message, file=sys.stderr, flush=True)


def previous_output_exists(out_dir: str | Path) -> bool:
    od = Path(out_dir)
    if (od / "manifest.json").is_file() or (od / "qa_loop_report.json").is_file():
        return True
    if not od.is_dir():
        return False
    return any(ATTEMPT_DIR_RE.match(child.name) and child.is_dir() for child in od.iterdir())


def _next_history_dir(out_dir: Path) -> Path:
    history = out_dir / "history"
    highest = 0
    if history.is_dir():
        for child in history.iterdir():
            match = HISTORY_TAKE_RE.match(child.name)
            if match and child.is_dir():
                highest = max(highest, int(match.group(1)))
    return history / f"take_{highest + 1:02d}"


def archive_previous_take(out_dir: str | Path) -> Path | None:
    od = Path(out_dir)
    if not previous_output_exists(od):
        return None
    dest = _next_history_dir(od)
    dest.mkdir(parents=True, exist_ok=True)
    for name in ARCHIVE_NAMES:
        src = od / name
        if src.exists():
            shutil.move(str(src), str(dest / name))
    if od.is_dir():
        for child in list(od.iterdir()):
            if child.is_dir() and ATTEMPT_DIR_RE.match(child.name):
                shutil.move(str(child), str(dest / child.name))
    return dest


def _collect_seeds(job: dict[str, Any], out_dir: Path) -> list[int]:
    seeds = [int(s) for s in job.get("seeds") or [] if isinstance(s, int) and not isinstance(s, bool)]
    manifests = [out_dir / "manifest.json"]
    history = out_dir / "history"
    if history.is_dir():
        manifests.extend(sorted(history.glob("take_*/manifest.json")))
    for path in manifests:
        if not path.is_file():
            continue
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(doc, dict):
            continue
        for seed in doc.get("seeds") or []:
            if isinstance(seed, int) and not isinstance(seed, bool):
                seeds.append(seed)
        for attempt in doc.get("attempts") or []:
            if isinstance(attempt, dict) and isinstance(attempt.get("seed"), int):
                seeds.append(int(attempt["seed"]))
    return seeds


def _passing_reuse_report(manifest: dict[str, Any]) -> dict[str, Any] | None:
    qa = manifest.get("qa") if isinstance(manifest.get("qa"), dict) else {}
    loop = manifest.get("qa_loop") if isinstance(manifest.get("qa_loop"), dict) else {}
    shipped = loop.get("shipped_file")
    if qa.get("status") != "pass" or not shipped:
        return None
    attempts = list(manifest.get("attempts") or [])
    return {
        "schema": LOOP_SCHEMA,
        "ok": True,
        "status": "pass",
        "exit_code": 0,
        "attempts": attempts,
        "attempts_used": len(attempts),
        "shipped_file": shipped,
        "manifest_file": "manifest.json",
    }


_ATTEMPT_KEYS = (
    "attempt",
    "seed",
    "caption",
    "reference_audio",
    "remediation_applied",
    "post_process",
    "status",
    "failure_codes",
    "primary_failure",
    "next_remediation",
    "score",
    "checks",
    "qa_findings",
    "master",
    "errors",
    "analysis_notes",
)


def _attempt_records(attempts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{k: a.get(k) for k in _ATTEMPT_KEYS if k in a} for a in attempts]


def _read_json_object(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return doc if isinstance(doc, dict) else None


def checkpoint_completed_takes(
    out_dir: Path,
    job: dict[str, Any],
    attempts: list[dict[str, Any]],
    *,
    max_attempts: int,
    must_contain: list[str],
    max_above_380: float,
    min_lyric_recall: float,
    require_natural_vocals: bool,
) -> None:
    """Persist finished takes immediately so a power cut loses at most the in-flight take."""
    manifest = build_manifest(
        track=str(job["track"]),
        render=str(job["version"]),
        outputs=[],
        base_dir=out_dir,
        job_path=None,
        caption=str(job["caption"]),
        lyrics=_job_lyrics(job),
        seeds=[a["seed"] for a in attempts if isinstance(a.get("seed"), int)],
    )
    manifest["qa"] = {"status": "running", "loop_schema": LOOP_SCHEMA}
    manifest["qa_loop"] = {
        "max_attempts": max_attempts,
        "must_contain": must_contain,
        "max_above_380": max_above_380,
        "min_lyric_recall": min_lyric_recall,
        "require_natural_vocals": require_natural_vocals,
        "shipped_file": None,
    }
    manifest["attempts"] = _attempt_records(attempts)
    write_manifest(manifest, out_dir / "manifest.json")


def _completed_checkpoint_attempts(manifest: dict[str, Any] | None) -> list[dict[str, Any]]:
    completed: list[dict[str, Any]] = []
    for record in (manifest or {}).get("attempts") or []:
        if not isinstance(record, dict):
            continue
        status = str(record.get("status") or "").strip().lower()
        if status in {"pass", "fail", "failed"}:
            completed.append(copy.deepcopy(record))
    completed.sort(key=lambda item: int(item.get("attempt") or 0))
    return completed


def _restore_loop_state(
    job: dict[str, Any],
    attempts: list[dict[str, Any]],
    *,
    low_register_reference: str | None,
) -> tuple[dict[str, Any], list[str]]:
    state: dict[str, Any] = {
        "caption": str(job["caption"]),
        "reference_audio": job.get("reference_audio"),
        "low_register_reference": low_register_reference,
        "forbid_large_dsp_pitch_shift": True,
        "trim_silence": False,
    }
    pending: list[str] = []
    for record in attempts:
        if str(record.get("caption") or ""):
            state["caption"] = str(record["caption"])
        actions = list(record.get("next_remediation") or [])
        pending = actions
        if STRENGTHEN_LOW_REGISTER_CAPTION in actions:
            state["caption"] = _append_phrase(state["caption"], LOW_REGISTER_PHRASE)
        if RAISE_VOCAL_PROMINENCE in actions:
            state["caption"] = _append_phrase(state["caption"], PROMINENCE_PHRASE)
        if "rerender_native" in actions:
            state["caption"] = _append_phrase(state["caption"], NATURAL_TIMBRE_PHRASE)
            if low_register_reference:
                state["reference_audio"] = low_register_reference
        if SWAP_REFERENCE_ANCHOR in actions and low_register_reference:
            state["reference_audio"] = low_register_reference
        if TRIM_SILENCE in actions:
            state["trim_silence"] = True
        if SHORTEN_LYRIC_LINES in actions:
            state["caption"] = _append_phrase(state["caption"], CLIPPED_PHRASE_PHRASE)
        if FLATTEN_DELIVERY_CAPTION in actions:
            state["caption"] = _append_phrase(state["caption"], FLAT_DELIVERY_PHRASE)
        if PUNCH_BACKING_CAPTION in actions:
            state["caption"] = _append_phrase(state["caption"], PUNCH_BACKING_PHRASE)
    return state, pending


def _failed_resume_report(manifest: dict[str, Any], report_path: Path) -> dict[str, Any] | None:
    qa = manifest.get("qa") if isinstance(manifest.get("qa"), dict) else {}
    if qa.get("status") != "fail":
        return None
    existing = _read_json_object(report_path)
    if existing and existing.get("schema") == LOOP_SCHEMA:
        return existing
    attempts = _completed_checkpoint_attempts(manifest)
    if not attempts:
        return None
    best = max(attempts, key=lambda a: (a.get("score", -1e9), -int(a.get("attempt") or 0)))
    return {
        "schema": LOOP_SCHEMA,
        "ok": False,
        "status": "fail",
        "exit_code": 3,
        "attempts": attempts,
        "attempts_used": len(attempts),
        "shipped_file": (manifest.get("qa_loop") or {}).get("shipped_file"),
        "best_attempt": best.get("attempt"),
        "best_attempt_failure_codes": best.get("failure_codes", []),
        "manifest_file": "manifest.json",
    }


def _emit_attempt_result(record: dict[str, Any], out_dir: Path) -> None:
    attempt = int(record.get("attempt") or 0)
    status = "passed" if record.get("status") == "pass" else "failed"
    master = record.get("master")
    artifact = None
    if isinstance(master, str) and master:
        path = Path(master)
        if not path.is_absolute():
            path = out_dir / path
        if path.is_file():
            artifact = str(path.resolve())
    codes = record.get("failure_codes") or []
    error = ", ".join(str(c) for c in codes) if codes else None
    emit_item(
        f"attempt-{attempt:02d}",
        status,
        stage="produce",
        attempt=attempt,
        seed=record.get("seed") if isinstance(record.get("seed"), int) else None,
        artifact=artifact,
        error=error,
    )


def run_qa_loop(
    job_or_path: dict[str, Any] | str | Path,
    *,
    out_dir: str | Path,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    must_contain: list[str] | None = None,
    max_above_380: float = DEFAULT_MAX_ABOVE_380,
    min_lyric_recall: float = DEFAULT_MIN_LYRIC_RECALL,
    require_natural_vocals: bool = True,
    no_ship_on_fail: bool = True,
    allow_best_effort: bool = False,
    max_trailing_silence_s: float = DEFAULT_MAX_TRAILING_SILENCE_S,
    low_register_reference: str | None = None,
    device: str = "auto",
    backend: EngineBackend | None = None,
    analyzer: Analyzer | None = None,
    separate: bool = True,
    critic: bool = False,
    install_dir: str | Path | None = None,
    resume: bool = False,
    reroll: bool = False,
) -> dict[str, Any]:
    """Run the deterministic closed QA loop and return a structured report."""
    if resume and reroll:
        raise ValueError("resume and reroll cannot both be true")
    if isinstance(job_or_path, dict):
        job = copy.deepcopy(job_or_path)
        job_dir = None
    else:
        jp = Path(job_or_path)
        job = json.loads(jp.read_text(encoding="utf-8"))
        job_dir = jp.parent
    errors = validate_job(job)
    if errors:
        return {"schema": LOOP_SCHEMA, "ok": False, "status": "invalid_job", "errors": errors, "exit_code": 2}

    if mock_engine_enabled():
        if backend is None:
            backend = MockToneBackend()
        if analyzer is None:
            analyzer = make_mock_analyzer(job)
        separate = False
        # Mock tones are not sung voices; skip the naturalness gate so the
        # agent-loop battery can grade duration, files, and provenance.
        require_natural_vocals = False

    od_preview = Path(out_dir)
    resume_attempts: list[dict[str, Any]] = []
    if resume:
        existing = _read_json_object(od_preview / "manifest.json")
        if existing is not None:
            reuse = _passing_reuse_report(existing)
            shipped = reuse.get("shipped_file") if reuse else None
            if reuse and isinstance(shipped, str) and (od_preview / shipped).is_file():
                ids = []
                for record in reuse["attempts"]:
                    if not isinstance(record, dict):
                        continue
                    attempt_n = int(record.get("attempt") or 0)
                    ids.append(f"attempt-{attempt_n:02d}")
                emit_targets(ids)
                for record in reuse["attempts"]:
                    if not isinstance(record, dict):
                        continue
                    attempt_n = int(record.get("attempt") or 0)
                    emit_item(
                        f"attempt-{attempt_n:02d}",
                        "reused",
                        stage="produce",
                        attempt=attempt_n,
                        seed=record.get("seed") if isinstance(record.get("seed"), int) else None,
                        artifact=None,
                        error=None,
                    )
                return reuse
            finished_fail = _failed_resume_report(existing, od_preview / "qa_loop_report.json")
            loop_meta = existing.get("qa_loop") if isinstance(existing.get("qa_loop"), dict) else {}
            recorded_max = int(loop_meta.get("max_attempts") or max_attempts)
            completed = _completed_checkpoint_attempts(existing)
            if finished_fail and len(completed) >= recorded_max:
                return finished_fail
            resume_attempts = completed
    if reroll and previous_output_exists(od_preview):
        archive_previous_take(od_preview)
    if reroll:
        collected = _collect_seeds(job, od_preview)
        nxt = (max(collected) if collected else 0) + 9973
        job["seeds"] = [nxt]

    must_contain = list(must_contain or [])
    qa_cfg = job.get("qa") or {}
    for w in qa_cfg.get("must_contain", []) or []:
        if w not in must_contain:
            must_contain.append(str(w))
    max_attempts = max(1, int(max_attempts))
    ship_on_fail = bool(allow_best_effort) or not no_ship_on_fail

    od = Path(out_dir)
    od.mkdir(parents=True, exist_ok=True)
    if not resume:
        for stale in ("release.mp3", "release.wav", "best_effort.mp3", "best_effort.wav"):
            (od / stale).unlink(missing_ok=True)

    if resume and resume_attempts:
        state, pending_remediation = _restore_loop_state(
            job, resume_attempts, low_register_reference=low_register_reference
        )
        attempts = list(resume_attempts)
        passing = next((record for record in attempts if record.get("status") == "pass"), None)
        start_attempt = int(attempts[-1].get("attempt") or 0) + 1
    else:
        state = {
            "caption": str(job["caption"]),
            "reference_audio": job.get("reference_audio"),
            "low_register_reference": low_register_reference,
            "forbid_large_dsp_pitch_shift": True,
            "trim_silence": False,
        }
        attempts = []
        passing = None
        pending_remediation = []
        start_attempt = 1
    emit_targets([f"attempt-{n:02d}" for n in range(1, max_attempts + 1)])
    if resume:
        for record in attempts:
            attempt_n = int(record.get("attempt") or 0)
            status = "passed" if record.get("status") == "pass" else "failed"
            emit_item(
                f"attempt-{attempt_n:02d}",
                "reused" if status == "passed" else status,
                stage="produce",
                attempt=attempt_n,
                seed=record.get("seed") if isinstance(record.get("seed"), int) else None,
                artifact=None,
                error=", ".join(str(c) for c in (record.get("failure_codes") or [])) or None,
            )

    for attempt in range(start_attempt, max_attempts + 1):
        if passing is not None:
            break
        adir = od / f"attempt_{attempt:02d}"
        adir.mkdir(parents=True, exist_ok=True)
        seed = _seed_for(job, attempt)
        emit_item(f"attempt-{attempt:02d}", "running", stage="produce", attempt=attempt, seed=seed)
        _progress(f"attempt {attempt} seed={seed} render")
        ajob = copy.deepcopy(job)
        ajob["caption"] = state["caption"]
        ajob["seeds"] = [seed]
        if state.get("reference_audio"):
            ajob["reference_audio"] = state["reference_audio"]
        if job_dir is not None:
            # Resolve relative inputs against the original job directory.
            for key in ("reference_audio", "north_star"):
                val = ajob.get(key)
                if isinstance(val, str) and not Path(val).is_absolute():
                    ajob[key] = str((job_dir / val).resolve())
            for part in ajob.get("parts", []):
                src = part.get("src_audio")
                if isinstance(src, str) and not Path(src).is_absolute():
                    part["src_audio"] = str((job_dir / src).resolve())

        record: dict[str, Any] = {
            "attempt": attempt,
            "seed": seed,
            "caption": ajob["caption"],
            "reference_audio": Path(str(ajob["reference_audio"])).name if ajob.get("reference_audio") else None,
            "remediation_applied": list(pending_remediation),
            "dsp_pitch_shift_forbidden": True,
        }
        try:
            render = run_job(
                ajob,
                out_dir=adir,
                device=device,
                unload_ollama=True,
                backend=backend,
                install_dir=install_dir,
                render_label=f"attempt-{attempt}",
            )
        except Exception as exc:
            render = {"ok": False, "errors": [f"render error: {type(exc).__name__}: {exc}"]}
        if not render.get("ok"):
            record.update(
                {
                    "status": "fail",
                    "failure_codes": [RENDER_FAILED],
                    "errors": render.get("errors", []),
                    "score": -100.0,
                    "qa_findings": findings_from_report(
                        {
                            "failure_codes": [RENDER_FAILED],
                            "errors": render.get("errors", []),
                        }
                    ),
                }
            )
            pending_remediation = [REROLL_SEED]
            record["next_remediation"] = pending_remediation
            attempts.append(record)
            _emit_attempt_result(record, od)
            checkpoint_completed_takes(
                od,
                job,
                attempts,
                max_attempts=max_attempts,
                must_contain=must_contain,
                max_above_380=max_above_380,
                min_lyric_recall=min_lyric_recall,
                require_natural_vocals=require_natural_vocals,
            )
            continue

        master = adir / "master.wav"
        _progress(f"attempt {attempt} QA")
        if state.get("trim_silence"):
            m, sr = read_wav(master)
            write_wav(master, trim_trailing_silence(m, sr), sr)
            record["post_process"] = [TRIM_SILENCE]

        ev = evaluate_candidate(
            master,
            ajob,
            work_dir=adir / "analysis",
            must_contain=must_contain,
            max_above_380=max_above_380,
            min_lyric_recall=min_lyric_recall,
            require_natural_vocals=require_natural_vocals,
            max_trailing_silence_s=max_trailing_silence_s,
            analyzer=analyzer,
            separate=separate,
            critic=critic,
        )
        # Silence-only failure: trim deterministically and re-check this attempt.
        if ev["failure_codes"] == [TRAILING_SILENCE_LONG]:
            m, sr = read_wav(master)
            write_wav(master, trim_trailing_silence(m, sr), sr)
            record.setdefault("post_process", []).append(TRIM_SILENCE)
            ev = evaluate_candidate(
                master,
                ajob,
                work_dir=adir / "analysis",
                must_contain=must_contain,
                max_above_380=max_above_380,
                min_lyric_recall=min_lyric_recall,
                require_natural_vocals=require_natural_vocals,
                max_trailing_silence_s=max_trailing_silence_s,
                analyzer=analyzer,
                separate=separate,
                critic=critic,
            )

        atomic_write_json(adir / "loop_qa.json", ev)
        record.update(
            {
                "status": ev["status"],
                "failure_codes": ev["failure_codes"],
                "score": score_candidate(ev),
                "checks": ev["checks"],
                "qa_findings": ev.get("qa_findings") or findings_from_report(ev),
                "master": f"attempt_{attempt:02d}/master.wav",
                "analysis_notes": ev.get("analysis_notes", []),
            }
        )
        if ev["status"] == "pass":
            record["next_remediation"] = []
            attempts.append(record)
            _emit_attempt_result(record, od)
            checkpoint_completed_takes(
                od,
                job,
                attempts,
                max_attempts=max_attempts,
                must_contain=must_contain,
                max_above_380=max_above_380,
                min_lyric_recall=min_lyric_recall,
                require_natural_vocals=require_natural_vocals,
            )
            passing = record
            break

        top = ev["failure_codes"][0]
        actions = remediation_for(top, state)
        record["primary_failure"] = top
        record["next_remediation"] = actions
        attempts.append(record)
        _emit_attempt_result(record, od)
        checkpoint_completed_takes(
            od,
            job,
            attempts,
            max_attempts=max_attempts,
            must_contain=must_contain,
            max_above_380=max_above_380,
            min_lyric_recall=min_lyric_recall,
            require_natural_vocals=require_natural_vocals,
        )
        pending_remediation = actions

        if STRENGTHEN_LOW_REGISTER_CAPTION in actions:
            state["caption"] = _append_phrase(state["caption"], LOW_REGISTER_PHRASE)
        if RAISE_VOCAL_PROMINENCE in actions:
            state["caption"] = _append_phrase(state["caption"], PROMINENCE_PHRASE)
        if "rerender_native" in actions:
            state["caption"] = _append_phrase(state["caption"], NATURAL_TIMBRE_PHRASE)
            if low_register_reference:
                state["reference_audio"] = low_register_reference
        if SWAP_REFERENCE_ANCHOR in actions and low_register_reference:
            state["reference_audio"] = low_register_reference
        if TRIM_SILENCE in actions:
            state["trim_silence"] = True
        if SHORTEN_LYRIC_LINES in actions:
            state["caption"] = _append_phrase(state["caption"], CLIPPED_PHRASE_PHRASE)
        if FLATTEN_DELIVERY_CAPTION in actions:
            state["caption"] = _append_phrase(state["caption"], FLAT_DELIVERY_PHRASE)
        if PUNCH_BACKING_CAPTION in actions:
            state["caption"] = _append_phrase(state["caption"], PUNCH_BACKING_PHRASE)

    best = passing or max(attempts, key=lambda a: (a.get("score", -1e9), -a["attempt"]))
    shipped: str | None = None
    ship_kind: str | None = None
    chosen = passing if passing is not None else (best if ship_on_fail and best.get("master") else None)
    if chosen is not None and chosen.get("master"):
        src = od / chosen["master"]
        kind = "release" if passing is not None else "best_effort"
        dst = od / f"{kind}.mp3"
        try:
            export_clean_audio(src, dst, bitrate="320k")
            if not dst.is_file() or dst.stat().st_size == 0:
                raise RuntimeError("empty export")
        except Exception:
            dst.unlink(missing_ok=True)
            dst = od / f"{kind}.wav"
            export_clean_audio(src, dst)
        shipped = dst.name
        ship_kind = kind

    ok = passing is not None
    report: dict[str, Any] = {
        "schema": LOOP_SCHEMA,
        "ok": ok,
        "status": "pass" if ok else "fail",
        "attempts_used": len(attempts),
        "max_attempts": max_attempts,
        "must_contain": must_contain,
        "shipped_file": shipped,
        "ship_kind": ship_kind,
        "best_attempt": best["attempt"],
        "best_attempt_failure_codes": best.get("failure_codes", []),
        "attempts": attempts,
        "exit_code": 0 if ok else 3,
    }
    if not ok:
        codes = best.get("failure_codes", [])
        report["next_actions"] = [
            {"code": c, "actions": remediation_for(c, state), "hint": HINTS.get(c, "")} for c in codes
        ]
        report["message"] = (
            "QA did not pass within max_attempts. No release was exported."
            if shipped is None
            else "QA did not pass; best effort exported only because best-effort shipping was requested."
        )

    manifest = build_manifest(
        track=str(job["track"]),
        render=str(job["version"]),
        outputs=[od / shipped] if shipped else [],
        base_dir=od,
        job_path=None,
        caption=str(job["caption"]),
        lyrics=_job_lyrics(job),
        seeds=[a["seed"] for a in attempts],
    )
    manifest["qa"] = {"status": report["status"], "loop_schema": LOOP_SCHEMA}
    manifest["qa_loop"] = {
        "max_attempts": max_attempts,
        "must_contain": must_contain,
        "max_above_380": max_above_380,
        "min_lyric_recall": min_lyric_recall,
        "require_natural_vocals": require_natural_vocals,
        "shipped_file": shipped,
    }
    manifest["attempts"] = _attempt_records(attempts)
    write_manifest(manifest, od / "manifest.json")
    report["manifest_file"] = "manifest.json"
    atomic_write_json(od / "qa_loop_report.json", report)
    return report
