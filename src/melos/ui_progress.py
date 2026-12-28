"""Parse engine progress lines and derive TUI health summaries."""

from __future__ import annotations

import re
from typing import Any

STEP_RE = re.compile(
    r"\[(?P<step>\d+)\s*/\s*(?P<steps>\d+)\]"
    r"(?:\s*Sliding Window\s*(?P<window>\d+)\s*/\s*(?P<windows>\d+))?"
    r"(?:\s*-\s*(?P<stage>[^|\r\n]+))?"
    r"(?:\|\s*Phase\s*(?P<phase>\d+)\s*/\s*(?P<phases>\d+)\s*(?P<phase_name>[^\r\n]+))?",
    re.IGNORECASE,
)
WINDOW_RE = re.compile(r"Sliding Window\s*(\d+)\s*/\s*(\d+)", re.IGNORECASE)
PHASE_RE = re.compile(r"Phase\s*(\d+)\s*/\s*(\d+)\s*([^\r\n|]+)", re.IGNORECASE)
LOAD_RE = re.compile(r"(loading|preload|vram|model load|loaded model|keep_alive)", re.IGNORECASE)
ATTEMPT_RE = re.compile(r"attempt[_\s-]*(\d+)", re.IGNORECASE)
QA_STAGE_RE = re.compile(r"\b(render(?:ing)?|separat(?:e|ion)|transcri(?:be|ption)|qa|master(?:ing)?|export)\b", re.IGNORECASE)
QA_CODE_RE = re.compile(
    r"\b("
    r"VOCAL_FORMANT_MISMATCH|PIERCING_HIGH_OCTAVE|MISSING_REQUIRED_ANCHOR|LYRIC_RECALL_LOW|"
    r"LYRIC_QA_UNAVAILABLE|BRIDGE_GENDER_MISMATCH|VOCAL_TOO_CONTINUOUS|PHRASE_TOO_LONG|"
    r"MELODY_TOO_BOUNCY|BACKING_NOT_PERCUSSIVE|CLIPPING_OR_SEAM|TRAILING_SILENCE_LONG|"
    r"RENDER_FAILED|QA_GATE_FAILED"
    r")\b"
)


def format_duration(seconds: float | int | None) -> str:
    if seconds is None:
        return "--"
    total = max(0, int(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours:d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:d}:{secs:02d}"


def format_eta(seconds: float | int | None) -> str:
    if seconds is None:
        return "--"
    return format_duration(seconds)


def parse_engine_progress(line: str) -> dict[str, Any] | None:
    text = " ".join(str(line or "").replace("\r", " ").split())
    if not text:
        return None
    info: dict[str, Any] = {"raw": text}
    match = STEP_RE.search(text)
    if match:
        info["step"] = int(match.group("step"))
        info["steps"] = int(match.group("steps"))
        if match.group("window"):
            info["window"] = int(match.group("window"))
            info["windows"] = int(match.group("windows"))
        if match.group("stage"):
            info["stage"] = match.group("stage").strip(" -")
        if match.group("phase"):
            info["phase"] = int(match.group("phase"))
            info["phases"] = int(match.group("phases"))
            info["phase_name"] = (match.group("phase_name") or "").strip()
    window = WINDOW_RE.search(text)
    if window and "window" not in info:
        info["window"] = int(window.group(1))
        info["windows"] = int(window.group(2))
    phase = PHASE_RE.search(text)
    if phase and "phase" not in info:
        info["phase"] = int(phase.group(1))
        info["phases"] = int(phase.group(2))
        info["phase_name"] = phase.group(3).strip()
    if LOAD_RE.search(text):
        info["loading"] = True
        info.setdefault("stage", "model load")
    attempt = ATTEMPT_RE.search(text)
    if attempt:
        info["attempt"] = int(attempt.group(1))
    stage = QA_STAGE_RE.search(text)
    if stage and "stage" not in info:
        info["stage"] = stage.group(1).lower()
    if len(info) == 1:
        return None
    return info


def format_inner_progress(info: dict[str, Any] | None) -> str:
    if not info:
        return "idle"
    parts: list[str] = []
    if info.get("attempt"):
        parts.append(f"attempt {info['attempt']}")
    if info.get("loading") and not info.get("step"):
        parts.append("model load / VRAM preload")
    if info.get("window") and info.get("windows"):
        parts.append(f"window {info['window']}/{info['windows']}")
    if info.get("step") and info.get("steps"):
        parts.append(f"denoise {info['step']}/{info['steps']}")
    if info.get("phase_name"):
        parts.append(str(info["phase_name"]))
    elif info.get("stage"):
        parts.append(str(info["stage"]))
    return " · ".join(parts) if parts else str(info.get("raw") or "working")


def health_counts(state: dict[str, Any], *, max_attempts: int = 3) -> dict[str, int]:
    counts = {
        "passed": 0,
        "failed": 0,
        "retrying": 0,
        "active": 0,
        "pending": 0,
        "skipped": 0,
        "total": 0,
    }
    for item in state.get("items") or []:
        counts["total"] += 1
        status = item.get("status")
        attempt = item.get("attempt")
        if status == "passed":
            counts["passed"] += 1
        elif status == "reused":
            counts["skipped"] += 1
        elif status == "failed":
            counts["failed"] += 1
        elif status == "running":
            counts["active"] += 1
            if isinstance(attempt, int) and attempt > 1:
                counts["retrying"] += 1
        else:
            counts["pending"] += 1
    done = counts["passed"] + counts["failed"] + counts["skipped"]
    counts["percent"] = int(round(done / counts["total"] * 100)) if counts["total"] else 0
    counts["max_attempts"] = max_attempts
    return counts


def _item_code(item: dict[str, Any]) -> str:
    error = str(item.get("error") or "")
    match = QA_CODE_RE.search(error)
    return match.group(1) if match else (error or "failed")


def anomaly_alerts(state: dict[str, Any], *, max_attempts: int = 3) -> list[str]:
    alerts: list[str] = []
    items = list(state.get("items") or [])
    failed = [item for item in items if item.get("status") == "failed"]
    if failed:
        codes = [_item_code(item) for item in failed]
        alerts.append(
            f"{len(failed)} take(s) failed QA ({', '.join(sorted(set(codes)))}). "
            "Inspect the failed takes before spending more GPU time."
        )
    retrying = [
        item
        for item in items
        if item.get("status") == "running" and isinstance(item.get("attempt"), int) and int(item["attempt"]) > 1
    ]
    if retrying:
        labels = ", ".join(f"{item['id']} attempt {item['attempt']}/{max_attempts}" for item in retrying)
        alerts.append(f"Retrying {labels}. Repeated QA failures usually mean a systemic problem.")
    consecutive = 1
    last_code = None
    worst = 1
    worst_code = None
    for item in items:
        if item.get("status") != "failed":
            consecutive = 1
            last_code = None
            continue
        code = _item_code(item)
        if code == last_code:
            consecutive += 1
        else:
            consecutive = 1
            last_code = code
        if consecutive > worst:
            worst = consecutive
            worst_code = code
    if worst >= 2 and worst_code:
        alerts.append(
            f"{worst} consecutive takes failed with {worst_code}. "
            "Stop or inspect before burning more GPU hours; retries will likely fail the same way."
        )
    failed_attempts = [item for item in items if item.get("status") == "failed"]
    if len(failed_attempts) >= max_attempts and not any(item.get("status") == "passed" for item in items):
        alerts.append(
            f"All {len(failed_attempts)} recorded takes failed QA. "
            "Press i to inspect failure codes, then r to re-roll with a new seed after archiving."
        )
    return alerts
