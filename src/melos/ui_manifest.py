"""Read-only adapter from Melos jobs and production manifests to ui-state/1."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from melos.qa_detail import findings_from_attempt
from melos.schema import JOB_SCHEMA, validate_job
from melos.ui_state import make_item, make_state, validate_state

STEP_DEFS = (
    (1, "validate", "Validate job"),
    (2, "produce", "Produce: render, QA, retry"),
    (3, "verify", "Verify provenance"),
)
ATTEMPT_DIR_RE = re.compile(r"^attempt_(\d+)$")
HISTORY_TAKE_RE = re.compile(r"^take_(\d+)$")


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _optional_manifest(path: Path, warnings: list[str]) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        doc = _read_json(path)
    except (OSError, ValueError):
        warnings.append(f"could not parse {path.name}")
        return None
    if not isinstance(doc, dict):
        warnings.append(f"{path.name} is not an object")
        return None
    return doc


def _abs(path: Path | None) -> str | None:
    if path is None:
        return None
    return str(path.resolve())


def _resolve_against(value: Any, base: Path) -> Path | None:
    if not isinstance(value, str) or not value.strip():
        return None
    path = Path(value)
    if not path.is_absolute():
        path = base / path
    return path


def _job_duration(job: dict[str, Any]) -> float | None:
    parts = job.get("parts") or []
    if not parts:
        return None
    total = 0.0
    for part in parts:
        if not isinstance(part, dict):
            return None
        duration = part.get("duration_s")
        if not isinstance(duration, (int, float)) or isinstance(duration, bool):
            return None
        total += float(duration)
    return total


def _attempt_status(raw: Any) -> str:
    text = str(raw or "").strip().lower()
    if text == "pass":
        return "passed"
    if text in {"fail", "failed"}:
        return "failed"
    return "queued"


def _failure_error(codes: Any) -> str | None:
    if not codes:
        return None
    if isinstance(codes, str):
        return codes or None
    joined = ", ".join(str(c) for c in codes if c)
    return joined or None


def _attempt_dirs(out_dir: Path) -> list[tuple[int, Path]]:
    found: list[tuple[int, Path]] = []
    if not out_dir.is_dir():
        return found
    for child in out_dir.iterdir():
        match = ATTEMPT_DIR_RE.match(child.name)
        if match and child.is_dir():
            found.append((int(match.group(1)), child))
    found.sort(key=lambda item: item[0])
    return found


def _history_manifests(out_dir: Path) -> list[str]:
    history = out_dir / "history"
    if not history.is_dir():
        return []
    found: list[tuple[int, Path]] = []
    for child in history.iterdir():
        match = HISTORY_TAKE_RE.match(child.name)
        manifest = child / "manifest.json"
        if match and manifest.is_file():
            found.append((int(match.group(1)), manifest.resolve()))
    found.sort(key=lambda item: item[0])
    return [str(path) for _, path in found]


def previous_output_exists(out_dir: str | Path) -> bool:
    od = Path(out_dir)
    if (od / "manifest.json").is_file() or (od / "qa_loop_report.json").is_file():
        return True
    return bool(_attempt_dirs(od))


def load_state(
    input_path: str | Path,
    out_dir: str | Path | None = None,
    *,
    step: str = "produce",
    device: str = "auto",
) -> dict[str, Any]:
    source = Path(input_path)
    if not source.is_file():
        raise ValueError(f"{source.name}: file not found")
    try:
        job = _read_json(source)
    except (OSError, ValueError) as exc:
        raise ValueError(f"{source.name}: invalid JSON ({exc})") from exc
    if not isinstance(job, dict):
        raise ValueError(f"{source.name}: expected a JSON object")
    if job.get("schema") != JOB_SCHEMA:
        raise ValueError(f"{source.name}: expected {JOB_SCHEMA}")

    project_dir = source.resolve().parent
    renders = Path(out_dir).resolve() if out_dir is not None else (project_dir / f"{source.stem}_produce")
    warnings: list[str] = []
    errors = validate_job(job)
    warnings.extend(errors)

    manifest_path = renders / "manifest.json"
    manifest = _optional_manifest(manifest_path, warnings)
    duration_s = _job_duration(job)
    track = str(job.get("track") or source.stem)
    mode = str(job.get("mode") or "")
    seeds = job.get("seeds") or [None]
    first_seed = seeds[0] if isinstance(seeds, list) and seeds else None
    if isinstance(first_seed, bool) or not isinstance(first_seed, int):
        first_seed = None

    items: list[dict[str, Any]] = []
    attempts = list((manifest or {}).get("attempts") or []) if manifest else []
    if attempts:
        for record in attempts:
            if not isinstance(record, dict):
                continue
            number = record.get("attempt")
            try:
                attempt_n = int(number)
            except (TypeError, ValueError):
                attempt_n = len(items) + 1
            item = make_item(
                f"attempt-{attempt_n:02d}",
                label=track,
                section=mode,
                stage="produce",
                status=_attempt_status(record.get("status")),
                duration_s=duration_s,
                attempt=attempt_n,
                seed=record.get("seed") if isinstance(record.get("seed"), int) else None,
            )
            master = _resolve_against(record.get("master"), manifest_path.parent)
            if master is not None and master.is_file():
                item["artifact"] = _abs(master)
            item["error"] = _failure_error(record.get("failure_codes"))
            findings = findings_from_attempt(record, out_dir=renders, attempt=attempt_n)
            if findings:
                item["qa_findings"] = findings
            items.append(item)
    elif manifest is None and _attempt_dirs(renders):
        for attempt_n, adir in _attempt_dirs(renders):
            item = make_item(
                f"attempt-{attempt_n:02d}",
                label=track,
                section=mode,
                stage="produce",
                status="failed",
                duration_s=duration_s,
                attempt=attempt_n,
                seed=first_seed,
                error="interrupted",
            )
            master = adir / "master.wav"
            if master.is_file():
                item["artifact"] = _abs(master)
            findings = findings_from_attempt({"attempt": attempt_n}, out_dir=renders, attempt=attempt_n)
            if findings:
                item["qa_findings"] = findings
            items.append(item)
    else:
        items.append(
            make_item(
                "attempt-01",
                label=track,
                section=mode,
                stage="produce",
                status="queued",
                duration_s=duration_s,
                seed=first_seed,
            )
        )

    shipped_name = None
    if isinstance((manifest or {}).get("qa_loop"), dict):
        shipped_name = manifest["qa_loop"].get("shipped_file")
    shipped_path = None
    if isinstance(shipped_name, str) and shipped_name:
        candidate = renders / shipped_name
        if candidate.is_file():
            shipped_path = candidate

    validate_status = "passed" if not errors else "failed"
    if manifest is None and not _attempt_dirs(renders):
        produce_status = "queued"
    elif (
        manifest is not None
        and isinstance(manifest.get("qa"), dict)
        and manifest["qa"].get("status") == "pass"
        and shipped_path is not None
    ):
        produce_status = "passed"
    elif manifest is not None and isinstance(manifest.get("qa"), dict) and manifest["qa"].get("status") == "running":
        produce_status = "queued"
    else:
        produce_status = "failed"

    active = step if step in {entry[1] for entry in STEP_DEFS} else "produce"
    steps = []
    statuses = {"validate": validate_status, "produce": produce_status, "verify": "queued"}
    for number, sid, label in STEP_DEFS:
        steps.append({"number": number, "id": sid, "label": label, "status": statuses[sid]})

    review = renders / "qa_loop_report.json"
    artifacts = {
        "manifest": _abs(manifest_path) if manifest_path.is_file() else None,
        "contact_sheet": None,
        "final": _abs(shipped_path) if shipped_path is not None else None,
        "review": _abs(review) if review.is_file() else None,
        "history": _history_manifests(renders),
    }
    state = make_state(
        {
            "name": track,
            "input": _abs(source),
            "out_dir": _abs(renders),
            "hardware_profile": device,
        },
        steps,
        items,
        active,
        artifacts=artifacts,
        options={"device": device},
        warnings=warnings,
    )
    return validate_state(state)
