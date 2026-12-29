"""Prune failed or superseded takes and temp files. Dry-run by default."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from melos.paths import resolve_where

SCHEMA = "melos-clean/1"
ATTEMPT_RE = re.compile(r"^attempt_(\d+)$")
TEMP_NAMES = {".melos-job.log", ".tui-job.log"}
TEMP_SUFFIXES = {".tmp", ".temp", ".engine_req.json"}
KEEP_NAMES = {
    "manifest.json",
    "qa_loop_report.json",
    "release.mp3",
    "release.wav",
    "job.json",
    ".tui-job.json",
}


def _manifest_passed(path: Path) -> bool:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    qa = data.get("qa") if isinstance(data, dict) else None
    if isinstance(qa, dict) and str(qa.get("status")) == "pass":
        return True
    loop = data.get("qa_loop") if isinstance(data, dict) else None
    return isinstance(loop, dict) and bool(loop.get("shipped_file"))


def _scan_roots(extra: list[Path] | None = None) -> list[Path]:
    roots = [Path.cwd()]
    where = resolve_where(write=False)
    for item in where.get("project_roots") or []:
        roots.append(Path(item))
    if extra:
        roots.extend(extra)
    out: list[Path] = []
    seen: set[Path] = set()
    for root in roots:
        resolved = root.resolve()
        if resolved not in seen and resolved.is_dir():
            seen.add(resolved)
            out.append(resolved)
    return out


def plan_clean(roots: list[Path] | None = None) -> dict[str, Any]:
    candidates: list[dict[str, str]] = []
    kept: list[str] = []
    for root in _scan_roots(roots):
        for manifest in root.rglob("manifest.json"):
            out_dir = manifest.parent
            if "history" in out_dir.parts:
                kept.append(str(manifest))
                continue
            passed = _manifest_passed(manifest)
            if passed:
                kept.append(str(manifest))
                release = out_dir / "release.mp3"
                if release.is_file():
                    kept.append(str(release))
            for child in out_dir.iterdir():
                if child.name in KEEP_NAMES or child.name == "history":
                    kept.append(str(child))
                    continue
                if child.is_dir() and ATTEMPT_RE.match(child.name):
                    loop = child / "loop_qa.json"
                    failed = True
                    if loop.is_file():
                        try:
                            failed = json.loads(loop.read_text(encoding="utf-8")).get("status") != "pass"
                        except (OSError, json.JSONDecodeError):
                            failed = True
                    if failed and not passed:
                        candidates.append({"path": str(child), "reason": "failed take"})
                    elif failed and passed:
                        candidates.append({"path": str(child), "reason": "superseded failed take"})
                    else:
                        kept.append(str(child))
                    continue
                if child.name in TEMP_NAMES or child.suffix in TEMP_SUFFIXES or child.name.endswith(".engine_req.json"):
                    candidates.append({"path": str(child), "reason": "temp file"})
    # De-duplicate
    uniq = []
    seen = set()
    for item in candidates:
        if item["path"] not in seen:
            seen.add(item["path"])
            uniq.append(item)
    return {
        "schema": SCHEMA,
        "ok": True,
        "dry_run": True,
        "candidates": uniq,
        "kept": sorted(set(kept)),
        "deleted": [],
        "next_command": "melos clean --apply" if uniq else "melos status --json",
        "steps": [
            {"step": 1, "title": "Scan produce directories", "ok": True, "detail": f"{len(uniq)} candidate(s)"},
            {"step": 2, "title": "Protect finished takes, checkpoints, manifests", "ok": True, "detail": f"{len(set(kept))} kept"},
        ],
    }


def run_clean(*, apply: bool = False, roots: list[Path] | None = None) -> dict[str, Any]:
    report = plan_clean(roots)
    report["dry_run"] = not apply
    if not apply:
        return report
    deleted: list[str] = []
    import shutil

    for item in report["candidates"]:
        path = Path(item["path"])
        if not path.exists():
            continue
        # Never delete protected names even if they slipped into candidates.
        if path.name in KEEP_NAMES or path.name == "history" or "history" in path.parts:
            continue
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink()
        deleted.append(str(path))
    report["deleted"] = deleted
    return report


def format_clean_report(report: dict[str, Any]) -> str:
    lines = []
    steps = report.get("steps") or []
    total = len(steps) or 1
    for step in steps:
        lines.append(f"Step {step['step']}/{total}  {step['title']}")
        lines.append(f"  {'PASS' if step['ok'] else 'FAIL'}  {step['detail']}")
    lines.append("")
    lines.append(f"{'Path':<40} {'Result':<6} Detail")
    lines.append(f"{'-' * 40} {'-' * 6} {'-' * 24}")
    if not report.get("candidates"):
        lines.append(f"{'(none)':<40} {'PASS':<6} nothing to prune")
    for item in report.get("candidates") or []:
        result = "PASS" if report.get("dry_run") else "PASS"
        action = "would delete" if report.get("dry_run") else "deleted"
        lines.append(f"{item['path'][-40:]:<40} {result:<6} {action}: {item['reason']}")
    lines.append("")
    mode = "dry-run" if report.get("dry_run") else "applied"
    lines.append(f"Result  PASS  {mode}  candidates={len(report.get('candidates') or [])}")
    lines.append(f"next: {report.get('next_command')}")
    return "\n".join(lines) + "\n"
