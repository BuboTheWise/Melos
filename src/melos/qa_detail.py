"""Plain-language QA metric and threshold lines for manifests and the TUI.

Readers tolerate missing fields so older manifests and loop reports still load.
This module never changes a gate threshold; it only describes the values that
were measured and the limits that were applied.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _as_float(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _fmt(value: Any, digits: int = 2) -> str:
    number = _as_float(value)
    if number is None:
        return str(value)
    if digits <= 1 and float(number).is_integer() and number >= 0:
        return str(int(number))
    return f"{number:.{digits}f}"


def _status(block: Any) -> str:
    if not isinstance(block, dict):
        return ""
    return str(block.get("status") or "").strip().lower()


def _failed(block: Any) -> bool:
    return _status(block) == "fail"


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return doc if isinstance(doc, dict) else None


def format_qa_findings(
    *,
    checks: dict[str, Any] | None = None,
    tier1: dict[str, Any] | None = None,
    failure_codes: list[Any] | None = None,
    errors: list[Any] | None = None,
    qa_findings: list[Any] | None = None,
) -> list[str]:
    """Return plain-language metric-versus-threshold lines for a failed take."""
    if isinstance(qa_findings, list):
        persisted = [str(item) for item in qa_findings if item]
        if persisted:
            return persisted

    checks = checks if isinstance(checks, dict) else {}
    gates = {}
    if isinstance(tier1, dict) and isinstance(tier1.get("gates"), dict):
        gates = tier1["gates"]

    findings: list[str] = []

    loud = checks.get("loudness") if isinstance(checks.get("loudness"), dict) else gates.get("loudness")
    if isinstance(loud, dict) and _failed(loud):
        lufs = loud.get("integrated_lufs")
        target = loud.get("target_lufs")
        tol = loud.get("tolerance_lufs")
        lufs_n = _as_float(lufs)
        target_n = _as_float(target)
        tol_n = _as_float(tol)
        lufs_fail = False
        if lufs_n is not None and target_n is not None and tol_n is not None:
            lufs_fail = abs(lufs_n - target_n) > tol_n
        elif lufs_n is not None and target_n is not None:
            lufs_fail = True
        if lufs_fail and lufs is not None and target is not None and tol is not None:
            findings.append(
                f"loudness {_fmt(lufs, 1)} LUFS (fail outside {_fmt(target, 1)} +/- {_fmt(tol, 1)})"
            )
        elif lufs_fail and lufs is not None and target is not None:
            findings.append(f"loudness {_fmt(lufs, 1)} LUFS (target {_fmt(target, 1)})")
        tp = loud.get("true_peak_dbtp")
        max_tp = loud.get("max_true_peak_dbtp")
        if tp is not None and max_tp is not None and _as_float(tp) is not None and _as_float(max_tp) is not None:
            if float(tp) > float(max_tp):
                findings.append(f"true peak {_fmt(tp, 1)} dBTP (fail above {_fmt(max_tp, 1)})")

    natural = checks.get("vocal_naturalness") if isinstance(checks.get("vocal_naturalness"), dict) else None
    nat_gate = gates.get("vocal_naturalness") if isinstance(gates.get("vocal_naturalness"), dict) else None
    nat = natural or nat_gate
    if isinstance(nat, dict) and (_failed(nat) or _failed(nat_gate) or (natural and _failed(natural))):
        share = nat.get("mismatch_share")
        limit = nat.get("max_mismatch_share")
        if limit is None and isinstance(nat_gate, dict):
            limit = nat_gate.get("max_mismatch_share")
        if share is not None and limit is not None:
            findings.append(
                f"formant mismatch share {_fmt(share, 2)} (fail above {_fmt(limit, 2)})"
            )
        elif share is not None:
            findings.append(f"formant mismatch share {_fmt(share, 2)}")

    register = checks.get("piercing_register") if isinstance(checks.get("piercing_register"), dict) else None
    if isinstance(register, dict) and _failed(register):
        share = register.get("above_share")
        limit = register.get("max_above_380")
        f0 = register.get("median_f0_hz")
        if share is not None and limit is not None:
            line = f"register share above 380 Hz {_fmt(share, 2)} (fail above {_fmt(limit, 2)})"
            if f0 is not None:
                line += f", median F0 {_fmt(f0, 1)} Hz"
            findings.append(line)
        elif share is not None:
            findings.append(f"register share above 380 Hz {_fmt(share, 2)}")

    lyrics = checks.get("lyrics") if isinstance(checks.get("lyrics"), dict) else gates.get("lyrics")
    if isinstance(lyrics, dict):
        if _status(lyrics) == "unavailable":
            findings.append("lyric recall unavailable (fail closed without a transcript)")
        elif _failed(lyrics) or (
            lyrics.get("coverage") is not None
            and lyrics.get("min_coverage") is not None
            and _as_float(lyrics.get("coverage")) is not None
            and _as_float(lyrics.get("min_coverage")) is not None
            and float(lyrics["coverage"]) < float(lyrics["min_coverage"])
        ):
            cov = lyrics.get("coverage")
            limit = lyrics.get("min_coverage")
            if cov is not None and limit is not None:
                findings.append(f"lyric recall {_fmt(cov, 2)} (fail below {_fmt(limit, 2)})")
            missing = lyrics.get("missing_target_words") or []
            words = []
            for item in missing:
                if isinstance(item, dict) and item.get("expected"):
                    words.append(str(item["expected"]))
                elif item:
                    words.append(str(item))
            if words:
                findings.append("missing required lyric words: " + ", ".join(words))

    voice = checks.get("voice_profile") if isinstance(checks.get("voice_profile"), dict) else gates.get("voice_profile")
    if isinstance(voice, dict) and _failed(voice):
        detail = voice.get("detail")
        findings.append(f"voice profile {detail}" if detail else "voice profile failed the configured qa.vocal_profile")

    tail = checks.get("trailing_silence") if isinstance(checks.get("trailing_silence"), dict) else None
    if isinstance(tail, dict) and _failed(tail):
        measured = tail.get("trailing_silence_s")
        limit = tail.get("max_trailing_silence_s")
        if measured is not None and limit is not None:
            findings.append(
                f"trailing silence {_fmt(measured, 2)}s (fail above {_fmt(limit, 2)}s)"
            )
        elif measured is not None:
            findings.append(f"trailing silence {_fmt(measured, 2)}s")

    clip = checks.get("clipping_or_seam") if isinstance(checks.get("clipping_or_seam"), dict) else None
    if isinstance(clip, dict) and _failed(clip):
        bits: list[str] = []
        share = clip.get("clipped_share")
        if share is not None:
            bits.append(f"clipped share {_fmt(share, 4)} (fail above 0.0005)")
        tp = clip.get("true_peak_dbtp")
        max_tp = None
        if isinstance(loud, dict):
            max_tp = loud.get("max_true_peak_dbtp")
        if tp is not None and max_tp is not None and _as_float(tp) is not None and float(tp) > float(max_tp):
            bits.append(f"true peak {_fmt(tp, 1)} dBTP (fail above {_fmt(max_tp, 1)})")
        if clip.get("seam"):
            jump = clip.get("max_jump_ratio")
            bits.append(
                f"splice seam jump ratio {_fmt(jump, 1)} (fail above 60x median step)"
                if jump is not None
                else "splice seam detected"
            )
        findings.append("clipping or seam: " + "; ".join(bits) if bits else "clipping or seam detected")

    phr = checks.get("phrasing_punch") if isinstance(checks.get("phrasing_punch"), dict) else gates.get("phrasing_punch")
    if isinstance(phr, dict) and _failed(phr):
        limits = phr.get("limits") if isinstance(phr.get("limits"), dict) else {}
        duty = phr.get("voiced_duty")
        duty_lim = limits.get("max_voiced_duty")
        if duty is not None and duty_lim is not None and float(duty) > float(duty_lim):
            findings.append(f"voiced duty {_fmt(duty, 2)} (fail above {_fmt(duty_lim, 2)})")
        phrase = phr.get("median_phrase_s")
        phrase_lim = limits.get("max_median_phrase_s")
        if phrase is not None and phrase_lim is not None and float(phrase) > float(phrase_lim):
            findings.append(f"median phrase {_fmt(phrase, 2)}s (fail above {_fmt(phrase_lim, 2)}s)")
        span = phr.get("median_within_phrase_semitones")
        span_lim = limits.get("max_within_phrase_semitones")
        if span is not None and span_lim is not None and float(span) > float(span_lim):
            findings.append(
                f"within-phrase pitch span {_fmt(span, 2)} st (fail above {_fmt(span_lim, 2)} st)"
            )
        ratio = phr.get("backing_percussive_ratio")
        ratio_lim = limits.get("min_backing_percussive_ratio")
        if ratio is not None and ratio_lim is not None and float(ratio) < float(ratio_lim):
            findings.append(
                f"backing percussive ratio {_fmt(ratio, 3)} (fail below {_fmt(ratio_lim, 3)})"
            )

    other_names = []
    if isinstance(checks.get("other_failed_gates"), list):
        other_names.extend(str(name) for name in checks["other_failed_gates"] if name)
    if isinstance(tier1, dict):
        for name in tier1.get("failed_gates") or []:
            if name not in other_names and name not in {
                "vocal_naturalness",
                "voice_profile",
                "loudness",
                "phrasing_punch",
                "lyrics",
            }:
                other_names.append(str(name))
    for name in other_names:
        gate = gates.get(name) if isinstance(gates.get(name), dict) else checks.get(name)
        if not isinstance(gate, dict):
            findings.append(f"{name} failed")
            continue
        findings.extend(_format_other_gate(name, gate))

    if errors:
        for err in errors:
            if err:
                findings.append(f"render failed: {err}")

    if not findings and failure_codes:
        findings.extend(str(code) for code in failure_codes if code)
    return findings


def _format_other_gate(name: str, gate: dict[str, Any]) -> list[str]:
    if name == "north_star_similarity":
        sim = gate.get("similarity")
        limit = gate.get("min_similarity")
        if sim is not None and limit is not None:
            return [f"north-star similarity {_fmt(sim, 2)} (fail below {_fmt(limit, 2)})"]
    if name == "backing_grit":
        rel = gate.get("rel_change")
        limit = gate.get("max_rel_drop")
        if rel is not None and limit is not None:
            return [f"backing grit change {_fmt(rel, 2)} (fail below -{_fmt(limit, 2)})"]
        if rel is not None:
            return [f"backing grit change {_fmt(rel, 2)}"]
    if name == "register":
        detail = gate.get("detail")
        if detail:
            return [f"register {detail}"]
    if name == "edit_integrity":
        corr = gate.get("outside_correlation")
        limit = gate.get("min_corr")
        if corr is not None and limit is not None:
            return [f"edit integrity correlation {_fmt(corr, 3)} (fail below {_fmt(limit, 2)})"]
    if name == "lyrics":
        cov = gate.get("coverage")
        limit = gate.get("min_coverage")
        if cov is not None and limit is not None:
            return [f"lyric recall {_fmt(cov, 2)} (fail below {_fmt(limit, 2)})"]
    detail = gate.get("detail")
    if detail:
        return [f"{name}: {detail}"]
    return [f"{name} failed"]


def findings_from_report(report: dict[str, Any] | None) -> list[str]:
    if not isinstance(report, dict):
        return []
    return format_qa_findings(
        checks=report.get("checks") if isinstance(report.get("checks"), dict) else None,
        tier1=report.get("tier1") if isinstance(report.get("tier1"), dict) else None,
        failure_codes=report.get("failure_codes") if isinstance(report.get("failure_codes"), list) else None,
        errors=report.get("errors") if isinstance(report.get("errors"), list) else None,
        qa_findings=report.get("qa_findings") if isinstance(report.get("qa_findings"), list) else None,
    )


def findings_from_attempt(
    record: dict[str, Any] | None,
    *,
    out_dir: str | Path | None = None,
    attempt: int | None = None,
) -> list[str]:
    """Load findings from a manifest attempt, falling back to loop_qa.json."""
    record = record if isinstance(record, dict) else {}
    persisted = record.get("qa_findings")
    if isinstance(persisted, list) and persisted:
        return [str(item) for item in persisted if item]

    report = None
    number = attempt if isinstance(attempt, int) else record.get("attempt")
    try:
        number_i = int(number) if number is not None else None
    except (TypeError, ValueError):
        number_i = None
    if out_dir and isinstance(number_i, int):
        report = _read_json(Path(out_dir) / f"attempt_{number_i:02d}" / "loop_qa.json")

    findings = format_qa_findings(
        checks=record.get("checks") if isinstance(record.get("checks"), dict) else (
            report.get("checks") if isinstance(report, dict) else None
        ),
        tier1=(report.get("tier1") if isinstance(report, dict) else None),
        failure_codes=record.get("failure_codes") if isinstance(record.get("failure_codes"), list) else (
            report.get("failure_codes") if isinstance(report, dict) else None
        ),
        errors=record.get("errors") if isinstance(record.get("errors"), list) else None,
        qa_findings=report.get("qa_findings") if isinstance(report, dict) else None,
    )
    return findings
