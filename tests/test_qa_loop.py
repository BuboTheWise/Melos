"""Tests for the closed-loop QA engine, vocal naturalness gate, and pitch-shift guardrail."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from melos.audio_io import read_wav, write_wav
from melos.cli import main
from melos.engine import EngineRequest, EngineResult
from melos.naturalness import check_vocal_naturalness
from melos.orchestrator import run_qa_loop
from melos.pitch_guard import PitchShiftGuardrailError, dsp_pitch_shift
from melos.qa import evaluate_audio
from melos.runner import linear_master
from melos.schema import validate_job
from melos.splice import guard_splice_pitch_shift

SR = 16000


def _reson(x: np.ndarray, sr: int, f: float, bw: float) -> np.ndarray:
    r = np.exp(-np.pi * bw / sr)
    th = 2 * np.pi * f / sr
    a1, a2 = 2 * r * np.cos(th), -(r * r)
    y = np.zeros_like(x)
    y1 = y2 = 0.0
    for n in range(len(x)):
        y[n] = x[n] + a1 * y1 + a2 * y2
        y2, y1 = y1, y[n]
    return y


def _voice(f0: float, formants: list[tuple[float, float]], dur: float = 4.0, sr: int = SR) -> np.ndarray:
    n = int(sr * dur)
    src = np.zeros(n)
    t = 0.0
    while t < n:
        src[int(t)] = 1.0
        f = f0 * (1 + 0.02 * np.sin(2 * np.pi * 5.5 * t / sr))
        t += sr / f
    y = src
    for f, bw in formants:
        y = _reson(y, sr, f, bw)
    y = np.append(y[0], np.diff(y))
    return (y / np.max(np.abs(y)) * 0.4).astype(np.float32)


LOW = [(500, 80), (1500, 100), (2500, 150)]
ALTO = [(650, 90), (1700, 110), (2700, 160)]
HIGH = [(900, 100), (2400, 140), (3300, 180)]


def _job(caption: str = "warm acoustic guitar, steady drums") -> dict:
    return {
        "schema": "melos-job/1",
        "job_id": "loop-001",
        "track": "01-demo",
        "version": "v1",
        "mode": "text2music",
        "caption": caption,
        "parts": [{"id": "main", "lyrics": "hello brave world", "duration_s": 4.0}],
        "seeds": [11],
        "target_lufs": -16.0,
    }


class VoiceBackend:
    """Renders a synthetic voice chosen per call by a planner function."""

    def __init__(self, planner):
        self.planner = planner
        self.calls: list[EngineRequest] = []

    def render(self, request: EngineRequest) -> EngineResult:
        self.calls.append(request)
        kind = self.planner(len(self.calls), request)
        if kind == "piercing":
            sig = _voice(430.0, HIGH)
        elif kind == "elf":
            sig = _voice(210.0, HIGH)
        else:
            sig = _voice(210.0, ALTO)
        write_wav(request.out_wav, sig, SR)
        return EngineResult(out_wav=request.out_wav, engine_name="ace-step-1.5", engine_commit=None)


def _analyzer(words_by_call: list[list[str]]):
    state = {"n": 0}

    def analyze(audio: Path, work: Path) -> dict:
        idx = min(state["n"], len(words_by_call) - 1)
        state["n"] += 1
        words = [{"word": w, "start": float(i), "end": float(i) + 0.5} for i, w in enumerate(words_by_call[idx])]
        return {"vocal_stem": None, "words": words, "notes": []}

    return analyze


ALL_WORDS = ["hello", "brave", "world"]


def test_natural_low_voice_passes_and_elf_fails() -> None:
    assert check_vocal_naturalness(_voice(210.0, LOW), SR)["status"] == "pass"
    assert check_vocal_naturalness(_voice(220.0, ALTO), SR)["status"] == "pass"
    elf = check_vocal_naturalness(_voice(210.0, HIGH), SR)
    assert elf["status"] == "fail"
    assert elf["failure_codes"] == ["VOCAL_FORMANT_MISMATCH"]


def test_evaluate_audio_reports_formant_mismatch(tmp_path: Path) -> None:
    p = tmp_path / "elf.wav"
    write_wav(p, _voice(210.0, HIGH), SR)
    rep = evaluate_audio(p, qa_config={"lufs_tolerance": 100.0})
    assert rep["gates"]["vocal_naturalness"]["status"] == "fail"
    assert any(h.get("code") == "VOCAL_FORMANT_MISMATCH" for h in rep["hints"])
    assert rep["status"] == "fail"


def test_pitch_shift_guardrail_rejects_large_shift() -> None:
    x = _voice(210.0, LOW)
    with pytest.raises(PitchShiftGuardrailError, match="elf"):
        dsp_pitch_shift(x, SR, -12.0)
    with pytest.raises(PitchShiftGuardrailError):
        dsp_pitch_shift(x, SR, 2.5)
    out, verdict = dsp_pitch_shift(x, SR, -2.0)
    assert verdict["allowed"] and len(out) == len(x)
    _, verdict = dsp_pitch_shift(x, SR, -12.0, allow_unsafe=True)
    assert verdict["unsafe_override"] is True
    with pytest.raises(PitchShiftGuardrailError):
        guard_splice_pitch_shift(-7)
    with pytest.raises(PitchShiftGuardrailError):
        linear_master(x, SR, pitch_shift_semitones=-12)
    linear_master(x, SR, pitch_shift_semitones=-1)


def test_pitch_shift_cli_guardrail(tmp_path: Path) -> None:
    src = tmp_path / "in.wav"
    write_wav(src, _voice(210.0, LOW), SR)
    rc = main(["pitch-shift", str(src), "--semitones", "-12", "--out", str(tmp_path / "o.wav"), "--json"])
    assert rc == 2
    assert not (tmp_path / "o.wav").exists()
    rc = main(["pitch-shift", str(src), "--semitones", "-1", "--out", str(tmp_path / "o.wav"), "--json"])
    assert rc == 0


def test_schema_rejects_bad_guardrail_config() -> None:
    job = _job()
    job["qa"] = {"max_dsp_pitch_shift_semitones": -1}
    assert any("max_dsp_pitch_shift_semitones" in e for e in validate_job(job))
    job["qa"] = {"max_dsp_pitch_shift_semitones": 2.0, "must_contain": ["brave"]}
    assert validate_job(job) == []


def test_loop_retries_and_succeeds_on_attempt_2(tmp_path: Path) -> None:
    backend = VoiceBackend(lambda n, req: "piercing" if n == 1 else "natural")
    rep = run_qa_loop(
        _job(),
        out_dir=tmp_path,
        backend=backend,
        analyzer=_analyzer([ALL_WORDS]),
        must_contain=["brave"],
    )
    assert rep["ok"] is True, json.dumps(rep, default=str)[:2000]
    assert rep["attempts_used"] == 2
    assert "PIERCING_HIGH_OCTAVE" in rep["attempts"][0]["failure_codes"]
    assert "strengthen_low_register_caption" in rep["attempts"][1]["remediation_applied"]
    assert "low grounded chest-voice" in backend.calls[1].caption
    assert backend.calls[0].seed == 11 and backend.calls[1].seed == 12
    assert rep["shipped_file"] in {"release.mp3", "release.wav"}
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert [a["attempt"] for a in manifest["attempts"]] == [1, 2]
    assert manifest["attempts"][0]["status"] == "fail"
    assert manifest["attempts"][1]["status"] == "pass"
    findings = manifest["attempts"][0].get("qa_findings") or []
    assert findings
    assert any("fail above" in line or "fail below" in line for line in findings)
    loop_qa = json.loads((tmp_path / "attempt_01" / "loop_qa.json").read_text())
    assert loop_qa.get("qa_findings") == findings


def test_loop_missing_anchor_retries(tmp_path: Path) -> None:
    backend = VoiceBackend(lambda n, req: "natural")
    rep = run_qa_loop(
        _job(),
        out_dir=tmp_path,
        backend=backend,
        analyzer=_analyzer([["hello", "world"], ALL_WORDS]),
        must_contain=["brave"],
    )
    assert rep["ok"] is True
    assert "MISSING_REQUIRED_ANCHOR" in rep["attempts"][0]["failure_codes"]
    assert "raise_vocal_prominence" in rep["attempts"][1]["remediation_applied"]


def test_loop_elf_take_is_rejected_and_rerendered(tmp_path: Path) -> None:
    backend = VoiceBackend(lambda n, req: "elf" if n == 1 else "natural")
    rep = run_qa_loop(_job(), out_dir=tmp_path, backend=backend, analyzer=_analyzer([ALL_WORDS]))
    assert rep["ok"] is True
    assert rep["attempts"][0]["failure_codes"][0] == "VOCAL_FORMANT_MISMATCH"
    assert "forbid_large_dsp_pitch_shift" in rep["attempts"][1]["remediation_applied"]


def test_loop_all_attempts_fail_refuses_to_ship(tmp_path: Path) -> None:
    backend = VoiceBackend(lambda n, req: "elf")
    rep = run_qa_loop(_job(), out_dir=tmp_path, backend=backend, analyzer=_analyzer([ALL_WORDS]), max_attempts=3)
    assert rep["ok"] is False
    assert rep["exit_code"] == 3
    assert rep["attempts_used"] == 3
    assert rep["shipped_file"] is None
    assert not list(tmp_path.glob("release.*"))
    assert not list(tmp_path.glob("best_effort.*"))
    assert rep["next_actions"][0]["code"] == "VOCAL_FORMANT_MISMATCH"
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert len(manifest["attempts"]) == 3
    assert all(a["status"] == "fail" for a in manifest["attempts"])


def test_loop_best_effort_only_when_requested(tmp_path: Path) -> None:
    backend = VoiceBackend(lambda n, req: "piercing")
    rep = run_qa_loop(
        _job(),
        out_dir=tmp_path,
        backend=backend,
        analyzer=_analyzer([ALL_WORDS]),
        max_attempts=2,
        allow_best_effort=True,
    )
    assert rep["ok"] is False
    assert rep["ship_kind"] == "best_effort"
    assert not list(tmp_path.glob("release.*"))


def test_produce_cli_exit_codes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    job_path = tmp_path / "job.json"
    job_path.write_text(json.dumps(_job()))
    import melos.qa_loop as ql

    backend = VoiceBackend(lambda n, req: "elf")
    orig = ql.run_qa_loop

    def patched(*a, **k):
        k["backend"] = backend
        k["analyzer"] = _analyzer([ALL_WORDS])
        return orig(*a, **k)

    monkeypatch.setattr("melos.cli.run_qa_loop", patched)
    rc = main(["qa-loop", str(job_path), "--out-dir", str(tmp_path / "out"), "--max-attempts", "2", "--json"])
    assert rc == 3
    assert not list((tmp_path / "out").glob("release.*"))
