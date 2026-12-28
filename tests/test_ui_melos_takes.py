"""Take-preserving resume and re-roll for melos produce."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from melos.cli import main
from melos.qa_loop import run_qa_loop
from tests.test_qa_loop import ALL_WORDS, VoiceBackend, _analyzer, _job


def test_resume_passing_take_renders_nothing(tmp_path: Path) -> None:
    backend = VoiceBackend(lambda n, req: "natural")
    first = run_qa_loop(_job(), out_dir=tmp_path, backend=backend, analyzer=_analyzer([ALL_WORDS]))
    assert first["ok"] is True
    assert len(backend.calls) == 1
    shipped = tmp_path / str(first["shipped_file"])
    before = shipped.read_bytes()
    resume_backend = VoiceBackend(lambda n, req: "elf")
    report = run_qa_loop(
        _job(),
        out_dir=tmp_path,
        backend=resume_backend,
        analyzer=_analyzer([ALL_WORDS]),
        resume=True,
    )
    assert report["ok"] is True
    assert report["status"] == "pass"
    assert resume_backend.calls == []
    assert shipped.read_bytes() == before
    assert not (tmp_path / "history").exists()


def test_resume_after_interrupted_failure_keeps_finished_take(tmp_path: Path) -> None:
    fail_backend = VoiceBackend(lambda n, req: "elf")
    first = run_qa_loop(
        _job(),
        out_dir=tmp_path,
        backend=fail_backend,
        analyzer=_analyzer([ALL_WORDS]),
        max_attempts=1,
    )
    assert first["ok"] is False
    finished_master = (tmp_path / "attempt_01" / "master.wav").read_bytes()
    (tmp_path / "notes.txt").write_text("keep me", encoding="utf-8")
    # A finished failed loop has no remaining takes; resume must not overwrite attempt_01.
    idle_backend = VoiceBackend(lambda n, req: "natural")
    idle = run_qa_loop(
        _job(),
        out_dir=tmp_path,
        backend=idle_backend,
        analyzer=_analyzer([ALL_WORDS]),
        max_attempts=1,
        resume=True,
    )
    assert idle["ok"] is False
    assert idle_backend.calls == []
    assert (tmp_path / "attempt_01" / "master.wav").read_bytes() == finished_master
    assert not (tmp_path / "history").exists()
    assert (tmp_path / "notes.txt").read_text(encoding="utf-8") == "keep me"


def test_atomic_checkpoint_and_resume_remaining_takes(tmp_path: Path) -> None:
    class CrashOnSecond(VoiceBackend):
        def render(self, request):  # type: ignore[no-untyped-def]
            if len(self.calls) >= 1:
                raise KeyboardInterrupt
            return super().render(request)

    crash_backend = CrashOnSecond(lambda n, req: "elf")
    interrupted = False
    try:
        run_qa_loop(
            _job(),
            out_dir=tmp_path,
            backend=crash_backend,
            analyzer=_analyzer([ALL_WORDS]),
            max_attempts=3,
        )
    except KeyboardInterrupt:
        interrupted = True
    assert interrupted
    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["qa"]["status"] == "running"
    assert [a["attempt"] for a in manifest["attempts"]] == [1]
    assert manifest["attempts"][0]["status"] == "fail"
    first_master = (tmp_path / "attempt_01" / "master.wav").read_bytes()
    assert not (tmp_path / "manifest.json.tmp").exists()

    resume_backend = VoiceBackend(lambda n, req: "natural")
    report = run_qa_loop(
        _job(),
        out_dir=tmp_path,
        backend=resume_backend,
        analyzer=_analyzer([ALL_WORDS]),
        max_attempts=3,
        resume=True,
    )
    assert report["ok"] is True
    assert (tmp_path / "attempt_01" / "master.wav").read_bytes() == first_master
    assert len(resume_backend.calls) == 1
    assert resume_backend.calls[0].seed == 12
    final = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert final["qa"]["status"] == "pass"
    assert [a["attempt"] for a in final["attempts"]] == [1, 2]


def test_reroll_uses_new_seed_and_keeps_job_json(tmp_path: Path) -> None:
    job = _job()
    job_path = tmp_path / "job.json"
    job_path.write_text(json.dumps(job), encoding="utf-8")
    ref = tmp_path / "ref.wav"
    ref.write_bytes(b"ref")
    job["reference_audio"] = "ref.wav"
    job_path.write_text(json.dumps(job), encoding="utf-8")
    out = tmp_path / "out"
    backend = VoiceBackend(lambda n, req: "natural")
    first = run_qa_loop(job_path, out_dir=out, backend=backend, analyzer=_analyzer([ALL_WORDS]))
    assert first["ok"] is True
    original = job_path.read_text(encoding="utf-8")
    reroll_backend = VoiceBackend(lambda n, req: "natural")
    report = run_qa_loop(
        job_path,
        out_dir=out,
        backend=reroll_backend,
        analyzer=_analyzer([ALL_WORDS]),
        reroll=True,
    )
    assert report["ok"] is True
    assert reroll_backend.calls[0].seed == 11 + 9973
    assert job_path.read_text(encoding="utf-8") == original
    assert (out / "history" / "take_01" / "manifest.json").is_file()
    assert reroll_backend.calls[0].reference_audio is not None
    assert Path(reroll_backend.calls[0].reference_audio).is_file()


def test_resume_and_reroll_are_mutually_exclusive(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        run_qa_loop(_job(), out_dir=tmp_path, resume=True, reroll=True)
    job_path = tmp_path / "job.json"
    job_path.write_text(json.dumps(_job()), encoding="utf-8")
    with pytest.raises(SystemExit) as caught:
        main(["produce", str(job_path), "--resume", "--reroll", "--json"])
    assert caught.value.code == 2
