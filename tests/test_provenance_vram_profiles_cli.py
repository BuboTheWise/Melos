"""Tests for provenance, VRAM handoff, Sonic Profiles, and CLI studio verbs."""

from __future__ import annotations

import json
import socket
from pathlib import Path
from unittest.mock import patch

import numpy as np

from melos.audio_io import write_wav
from melos.cli import main as cli_main
from melos.profiles import export_sonic_profile, import_sonic_profile
from melos.provenance import build_manifest, hardware_fingerprint, verify_manifest, write_manifest
from melos.schema import JOB_SCHEMA
from melos.vram import unload_ollama_models


def test_provenance_build_verify_and_tamper_detection(tmp_path: Path) -> None:
    audio = tmp_path / "master.wav"
    audio.write_bytes(b"RIFF0000WAVEfake-audio-payload")
    qa_file = tmp_path / "qa.json"
    qa_file.write_text('{"status": "pass"}\n', encoding="utf-8")

    manifest = build_manifest(
        track="01-demo",
        render="v1",
        outputs=[audio],
        base_dir=tmp_path,
        qa_path=qa_file,
        qa_status="pass",
        seeds=[42],
        caption="warm acoustic guitar",
        lyrics="hello world",
    )
    assert manifest["watermark"] == "none"

    hw = hardware_fingerprint()
    hw_str = json.dumps(hw)
    assert socket.gethostname() not in hw_str

    mp = write_manifest(manifest, tmp_path / "manifest.json")
    ok_res = verify_manifest(mp, base_dir=tmp_path)
    assert ok_res["ok"] is True

    # Tamper 1 byte -> verify must fail
    audio.write_bytes(b"RIFF0000WAVEfake-audio-payloaX")
    bad_res = verify_manifest(mp, base_dir=tmp_path)
    assert bad_res["ok"] is False
    assert "master.wav" in bad_res["mismatched"]


def test_vram_ollama_unload_mock() -> None:
    calls: list[tuple[str, bytes | None]] = []

    class _FakeResp:
        def __init__(self, body: bytes) -> None:
            self._body = body

        def read(self) -> bytes:
            return self._body

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def _fake_urlopen(req, timeout=5.0):
        calls.append((req.full_url, req.data))
        if req.full_url.endswith("/api/ps"):
            return _FakeResp(json.dumps({"models": [{"name": "qwen3.5:9b"}]}).encode())
        return _FakeResp(b'{"done": true}')

    with patch("urllib.request.urlopen", side_effect=_fake_urlopen):
        res = unload_ollama_models(base_url="http://127.0.0.1:11434")

    assert res["reachable"] is True
    assert res["unloaded"] == ["qwen3.5:9b"]
    assert res["failed"] == []
    gen_call = [c for c in calls if c[0].endswith("/api/generate")][0]
    payload = json.loads(gen_call[1].decode())
    assert payload == {"model": "qwen3.5:9b", "keep_alive": 0}


def test_sonic_profile_export_and_import_roundtrip(tmp_path: Path) -> None:
    analysis = tmp_path / "analysis.json"
    analysis.write_text(
        json.dumps(
            {
                "beat_grid": {"bpm": 108.0},
                "baselines": {"median_f0_hz": 205.0, "grit_2k_6k_share": 0.027},
            }
        ),
        encoding="utf-8",
    )
    sp_path = tmp_path / "indie.sonic.json"
    exported = export_sonic_profile(
        name="indie-acoustic",
        caption_recipe="warm acoustic guitar, intimate studio vocals",
        analysis_path=analysis,
        out_path=sp_path,
    )
    assert exported["bpm"] == 108.0
    assert exported["qa"]["vocal_profile"] == "any"

    proj_dir = tmp_path / "new-project"
    imp = import_sonic_profile(sp_path, proj_dir)
    assert imp["imported_name"] == "indie-acoustic"
    loaded = json.loads((proj_dir / "profile.json").read_text(encoding="utf-8"))
    assert loaded["bpm"] == 108.0


def test_cli_verbs_smoke(tmp_path: Path, capsys) -> None:
    # doctor — smoke-level: the verb runs without crashing and emits parseable
    # JSON with the expected report shape. The exit code is provisioning-aware
    # (0 = ready, 1 = not provisioned, per the fail-closed doctor), and the
    # pass/fail logic itself is asserted separately in test_doctor.py, so this
    # smoke test stays environment-agnostic.
    rc = cli_main(["doctor", "--json"])
    assert rc in (0, 1)
    doc = json.loads(capsys.readouterr().out)
    assert isinstance(doc.get("checks"), list) and doc["checks"]
    assert "engine_pin" in doc
    assert isinstance(doc.get("ok"), bool)

    # validate + cover-sweep --dry-run
    job_path = tmp_path / "job.json"
    job_path.write_text(
        json.dumps(
            {
                "schema": JOB_SCHEMA,
                "job_id": "cli-001",
                "track": "01-cli-demo",
                "version": "v1",
                "mode": "cover",
                "caption": "warm acoustic guitar, steady drums",
                "parts": [{"id": "main", "lyrics": "hello world", "src_audio": "src.wav"}],
                "seeds": [1, 2],
                "variants": [{"id": "s085", "audio_cover_strength": 0.85}],
            }
        ),
        encoding="utf-8",
    )
    assert cli_main(["validate", str(job_path), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["ok"] is True

    assert cli_main(["cover-sweep", "--job", str(job_path), "--dry-run", "--json"]) == 0
    sweep = json.loads(capsys.readouterr().out)
    assert sweep["task_count"] == 2

    # analyze + profile export + profile import
    sr = 16000
    wav = tmp_path / "sample.wav"
    t = np.arange(sr * 2, dtype=np.float64) / sr
    write_wav(wav, (0.2 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32), sr)
    assert cli_main(["analyze", str(wav), "--out-dir", str(tmp_path), "--json"]) == 0
    _ = json.loads(capsys.readouterr().out)
    assert (tmp_path / "analysis.json").exists()

    sp_out = tmp_path / "shared.sonic.json"
    assert (
        cli_main(
            [
                "profile",
                "export",
                "--name",
                "studio-folk",
                "--caption",
                "warm studio acoustic guitar",
                "--analysis",
                str(tmp_path / "analysis.json"),
                "--out",
                str(sp_out),
                "--json",
            ]
        )
        == 0
    )
    _ = json.loads(capsys.readouterr().out)
    assert sp_out.exists()


def test_sonic_profile_zip_bundle_roundtrip_tamper_and_opsec(tmp_path, capsys) -> None:
    """Issue #7: .melos-profile.zip export/import, SHA-256 tamper rejection, and OPSEC checks."""
    import zipfile
    import pytest
    from melos.profiles import export_sonic_profile_bundle, import_sonic_profile_bundle

    sr = 16000
    t = np.arange(sr * 2, dtype=np.float64) / sr
    ref_wav = tmp_path / "ref_slice.wav"
    write_wav(ref_wav, (0.15 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32), sr)

    intent_tpl = tmp_path / "intent.md"
    intent_tpl.write_text("# Lyric Intent\n\n## Core Thesis\n\nWarm acoustic storytelling.\n", encoding="utf-8")

    bundle = tmp_path / "warm-folk.melos-profile.zip"
    res = export_sonic_profile_bundle(
        name="warm-folk",
        caption_recipe="warm studio acoustic guitar, intimate alto vocal",
        bundle_path=bundle,
        license_spdx="CC0-1.0",
        reference_slice_path=ref_wav,
        intent_template_path=intent_tpl,
    )
    assert bundle.exists()
    assert res["reference_slice"]["license"] == "CC0-1.0"
    assert len(res["reference_slice"]["sha256"]) == 64

    # Round-trip import via CLI (--dest-dir)
    dest = tmp_path / "imported_project"
    assert cli_main(["profile", "import", str(bundle), "--dest-dir", str(dest), "--json"]) == 0
    imp = json.loads(capsys.readouterr().out)
    assert imp["ok"] is True
    assert (dest / "profile.json").exists()
    assert (dest / "ref_slice.wav").exists()
    assert (dest / "intent-template.md").exists()

    # Tampered reference slice must be rejected by SHA-256 check
    tampered = tmp_path / "tampered.melos-profile.zip"
    with zipfile.ZipFile(bundle, "r") as zin, zipfile.ZipFile(tampered, "w") as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename == "ref_slice.wav":
                data = data[:-4] + b"XXXX"
            zout.writestr(item, data)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        import_sonic_profile_bundle(tampered, tmp_path / "bad_dest")

    # OPSEC violation (home path / private IP) must be rejected at export
    with pytest.raises(ValueError, match="OPSEC"):
        export_sonic_profile_bundle(
            name="leaked",
            caption_recipe="warm guitar recorded at " + "/" + "home/" + "alice/studio",
            bundle_path=tmp_path / "leaked.melos-profile.zip",
        )
    with pytest.raises(ValueError, match="OPSEC"):
        export_sonic_profile_bundle(
            name="leaked-ip",
            caption_recipe="warm guitar from " + "192" + ".168.1.50",
            bundle_path=tmp_path / "leaked2.melos-profile.zip",
        )
