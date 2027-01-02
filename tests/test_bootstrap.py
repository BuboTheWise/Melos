"""Tests for melos bootstrap, pins.json, LIC-2 policy, and doctor integration."""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path

from melos.bootstrap import (
    bootstrap,
    load_pins,
    validate_pins,
    verify_checkpoints,
)
from melos.cli import main as cli_main
from melos.doctor import run_doctor
from melos.provenance import sha256_file


def _make_custom_pins(media_dir: Path) -> dict:
    """Create a synthetic pins dict whose SHA-256 matches real files on media_dir."""
    pins = copy.deepcopy(load_pins())
    ckpt_dir = media_dir / "checkpoints"
    for ckpt in pins["checkpoints"]:
        p = ckpt_dir / ckpt["filename"]
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(f"synthetic-checkpoint-{ckpt['id']}".encode("utf-8"))
        ckpt["sha256"] = sha256_file(p)
    return pins


def test_tracked_pins_pass_lic2_and_schema() -> None:
    pins = load_pins()
    assert validate_pins(pins) == []

    # Mutate with a banned Meta/Demucs model and confirm fail-closed
    bad = copy.deepcopy(pins)
    bad["checkpoints"][2]["model_id"] = "facebook/htdemucs"
    errs = validate_pins(bad)
    assert any("LIC-2" in e for e in errs)

    bad_google = copy.deepcopy(pins)
    bad_google["checkpoints"][0]["model_id"] = "google/musiclm"
    errs_g = validate_pins(bad_google)
    assert any("LIC-2" in e for e in errs_g)


def test_tracked_pins_carry_real_commits_and_files_list() -> None:
    """ENG-1: pins.json mirrors docs/specs/engine-pins.json — real commits + files list."""
    manifest = json.loads(
        (Path(__file__).resolve().parents[1] / "docs" / "specs" / "engine-pins.json").read_text()
    )
    pins = load_pins()
    assert pins["engine"]["repo"] == "https://github.com/ACE-Music/ACE-Step-1.5.git"
    assert pins["engine"]["commit"] == manifest["engines"]["ace-step-1.5"]["commit"]
    assert pins["engine"]["commit"] == "2e59c9d00d62c86ddb3d3b779203a20663f001f7"
    assert pins["vulkan_engine"]["repo"] == manifest["engines"]["acestep.cpp"]["repo"]
    assert pins["vulkan_engine"]["commit"] == manifest["engines"]["acestep.cpp"]["commit"]
    assert pins["vulkan_engine"]["commit"] == "dea01b490beb0a58dfd6d4b8d37bfb8392236176"
    assert (
        pins["vulkan_engine"]["submodules"]["ggml"]
        == manifest["engines"]["acestep.cpp"]["submodules"]["ggml"]
    )
    assert pins["vulkan_engine"]["submodules"]["ggml"] == "9b044a1dabb929ba14444fab3fdff5ddebe067ee"
    assert "cpp_engine" not in pins
    assert pins["files"] == manifest["files"]
    assert len(pins["files"]) == 35
    by_path = {entry["path"]: entry["sha256"] for entry in manifest["files"]}
    for ckpt in pins["checkpoints"]:
        assert ckpt["sha256"] == by_path[ckpt["filename"]]
        assert ckpt["sha256"] != "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    assert "HSA_OVERRIDE_GFX_VERSION" not in pins["torch_backends"]["rocm"].get("env", {})
    assert validate_pins(pins) == []


def test_validate_pins_rejects_empty_file_sha256() -> None:
    """ENG-1: a pin whose sha256 is the empty-file SHA-256 fails closed."""
    from melos.bootstrap import EMPTY_FILE_SHA256

    assert EMPTY_FILE_SHA256 == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"

    bad_ckpt = copy.deepcopy(load_pins())
    bad_ckpt["checkpoints"][0]["sha256"] = EMPTY_FILE_SHA256
    errs = validate_pins(bad_ckpt)
    assert any("checkpoints[0]" in e and "empty-file" in e for e in errs)

    bad_file = copy.deepcopy(load_pins())
    bad_file["files"][0]["sha256"] = EMPTY_FILE_SHA256
    errs_f = validate_pins(bad_file)
    assert any("files[0]" in e and "empty-file" in e for e in errs_f)


def test_validate_pins_rejects_files_list_drift() -> None:
    """ENG-1: validate_pins fails if files differs from the manifest."""
    drifted = copy.deepcopy(load_pins())
    drifted["files"][0]["bytes"] = int(drifted["files"][0]["bytes"]) + 1
    errs = validate_pins(drifted)
    assert any("pins.files differs from docs/specs/engine-pins.json" in e for e in errs)


def test_verify_checkpoints_pass_and_fail_closed(tmp_path: Path) -> None:
    media = tmp_path / "media"
    pins = _make_custom_pins(media)

    install = tmp_path / "install"
    res = bootstrap("cpu", install, from_media=media, pins=pins)
    assert res["ok"] is True
    assert res["offline_ready"] is True
    assert len(res["verification"]["verified"]) == len(pins["checkpoints"])

    # Idempotent second run skips already-verified files
    res2 = bootstrap("cpu", install, from_media=media, pins=pins)
    assert res2["ok"] is True
    assert res2["media_sync"]["copied"] == []
    assert len(res2["media_sync"]["skipped_existing"]) == len(pins["checkpoints"])

    # Corrupt one checkpoint and confirm fail-closed mismatch detection
    target = install / "checkpoints" / pins["checkpoints"][0]["filename"]
    target.write_bytes(b"corrupted-bytes")
    vrep = verify_checkpoints(install, pins)
    assert vrep["ok"] is False
    assert len(vrep["mismatched"]) == 1
    assert vrep["mismatched"][0]["id"] == pins["checkpoints"][0]["id"]


def test_from_media_rejects_corrupted_source_file(tmp_path: Path) -> None:
    media = tmp_path / "media"
    pins = _make_custom_pins(media)
    # Tamper with file on media before bootstrap
    bad_file = media / "checkpoints" / pins["checkpoints"][0]["filename"]
    bad_file.write_bytes(b"tampered-on-usb")

    install = tmp_path / "install"
    res = bootstrap("rocm", install, from_media=media, pins=pins)
    assert res["ok"] is False
    assert len(res["media_sync"]["rejected"]) == 1
    # Ensure tampered file was never copied into install_dir
    assert not (install / "checkpoints" / pins["checkpoints"][0]["filename"]).exists()


def test_cli_bootstrap_dry_run_and_xpu_no_home_paths(tmp_path: Path, capsys) -> None:
    for flag, expected_backend in (("--cpu", "cpu"), ("--xpu", "xpu"), ("--cuda", "cuda"), ("--rocm", "rocm")):
        rc = cli_main(["bootstrap", flag, "--dry-run", "--json"])
        assert rc == 0
        raw = capsys.readouterr().out
        data = json.loads(raw)
        # Report fields stay OPSEC-clean; fish-ready command fields may contain absolute paths.
        scrubbed = {
            k: v
            for k, v in data.items()
            if k not in {"human_command", "next_command", "detach_command", "reattach_command", "cwd"}
        }
        scrubbed_raw = json.dumps(scrubbed)
        assert not re.search(r"/home/[a-zA-Z0-9._-]+", scrubbed_raw)
        assert not re.search(r"/Users/[a-zA-Z0-9._-]+", scrubbed_raw)
        assert data["ok"] is True
        assert data["dry_run"] is True
        assert data["backend"] == expected_backend
        assert data["engine"]["name"] == "ace-step-1.5"
        assert data["offline_ready_env"]["HF_HUB_OFFLINE"] == "1"

    # doctor reports engine_pin cleanly
    doc = run_doctor(install_dir=tmp_path / "nonexistent")
    assert doc["ok"] is True
    assert doc["engine_pin"]["engine_name"] == "ace-step-1.5"
    assert doc["engine_pin"]["pins_policy_ok"] is True
    assert doc["engine_pin"]["checkpoints_ok"] is False
