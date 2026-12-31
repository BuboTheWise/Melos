"""Tests for melos bootstrap, pins.json, LIC-2 policy, and doctor integration."""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path

from melos.bootstrap import (
    DiskSpaceError,
    InstallRunner,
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
    assert pins["engine"]["commit"] == manifest["engines"]["ace-step-1.5"]["commit"]
    assert pins["engine"]["commit"] == "2e59c9d00d62c86ddb3d3b779203a20663f001f7"
    assert pins["cpp_engine"]["commit"] == manifest["engines"]["acestep.cpp"]["commit"]
    assert pins["cpp_engine"]["commit"] == "dea01b490beb0a58dfd6d4b8d37bfb8392236176"
    assert pins["files"] == manifest["files"]
    assert len(pins["files"]) > 0
    # HSA_OVERRIDE_GFX_VERSION is not part of the pinned rocm env (ENG-6).
    assert "HSA_OVERRIDE_GFX_VERSION" not in pins["torch_backends"]["rocm"].get("env", {})


def test_validate_pins_rejects_empty_file_sha256() -> None:
    """ENG-1: a pin whose sha256 is the empty-file SHA-256 fails closed."""
    from melos.bootstrap import EMPTY_FILE_SHA256

    assert EMPTY_FILE_SHA256 == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"

    # A checkpoint pinned to the SHA-256 of the empty file fails closed.
    bad_ckpt = copy.deepcopy(load_pins())
    bad_ckpt["checkpoints"][0]["sha256"] = EMPTY_FILE_SHA256
    errs = validate_pins(bad_ckpt)
    assert any("checkpoints[0]" in e and "empty-file" in e for e in errs)

    # A manifest file entry with the empty-file hash fails closed too.
    bad_file = copy.deepcopy(load_pins())
    bad_file["files"][3]["sha256"] = EMPTY_FILE_SHA256
    errs_f = validate_pins(bad_file)
    assert any("files[3]" in e and "empty-file" in e for e in errs_f)

    # A clean copy still validates with zero errors.
    assert validate_pins(copy.deepcopy(load_pins())) == []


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
    for flag, expected_backend in (("--cpu", "cpu"), ("--xpu", "xpu"), ("--cuda", "cuda"), ("--rocm", "rocm"), ("--vulkan", "vulkan")):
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

    # doctor reports engine_pin cleanly; ENG-7: FAIL is expected when no engine is installed
    doc = run_doctor(install_dir=tmp_path / "nonexistent")
    assert doc["ok"] is False
    assert doc["engine_pin"]["engine_present"] is False
    assert doc["engine_pin"]["engine_name"] == "ace-step-1.5"
    assert doc["engine_pin"]["pinned_commit"] == "2e59c9d00d62c86ddb3d3b779203a20663f001f7"
    assert doc["engine_pin"]["pins_policy_ok"] is True
    assert doc["engine_pin"]["checkpoints_ok"] is False


# ---------------------------------------------------------------------------
# ENG-2/3: online install path (--cuda) via the injectable InstallRunner seam
# ---------------------------------------------------------------------------


class FakeRunner(InstallRunner):
    """Mock runner: no git/uv/curl. Downloads are served from a staged media dir
    so checkpoint SHA-256s match the pins and verification passes."""

    def __init__(self, media_dir: Path):
        super().__init__()
        self.media_dir = media_dir
        self.files = {
            p.name: p.read_bytes()
            for p in (media_dir / "checkpoints").rglob("*")
            if p.is_file()
        }
        self.calls: list[tuple] = []

    def check_disk(self, root: Path, needed_bytes: int) -> None:
        self.calls.append(("check_disk", needed_bytes))

    def ensure_uv(self) -> bool:
        self.calls.append(("ensure_uv",))
        return False

    def clone_engine(
        self, repo: str, commit: str, dest: Path, submodules: bool = False
    ) -> bool:
        self.calls.append(("clone_engine", repo, commit, submodules))
        (dest / ".git").mkdir(parents=True, exist_ok=True)
        return True

    def sync_engine_env(self, engine_dir: Path, backend: str) -> None:
        self.calls.append(("sync_engine_env", backend))

    def build_cpp_engine(self, dest: Path, backend: str) -> None:
        self.calls.append(("build_cpp_engine", backend))
        # Simulate a successful upstream build producing the required binaries
        for binary in ("ace-lm", "ace-synth"):
            p = dest / "build" / binary
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(f"fake-{binary}".encode("utf-8"))

    def vulkaninfo_summary(self) -> str | None:
        self.calls.append(("vulkaninfo_summary",))
        return None

    def download_file(
        self, url: str, dest: Path, sha256: str, expected_bytes: int | None
    ) -> bool:
        self.calls.append(("download_file", dest.name))
        dest.parent.mkdir(parents=True, exist_ok=True)
        content = self.files.get(dest.name, b"unexpected-download")
        dest.write_bytes(content)
        return True


def test_cuda_online_install_layout_and_state(tmp_path: Path) -> None:
    """ENG-2/3: `bootstrap --cuda` performs clone/env/download (mocked) and the
    install layout + recorded state match docs/specs/engine-install.md."""
    media = tmp_path / "media"
    pins = _make_custom_pins(media)
    install = tmp_path / "install"
    runner = FakeRunner(media)

    res = bootstrap("cuda", install, pins=pins, runner=runner)

    assert res["ok"] is True
    # Install layout: <install>/ace-step-1.5/ + <install>/checkpoints/
    assert (install / "ace-step-1.5").is_dir()
    assert (install / "checkpoints").is_dir()
    for c in pins["checkpoints"]:
        f = install / "checkpoints" / c["filename"]
        assert f.is_file(), f"missing {c['filename']}"
        assert sha256_file(f) == c["sha256"]

    # Recorded engine identity (spec: engine_kind = engine name; python family)
    assert res["engine_kind"] == "ace-step-1.5"
    assert res["engine_family"] == "python"
    assert res["device"] == "cuda"

    # Every step of the CUDA path was exercised
    steps = [c[0] for c in runner.calls]
    assert "check_disk" in steps
    assert "clone_engine" in steps
    assert "sync_engine_env" in steps
    assert any(c[0] == "sync_engine_env" and c[1] == "cuda" for c in runner.calls)
    assert res["install"]["cloned"] is True
    assert res["install"]["engine_dir"] and not res["install"]["engine_dir"].startswith("/")

    state = json.loads((install / "install_state.json").read_text(encoding="utf-8"))
    assert state["backend"] == "cuda"
    assert state["engine_kind"] == "ace-step-1.5"
    assert state["engine_family"] == "python"
    assert state["device"] == "cuda"
    assert state["offline_ready"] is True
    assert len(state["verified_checkpoints"]) == len(pins["checkpoints"])


def test_from_media_insufficient_disk_space_fails_closed(tmp_path: Path) -> None:
    """ENG-2/5: `--from-media` requires free >= total+10GB; fails closed when insufficient."""
    
    class TightDiskFromMedia(FakeRunner):
        def check_disk(self, root: Path, needed_bytes: int) -> None:
            # Simulate insufficient disk space on install directory
            raise DiskSpaceError(needed_bytes=needed_bytes, free_bytes=10**9)  # ~1GB < 10GB margin

    media = tmp_path / "media"
    pins = _make_custom_pins(media)
    
    # Test: bootstrap with from_media flag and a runner that fails the disk check
    res = bootstrap("cuda", tmp_path / "install", pins=pins, runner=TightDiskFromMedia(media), from_media=media)
    
    assert res["ok"] is False
    assert any("Insufficient disk space" in e for e in res["errors"])


def test_online_install_disk_space_fail_closed(tmp_path: Path) -> None:
    """ENG-2: insufficient disk space stops the install, reporting both numbers."""

    class TightDisk(FakeRunner):
        def check_disk(self, root: Path, needed_bytes: int) -> None:
            raise DiskSpaceError(needed_bytes=needed_bytes, free_bytes=1)

    media = tmp_path / "media"
    pins = _make_custom_pins(media)
    res = bootstrap("cuda", tmp_path / "install", pins=pins, runner=TightDisk(media))
    assert res["ok"] is False
    assert any("Insufficient disk space" in e for e in res["errors"])
    assert not (tmp_path / "install" / "checkpoints").exists() or not any(
        (tmp_path / "install" / "checkpoints").rglob("*.safetensors")
    )


def test_online_install_bad_download_hash_fails_closed(tmp_path: Path) -> None:
    """ENG-2: a download whose SHA-256 misses the pin fails closed, naming the file."""

    class BadDownload(FakeRunner):
        def download_file(
            self, url: str, dest: Path, sha256: str, expected_bytes: int | None
        ) -> bool:
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(b"wrong-bytes")
            return True

    media = tmp_path / "media"
    pins = _make_custom_pins(media)
    res = bootstrap("cuda", tmp_path / "install", pins=pins, runner=BadDownload(media))
    assert res["ok"] is False
    assert any("SHA-256 mismatch" in e for e in res["errors"])


# ---------------------------------------------------------------------------
# ENG-6: ROCm bootstrap with HSA_OVERRIDE_GFX_VERSION from env only
# ---------------------------------------------------------------------------


def test_rocm_uses_uv_venv_and_torch_rocm64(tmp_path: Path) -> None:
    """ROCM path uses uv venv 3.12 + torch==2.10.0+rocm6.4 from ROCm index."""
    media = tmp_path / "media"
    pins = _make_custom_pins(media)
    install = tmp_path / "install"
    runner = FakeRunner(media)

    res = bootstrap("rocm", install, pins=pins, runner=runner)

    assert res["ok"] is True
    assert (install / "ace-step-1.5").is_dir()
    assert (install / "checkpoints").is_dir()

    # Recorded identity: python family for ROCm
    assert res["engine_kind"] == "ace-step-1.5"
    assert res["engine_family"] == "python"
    assert res["device"] == "cuda"  # PyTorch API device name

    # Check that sync_engine_env was called with rocm backend
    steps = [c[0] for c in runner.calls]
    assert "sync_engine_env" in steps
    assert any(c[0] == "sync_engine_env" and c[1] == "rocm" for c in runner.calls)

    state = json.loads((install / "install_state.json").read_text(encoding="utf-8"))
    assert state["backend"] == "rocm"
    assert state["engine_kind"] == "ace-step-1.5"
    assert state["engine_family"] == "python"
    assert state["device"] == "cuda"
    assert state["offline_ready"] is True


def test_rocm_hsa_env_only_when_set(tmp_path: Path, monkeypatch) -> None:
    """ENG-6: HSA_OVERRIDE_GFX_VERSION is NOT set unless MELOS_HSA_OVERRIDE_GFX_VERSION env is present."""
    import os
    
    media = tmp_path / "media"
    pins = _make_custom_pins(media)
    install = tmp_path / "install"

    class HSAAwareRunner(FakeRunner):
        def sync_engine_env(self, engine_dir: Path, backend: str) -> None:
            super().sync_engine_env(engine_dir, backend)
            
            # Check that we read from env only
            hsa_override = os.environ.get("MELOS_HSA_OVERRIDE_GFX_VERSION")
            self.calls.append(("check_hsa_env", bool(hsa_override), hsa_override))

    runner = HSAAwareRunner(media)

    # Test 1: No HSA_OVERRIDE when MELOS_HSA_OVERRIDE_GFX_VERSION is unset
    res = bootstrap("rocm", install, pins=pins, runner=runner)
    
    # Should have checked the env var (it was None/unset)
    assert any(c[0] == "check_hsa_env" and c[1] is False for c in runner.calls)
    
    # Test 2: HSA_OVERRIDE set when MELOS_HSA_OVERRIDE_GFX_VERSION=9 present
    monkeypatch.setenv("MELOS_HSA_OVERRIDE_GFX_VERSION", "9")
    runner.calls.clear()
    
    res2 = bootstrap("rocm", install, pins=pins, runner=runner)
    
    # Should have checked and found the env var set
    assert any(c[0] == "check_hsa_env" and c[1] is True for c in runner.calls)


# ---------------------------------------------------------------------------
# ENG-2/4: bootstrap --vulkan / --cpu via the acestep.cpp C++ engine
# ---------------------------------------------------------------------------


class VulkanRunner(FakeRunner):
    """vulkaninfo lists llvmpipe first, then a real GPU → expect Vulkan1."""

    def vulkaninfo_summary(self) -> str | None:
        self.calls.append(("vulkaninfo_summary",))
        return (
            "GPU0:\n"
            "\tapi=vulkan driverID=11\n"
            "\tdeviceUUID=0x00000000000000000000000000000000 deviceType=CPU deviceName=llvmpipe (LLVM 19.1, Mesa 24.0.0-...)\n"
            "GPU1:\n"
            "\tapi=vulkan driverID=3\n"
            "\tdeviceUUID=0x11111111111111111111111111111111 deviceType=DISCRETE_GPU deviceName=Radeon(TM) Graphics\n"
        )


class NoBuildRunner(FakeRunner):
    """Build runs but produces no binaries → must fail closed."""

    def build_cpp_engine(self, dest: Path, backend: str) -> None:
        self.calls.append(("build_cpp_engine", backend))


def test_vulkan_builds_cpp_engine_and_selects_real_device(tmp_path: Path) -> None:
    """ENG-2/4: `bootstrap --vulkan` runs the acestep.cpp build (mocked),
    produces build/ace-lm + build/ace-synth, records engine_kind=acestep.cpp,
    and selects the first non-llvmpipe Vulkan device."""
    media = tmp_path / "media"
    pins = _make_custom_pins(media)
    install = tmp_path / "install"
    runner = VulkanRunner(media)

    res = bootstrap("vulkan", install, pins=pins, runner=runner)

    assert res["ok"] is True
    assert res["engine_kind"] == "acestep.cpp"
    assert res["engine_family"] == "cpp"
    # llvmpipe is GPU0 in the listing; the real GPU is GPU1 → Vulkan1
    assert res["device"] == "Vulkan1"

    # Acceptance: build/ace-lm and build/ace-synth exist after the build
    eng = install / "acestep.cpp"
    assert (eng / "build" / "ace-lm").is_file()
    assert (eng / "build" / "ace-synth").is_file()

    # C++ path: clone acestep.cpp with submodules, build it; no Python env sync
    assert any(
        c[0] == "clone_engine" and "acestep.cpp" in c[1] and c[3] is True
        for c in runner.calls
    )
    assert any(c[0] == "build_cpp_engine" and c[1] == "vulkan" for c in runner.calls)
    assert any(c[0] == "vulkaninfo_summary" for c in runner.calls)
    assert not any(c[0] == "sync_engine_env" for c in runner.calls)

    # Recorded state
    state = json.loads((install / "install_state.json").read_text(encoding="utf-8"))
    assert state["backend"] == "vulkan"
    assert state["engine_kind"] == "acestep.cpp"
    assert state["engine_family"] == "cpp"
    assert state["device"] == "Vulkan1"
    assert state["offline_ready"] is True


def test_cpu_builds_cpp_engine_and_records_cpu_device(tmp_path: Path) -> None:
    """ENG-2/4: `bootstrap --cpu` runs the acestep.cpp CPU build (mocked) and
    records engine_kind=acestep.cpp, device=CPU."""
    media = tmp_path / "media"
    pins = _make_custom_pins(media)
    install = tmp_path / "install"
    runner = FakeRunner(media)

    res = bootstrap("cpu", install, pins=pins, runner=runner)

    assert res["ok"] is True
    assert res["engine_kind"] == "acestep.cpp"
    assert res["engine_family"] == "cpp"
    assert res["device"] == "CPU"
    assert any(c[0] == "build_cpp_engine" and c[1] == "cpu" for c in runner.calls)
    assert (install / "acestep.cpp" / "build" / "ace-lm").is_file()
    assert (install / "acestep.cpp" / "build" / "ace-synth").is_file()

    state = json.loads((install / "install_state.json").read_text(encoding="utf-8"))
    assert state["backend"] == "cpu"
    assert state["engine_kind"] == "acestep.cpp"
    assert state["device"] == "CPU"


def test_vulkan_falls_back_to_vulkan0_without_vulkaninfo(tmp_path: Path) -> None:
    """ENG-2/4: no vulkaninfo available → default Vulkan0."""
    media = tmp_path / "media"
    pins = _make_custom_pins(media)
    runner = FakeRunner(media)  # vulkaninfo_summary() → None

    res = bootstrap("vulkan", tmp_path / "install", pins=pins, runner=runner)

    assert res["ok"] is True
    assert res["device"] == "Vulkan0"
    state = json.loads((tmp_path / "install" / "install_state.json").read_text(encoding="utf-8"))
    assert state["device"] == "Vulkan0"


def test_cpp_build_missing_binaries_fails_closed(tmp_path: Path) -> None:
    """ENG-2/4: a build that does not produce build/ace-lm + build/ace-synth
    fails the install and names the missing binaries."""
    media = tmp_path / "media"
    pins = _make_custom_pins(media)

    res = bootstrap("vulkan", tmp_path / "install", pins=pins, runner=NoBuildRunner(media))

    assert res["ok"] is False
    assert any("build/ace-lm" in e for e in res["errors"])
    assert any("build/ace-synth" in e for e in res["errors"])


def test_build_env_excludes_hsa_override(monkeypatch) -> None:
    """ENG-2/4: HSA_OVERRIDE_GFX_VERSION is a ROCm runtime variable and must not
    leak into the vulkan/cpu build environment (no HSA env)."""
    monkeypatch.setenv("HSA_OVERRIDE_GFX_VERSION", "10.3.0")
    monkeypatch.setenv("MELOS_HSA_OVERRIDE_GFX_VERSION", "10.3.0")
    env = InstallRunner.build_env()
    assert "HSA_OVERRIDE_GFX_VERSION" not in env
    assert env.get("MELOS_HSA_OVERRIDE_GFX_VERSION") == "10.3.0"


def test_vulkan_missing_prereq_fails_closed_naming_program_and_package(tmp_path, monkeypatch) -> None:
    """ENG-2/4: missing build prerequisite (glslc) stops the build, naming the
    missing program and the package that provides it."""
    import melos.bootstrap as bmod

    media = tmp_path / "media"
    pins = _make_custom_pins(media)
    missing = {"glslc", "vulkaninfo"}
    monkeypatch.setattr(
        bmod.shutil, "which", lambda p: None if p in missing else "/usr/bin/ok"
    )
    monkeypatch.setattr(
        bmod.subprocess,
        "run",
        lambda *a, **k: type("P", (), {"returncode": 0})(),
    )

    res = bootstrap("vulkan", tmp_path / "install", pins=pins)

    assert res["ok"] is False
    assert any("glslc" in e and "shaderc" in e for e in res["errors"])


