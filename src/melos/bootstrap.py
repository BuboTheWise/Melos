"""Idempotent local engine & checkpoint bootstrap (melos bootstrap).

Installs pinned ACE-Step 1.5 and non-Meta/Google QA models (LIC-2), verifies
every checkpoint against SHA-256 pins (failing closed on mismatch), supports
air-gapped installation from local media (e.g., PITHOS-MODELS USB partition),
and never writes hostnames, usernames, or absolute home paths into repo files
or JSON reports.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from melos.provenance import sha256_file
from melos.schema import check_model_policy

PINS_SCHEMA = "melos-pins/1"
VALID_BACKENDS = frozenset({"cuda", "rocm", "xpu", "cpu", "vulkan"})
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
COMMIT_RE = re.compile(r"^[0-9a-f]{7,40}$")
# SHA-256 of the empty file — a pin carrying it is a placeholder, not a hash.
EMPTY_FILE_SHA256 = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
DEFAULT_PINS_PATH = Path(__file__).resolve().parent / "pins.json"


def default_install_dir() -> Path:
    """Return the runtime install root (never written into any repo file)."""
    from melos.paths import install_dir

    return install_dir()


def sanitize_display_path(path: str | Path) -> str:
    """Replace any user home prefix with '~' so reports never leak usernames."""
    p = Path(path)
    try:
        rel = p.resolve().relative_to(Path.home().resolve())
        return f"~/{rel.as_posix()}"
    except Exception:
        s = p.as_posix()
        s = re.sub(r"/home/[^/]+", "~", s)
        s = re.sub(r"/Users/[^/]+", "~", s)
        return s


def load_pins(pins_path: str | Path | None = None) -> dict[str, Any]:
    """Load the tracked pins.json manifest."""
    p = Path(pins_path) if pins_path is not None else DEFAULT_PINS_PATH
    return json.loads(p.read_text(encoding="utf-8"))


def validate_pins(pins: dict[str, Any]) -> list[str]:
    """Validate pins.json structure, commit/hash formats, and LIC-2 policy.

    Rejects placeholder pins: a sha256 that is the SHA-256 of the empty file
    (`EMPTY_FILE_SHA256`) is never a real content hash and fails closed.
    """
    errors: list[str] = []
    if pins.get("schema") != PINS_SCHEMA:
        errors.append(f"pins.schema must be '{PINS_SCHEMA}'")

    engine = pins.get("engine")
    if not isinstance(engine, dict):
        errors.append("pins.engine must be an object")
    else:
        for field in ("name", "repo", "commit"):
            if not engine.get(field):
                errors.append(f"pins.engine.{field} is required")
        commit = str(engine.get("commit", ""))
        if commit and not COMMIT_RE.match(commit):
            errors.append(f"pins.engine.commit '{commit}' is not a valid hex SHA")
        for key in ("name", "repo"):
            pol = check_model_policy(str(engine.get(key, "")))
            if pol:
                errors.append(f"pins.engine.{key}: {pol}")

    cpp_engine = pins.get("cpp_engine")
    if not isinstance(cpp_engine, dict):
        errors.append("pins.cpp_engine must be an object")
    else:
        for field in ("name", "repo", "commit"):
            if not cpp_engine.get(field):
                errors.append(f"pins.cpp_engine.{field} is required")
        commit = str(cpp_engine.get("commit", ""))
        if commit and not COMMIT_RE.match(commit):
            errors.append(f"pins.cpp_engine.commit '{commit}' is not a valid hex SHA")
        for key in ("name", "repo"):
            pol = check_model_policy(str(cpp_engine.get(key, "")))
            if pol:
                errors.append(f"pins.cpp_engine.{key}: {pol}")

    backends = pins.get("torch_backends")
    if not isinstance(backends, dict):
        errors.append("pins.torch_backends must be an object")
    else:
        for b in VALID_BACKENDS:
            if b not in backends:
                errors.append(f"pins.torch_backends missing '{b}'")

    ckpts = pins.get("checkpoints")
    if not isinstance(ckpts, list) or not ckpts:
        errors.append("pins.checkpoints must be a non-empty list")
    else:
        seen_ids: set[str] = set()
        for i, c in enumerate(ckpts):
            cid = str(c.get("id", ""))
            if not cid:
                errors.append(f"checkpoints[{i}].id is required")
            elif cid in seen_ids:
                errors.append(f"duplicate checkpoint id '{cid}'")
            seen_ids.add(cid)

            for field in ("model_id", "filename", "sha256"):
                if not c.get(field):
                    errors.append(f"checkpoints[{i}].{field} is required")

            sha = str(c.get("sha256", ""))
            if sha and not SHA256_RE.match(sha):
                errors.append(f"checkpoints[{i}].sha256 is not a 64-char hex SHA-256")
            if sha == EMPTY_FILE_SHA256:
                errors.append(
                    f"checkpoints[{i}].sha256 is the empty-file SHA-256 placeholder, not a real hash"
                )

            for key in ("id", "model_id", "filename"):
                pol = check_model_policy(str(c.get(key, "")))
                if pol:
                    errors.append(f"checkpoints[{i}].{key}: {pol}")

    files = pins.get("files")
    if not isinstance(files, list) or not files:
        errors.append("pins.files must be a non-empty list")
    else:
        seen_paths: set[str] = set()
        for i, f in enumerate(files):
            path = str(f.get("path", ""))
            if not path:
                errors.append(f"files[{i}].path is required")
            elif path in seen_paths:
                errors.append(f"duplicate files[{i}].path '{path}'")
            seen_paths.add(path)

            sha = str(f.get("sha256", ""))
            if not SHA256_RE.match(sha):
                errors.append(f"files[{i}].sha256 is not a 64-char hex SHA-256")
            elif sha == EMPTY_FILE_SHA256:
                errors.append(
                    f"files[{i}].sha256 is the empty-file SHA-256 placeholder, not a real hash"
                )

            size = f.get("bytes")
            if not isinstance(size, int) or size <= 0:
                errors.append(f"files[{i}].bytes must be a positive integer")

    return errors


def verify_checkpoints(
    install_dir: str | Path,
    pins: dict[str, Any] | None = None,
    *,
    required_only: bool = False,
) -> dict[str, Any]:
    """Verify every pinned checkpoint under <install_dir>/checkpoints/ (fail-closed)."""
    pin_data = pins if pins is not None else load_pins()
    ckpt_root = Path(install_dir) / "checkpoints"

    verified: list[dict[str, str]] = []
    missing: list[dict[str, Any]] = []
    mismatched: list[dict[str, str]] = []

    for c in pin_data.get("checkpoints", []):
        if required_only and not c.get("required", False):
            continue
        rel = str(c["filename"])
        target = ckpt_root / rel
        if not target.exists():
            missing.append(
                {
                    "id": c["id"],
                    "filename": rel,
                    "required": bool(c.get("required", False)),
                }
            )
            continue
        actual = sha256_file(target)
        expected = str(c["sha256"])
        if actual != expected:
            mismatched.append(
                {
                    "id": c["id"],
                    "filename": rel,
                    "expected_sha256": expected,
                    "actual_sha256": actual,
                }
            )
        else:
            verified.append(
                {
                    "id": c["id"],
                    "filename": rel,
                    "sha256": actual,
                    "role": str(c.get("role", "")),
                }
            )

    missing_required = [m for m in missing if m["required"]]
    ok = len(mismatched) == 0 and len(missing_required) == 0
    return {
        "ok": ok,
        "verified": verified,
        "missing": missing,
        "mismatched": mismatched,
    }


def _find_media_file(media_root: Path, filename: str) -> Path | None:
    """Locate a checkpoint file inside local media (e.g. PITHOS-MODELS partition)."""
    candidates = [
        media_root / "checkpoints" / filename,
        media_root / "melos" / "checkpoints" / filename,
        media_root / filename,
        media_root / Path(filename).name,
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def _sync_from_media(
    media_root: Path,
    install_root: Path,
    pins: dict[str, Any],
) -> dict[str, Any]:
    """Copy pinned checkpoints from local media idempotently, failing closed on bad hashes."""
    copied: list[str] = []
    skipped_existing: list[str] = []
    not_on_media: list[str] = []
    rejected: list[dict[str, str]] = []

    ckpt_root = install_root / "checkpoints"
    ckpt_root.mkdir(parents=True, exist_ok=True)

    for c in pins.get("checkpoints", []):
        rel = str(c["filename"])
        expected = str(c["sha256"])
        dst = ckpt_root / rel

        # Idempotent skip if destination already matches pinned SHA-256
        if dst.is_file() and sha256_file(dst) == expected:
            skipped_existing.append(rel)
            continue

        src = _find_media_file(media_root, rel)
        if src is None:
            not_on_media.append(rel)
            continue

        # Verify source hash BEFORE installing (fail-closed)
        src_hash = sha256_file(src)
        if src_hash != expected:
            rejected.append(
                {
                    "id": c["id"],
                    "filename": rel,
                    "expected_sha256": expected,
                    "actual_sha256": src_hash,
                }
            )
            continue

        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        copied.append(rel)

    # Also copy optional offline engine checkout if present on media
    engine_copied = False
    for eng_cand in (media_root / "ace-step-1.5", media_root / "melos" / "ace-step-1.5"):
        if eng_cand.is_dir():
            eng_dst = install_root / "ace-step-1.5"
            if not eng_dst.exists():
                shutil.copytree(eng_cand, eng_dst)
                engine_copied = True
            break

    return {
        "copied": copied,
        "skipped_existing": skipped_existing,
        "not_on_media": not_on_media,
        "rejected": rejected,
        "engine_copied": engine_copied,
    }


# ---------------------------------------------------------------------------
# ENG-2: online install execution (clone → env → download), injected for tests
# ---------------------------------------------------------------------------

#: Backends that use the Python engine (``ace-step-1.5``) + a ``uv``-managed venv.
#: The remaining valid backends (``vulkan``, ``cpu``) use the C++ engine
#: (``acestep.cpp``) — installed by ENG-4/5's runner, routed through the same seam.
PYTHON_ENGINE_BACKENDS = frozenset({"cuda", "rocm", "xpu"})

#: Before downloading, free space must cover the bytes still to fetch plus this
#: margin (spec §Install → Disk). 10 GiB.
DISK_MARGIN_BYTES = 10 * 1024 * 1024 * 1024

#: C++ engine build prerequisites per backend (spec §--vulkan/--cpu).
#: ``programs`` are checked on PATH; ``libraries`` map a shared-object name to
#: the package that provides it. ``packages`` are named in the failure message.
CPP_PREREQS: dict[str, dict[str, Any]] = {
    "vulkan": {
        "programs": ["git", "cmake", "make", "glslc"],
        "libraries": {"libvulkan.so.1": "vulkan-icd-loader"},
        "packages": ["shaderc", "vulkan-icd-loader", "vulkan-headers"],
    },
    "cpu": {
        "programs": ["git", "cmake", "make"],
        "libraries": {"libopenblas.so.0": "openblas"},
        "packages": ["openblas"],
    },
}


class InstallStepError(RuntimeError):
    """An install step (clone / env / download) failed validation or execution."""


class DiskSpaceError(InstallStepError):
    """Free space is below the bytes-to-fetch + margin requirement."""

    def __init__(self, needed_bytes: int, free_bytes: int):
        self.needed_bytes = needed_bytes
        self.free_bytes = free_bytes
        super().__init__(
            f"Insufficient disk space: need {needed_bytes} bytes "
            f"({needed_bytes / 2**30:.2f} GiB), free {free_bytes} bytes "
            f"({free_bytes / 2**30:.2f} GiB)"
        )


def engine_kind_for(backend: str) -> str:
    """``engine_kind`` for ``install_state.json`` (spec §Install layout)."""
    return "ace-step-1.5" if backend in PYTHON_ENGINE_BACKENDS else "acestep.cpp"


def engine_family_for(backend: str) -> str:
    """Runtime family: ``python`` (uv venv) vs ``cpp`` (CMake build)."""
    return "python" if backend in PYTHON_ENGINE_BACKENDS else "cpp"


def device_for(backend: str) -> str:
    """Recorded ``device``. ``cuda`` for both CUDA and ROCm (PyTorch API names);
    ``CPU``; ``Vulkan0`` placeholder for Vulkan until ENG-4/5 resolves the real
    device name via ``vulkaninfo``."""
    if backend in ("cuda", "rocm", "xpu"):
        return "cuda"
    if backend == "cpu":
        return "CPU"
    return "Vulkan0"


# ``vulkaninfo --summary`` lists one ``deviceName=...`` per GPU, e.g.
#   deviceName=llvmpipe (LLVM 19.1, Mesa 24.0.0-...)
#   deviceName=Radeon(TM) Graphics
_VULKAN_DEVICE_NAME_RE = re.compile(r"deviceName\s*=\s*(\S.*?)\s*$", re.MULTILINE)


def select_vulkan_device(runner: InstallRunner) -> str:
    """Pick the first non-llvmpipe Vulkan device (spec §--vulkan).

    Uses ``vulkaninfo --summary`` when available and maps listing order to
    ``Vulkan0``, ``Vulkan1``, ...; falls back to ``Vulkan0`` when ``vulkaninfo``
    is missing or no usable device is listed.
    """
    out = runner.vulkaninfo_summary()
    if out:
        for i, name in enumerate(_VULKAN_DEVICE_NAME_RE.findall(out)):
            if "llvmpipe" not in name:
                return f"Vulkan{i}"
    return "Vulkan0"


def _files_to_install(backend: str, pin_data: dict[str, Any]) -> list[dict[str, Any]]:
    """Union of required ``checkpoints`` and backend-matched ``files``, deduped by
    path (files win over checkpoints so their ``bytes``/``url`` are used). Only
    entries whose ``backends`` include ``backend`` (or are backend-agnostic) are
    returned. Pure function of the pins — no filesystem access (dry-run safe)."""
    seen: dict[str, dict[str, Any]] = {}

    def _match(entry_backends: Any) -> bool:
        if not entry_backends:
            return True
        return backend in entry_backends

    for c in pin_data.get("checkpoints", []):
        if not _match(c.get("backends")):
            continue
        path = c["filename"]
        seen[path] = {
            "path": path,
            "sha256": c["sha256"],
            "url": c.get("url", ""),
            "bytes": None,
            "role": c.get("role"),
        }
    for f in pin_data.get("files", []):
        if not _match(f.get("backends")):
            continue
        seen[f["path"]] = {
            "path": f["path"],
            "sha256": f["sha256"],
            "url": f.get("url", ""),
            "bytes": f.get("bytes"),
            "role": None,
        }
    return list(seen.values())


class InstallRunner:
    """Executes the real (network / build) install steps for ``melos bootstrap``.

    Injectable so the mock/dry-run test harness can substitute a fake without
    touching the network or building engines. The default implementation shells
    out to ``git`` / ``uv`` / ``curl`` exactly as ``docs/specs/engine-install.md``
    §Install prescribes (clone → checkout → ``uv sync`` → ``curl -fL --retry 3
    -C -`` into ``.part`` → size+SHA-256 check → rename).
    """

    def __init__(self, melos_python: str | None = None):
        self.melos_python = melos_python or sys.executable

    def check_disk(self, root: Path, needed_bytes: int) -> None:
        st = shutil.disk_usage(str(root))
        if st.free < needed_bytes:
            raise DiskSpaceError(needed_bytes=needed_bytes, free_bytes=st.free)

    def ensure_uv(self) -> bool:
        """Install ``uv`` if missing. Returns ``True`` if it was installed."""
        if shutil.which("uv") is not None:
            return False
        subprocess.run([self.melos_python, "-m", "pip", "install", "uv"], check=True)
        return True

    def clone_engine(
        self, repo: str, commit: str, dest: Path, submodules: bool = False
    ) -> bool:
        """Clone ``repo`` at ``commit`` into ``dest`` (idempotent). Returns
        ``True`` if a fresh clone happened, ``False`` if it fetched+re-checked-out
        an existing checkout. ``submodules=True`` clones with
        ``--recurse-submodules`` and re-syncs them after checkout (acestep.cpp
        ships ggml in a submodule — spec §--vulkan/--cpu)."""
        if (dest / ".git").is_dir():
            subprocess.run(["git", "-C", str(dest), "fetch"], check=True)
            subprocess.run(["git", "-C", str(dest), "checkout", commit], check=True)
            if submodules:
                subprocess.run(
                    ["git", "-C", str(dest), "submodule", "update", "--init", "--recursive"],
                    check=True,
                )
            return False
        dest.parent.mkdir(parents=True, exist_ok=True)
        clone_args = ["git", "clone"]
        if submodules:
            clone_args.append("--recurse-submodules")
        clone_args += [repo, str(dest)]
        subprocess.run(clone_args, check=True)
        subprocess.run(["git", "-C", str(dest), "checkout", commit], check=True)
        return True

    def sync_engine_env(self, engine_dir: Path, backend: str) -> None:
        """Create/refresh the engine venv. CUDA (and XPU) use ``uv sync`` (torch
        cu128 comes from the engine's ``pyproject.toml``); ROCm uses the spec's
        explicit rocm6.4 sequence."""
        if backend == "rocm":
            subprocess.run(["uv", "venv", ".venv"], cwd=str(engine_dir), check=True)
            subprocess.run(
                [
                    "uv", "pip", "install", "--python", ".venv",
                    "torch==2.10.0+rocm6.4", "triton==3.6.0+rocm6.4",
                    "--index-url", "https://download.pytorch.org/whl/rocm6.4",
                ],
                cwd=str(engine_dir), check=True,
            )
            subprocess.run(
                ["uv", "pip", "install", "--python", ".venv",
                 "-r", "requirements-rocm-linux.txt"],
                cwd=str(engine_dir), check=True,
            )
            subprocess.run(
                ["uv", "pip", "install", "--python", ".venv", "--no-deps", "-e", "."],
                cwd=str(engine_dir), check=True,
            )
            
            # ENG-6: HSA_OVERRIDE_GFX_VERSION only from env, never hardcoded
            hsa_override = os.environ.get("MELOS_HSA_OVERRIDE_GFX_VERSION")
            if hsa_override:
                subprocess.run(
                    ["export", "HSA_OVERRIDE_GFX_VERSION=" + hsa_override],
                    check=True,
                )
        else:
            # cuda / xpu: `uv sync` resolves torch 2.10.0+cu128 from pyproject.toml
            subprocess.run(["uv", "sync"], cwd=str(engine_dir), check=True)

    # -- C++ engine build (acestep.cpp: vulkan / cpu, ENG-2/4) ---------------

    @staticmethod
    def build_env() -> dict[str, str]:
        """Environment for the C++ engine build (ENG-2/4).

        ``HSA_OVERRIDE_GFX_VERSION`` is never part of the build environment:
        it is a ROCm runtime variable and must not leak into the vulkan/cpu
        compile (spec §--vulkan/--cpu: "no HSA env").
        """
        return {k: v for k, v in os.environ.items() if k != "HSA_OVERRIDE_GFX_VERSION"}

    @staticmethod
    def _library_missing(name: str) -> bool:
        import ctypes

        try:
            ctypes.CDLL(name)
        except OSError:
            return True
        return False

    def ensure_build_prereqs(self, backend: str) -> None:
        """Fail closed, naming the missing programs and packages (spec §--vulkan/--cpu)."""
        req = CPP_PREREQS.get(backend)
        if req is None:
            raise InstallStepError(f"No C++ build prerequisites defined for backend '{backend}'")
        missing = [p for p in req["programs"] if shutil.which(p) is None]
        if not (shutil.which("gcc") or shutil.which("clang")):
            missing.append("a C++17 compiler (gcc or clang)")
        missing += [
            f"{lib} (package {pkg})"
            for lib, pkg in req["libraries"].items()
            if self._library_missing(lib)
        ]
        if missing:
            raise InstallStepError(
                "Missing build prerequisites for "
                f"{backend}: " + ", ".join(missing)
                + f". Install: {' '.join(req['packages'])}"
            )

    def build_cpp_engine(self, dest: Path, backend: str) -> None:
        """Build the pinned acestep.cpp checkout (``./buildvulkan.sh`` or ``./buildcpu.sh``).

        Runs the upstream build script inside the checkout (spec: ``cd
        <install_dir>/acestep.cpp && ./buildvulkan.sh``), then verifies the
        required ``build/ace-lm`` and ``build/ace-synth`` binaries exist; a
        build that does not produce them fails closed.
        """
        self.ensure_build_prereqs(backend)
        script = "buildcpu.sh" if backend == "cpu" else "buildvulkan.sh"
        subprocess.run([f"./{script}"], cwd=str(dest), check=True, env=self.build_env())

    def vulkaninfo_summary(self) -> str | None:
        """``vulkaninfo --summary`` output, or ``None`` when unavailable (ENG-2/4)."""
        if shutil.which("vulkaninfo") is None:
            return None
        proc = subprocess.run(
            ["vulkaninfo", "--summary"], capture_output=True, text=True
        )
        if proc.returncode != 0:
            return None
        return proc.stdout

    def download_file(
        self, url: str, dest: Path, sha256: str, expected_bytes: int | None
    ) -> bool:
        """Download ``url`` to ``dest`` (``curl -fL --retry 3 -C -`` into ``.part``
        → size+SHA-256 check → rename). Skips (returns ``False``) when ``dest``
        already matches; otherwise returns ``True``. A bad hash/size deletes the
        part and raises, naming the file."""
        if dest.is_file():
            if expected_bytes is not None and dest.stat().st_size != expected_bytes:
                pass  # size mismatch → re-download
            elif sha256_file(dest) == sha256:
                return False
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_name(dest.name + ".part")
        subprocess.run(
            ["curl", "-fL", "--retry", "3", "-C", "-", "-o", str(part), url],
            check=True,
        )
        if sha256_file(part) != sha256:
            part.unlink(missing_ok=True)
            raise InstallStepError(f"SHA-256 mismatch for {dest.name} (expected {sha256})")
        if expected_bytes is not None and part.stat().st_size != expected_bytes:
            part.unlink(missing_ok=True)
            raise InstallStepError(
                f"size mismatch for {dest.name} "
                f"(expected {expected_bytes} bytes, got {part.stat().st_size})"
            )
        part.rename(dest)
        return True


def _bytes_to_fetch(root: Path, backend: str, pin_data: dict[str, Any]) -> int:
    """Sum of ``bytes`` for install-target files that are not already present and
    matching. Files without a declared size count as 0 (still fetched)."""
    total = 0
    for item in _files_to_install(backend, pin_data):
        dest = root / "checkpoints" / item["path"]
        if dest.is_file() and sha256_file(dest) == item["sha256"]:
            continue
        total += int(item.get("bytes") or 0)
    return total


def _install_online(
    root: Path, backend: str, pin_data: dict[str, Any], runner: InstallRunner
) -> dict[str, Any]:
    """Perform the real online install for the backend's engine (ENG-2):
    disk check → clone pinned engine → create venv → download files. Returns a
    structured report. Raises ``InstallStepError``/``DiskSpaceError`` on failure."""
    engine = pin_data["engine"]
    files = _files_to_install(backend, pin_data)

    to_fetch = _bytes_to_fetch(root, backend, pin_data)
    needed = to_fetch + DISK_MARGIN_BYTES
    runner.check_disk(root, needed)

    report: dict[str, Any] = {
        "engine_kind": engine_kind_for(backend),
        "engine_family": engine_family_for(backend),
        "device": device_for(backend),
        "disk": {
            "needed_bytes": needed,
            "to_fetch_bytes": to_fetch,
            "margin_bytes": DISK_MARGIN_BYTES,
        },
        "engine_dir": None,
        "cloned": False,
        "env_synced": False,
        "uv_installed": False,
        "files_downloaded": [],
        "files_skipped": [],
    }

    if backend in PYTHON_ENGINE_BACKENDS:
        eng_dir = root / "ace-step-1.5"
        report["engine_dir"] = sanitize_display_path(eng_dir)
        report["cloned"] = runner.clone_engine(engine["repo"], engine["commit"], eng_dir)
        report["uv_installed"] = runner.ensure_uv()
        runner.sync_engine_env(eng_dir, backend)
    else:
        cpp = pin_data.get("cpp_engine") or {}
        eng_dir = root / "acestep.cpp"
        report["engine_dir"] = sanitize_display_path(eng_dir)
        # acestep.cpp ships ggml as a submodule (spec §--vulkan/--cpu)
        report["cloned"] = runner.clone_engine(
            cpp.get("repo", ""), cpp.get("commit", ""), eng_dir, submodules=True
        )
        runner.build_cpp_engine(eng_dir, backend)
        missing_bins = [
            b for b in ("ace-lm", "ace-synth") if not (eng_dir / "build" / b).is_file()
        ]
        if missing_bins:
            raise InstallStepError(
                f"C++ engine build for {backend} did not produce "
                + ", ".join(f"build/{b}" for b in missing_bins)
            )
        if backend == "vulkan":
            # Pick the first non-llvmpipe device; fall back to Vulkan0 (ENG-2/4)
            report["device"] = select_vulkan_device(runner)
    report["env_synced"] = True

    for item in files:
        dest = root / "checkpoints" / item["path"]
        downloaded = runner.download_file(item.get("url", ""), dest, item["sha256"], item.get("bytes"))
        (report["files_downloaded"] if downloaded else report["files_skipped"]).append(item["path"])

    return report


def bootstrap(
    backend: str = "cpu",
    install_dir: str | Path | None = None,
    *,
    from_media: str | Path | None = None,
    dry_run: bool = False,
    verify_only: bool = False,
    prefetch_qa: bool = True,
    pins: dict[str, Any] | None = None,
    runner: InstallRunner | None = None,
) -> dict[str, Any]:
    """Run idempotent Melos engine & checkpoint bootstrap.

    Supports cuda, rocm, xpu, and cpu backends, offline installation from local
    media (PITHOS-MODELS), SHA-256 verification (fail-closed), and dry-run plans.
    """
    if backend not in VALID_BACKENDS:
        raise ValueError(
            f"Unsupported backend '{backend}'; expected one of {sorted(VALID_BACKENDS)}"
        )

    pin_data = pins if pins is not None else load_pins()
    pin_errors = validate_pins(pin_data)
    if pin_errors:
        return {
            "ok": False,
            "backend": backend,
            "dry_run": dry_run,
            "errors": pin_errors,
        }

    root = Path(install_dir) if install_dir is not None else default_install_dir()
    backend_cfg = pin_data["torch_backends"][backend]
    engine = pin_data["engine"]

    plan: list[dict[str, Any]] = [
        {
            "step": "install_torch",
            "backend": backend,
            "index_url": backend_cfg["index_url"],
            "packages": list(backend_cfg["packages"]),
        },
        {
            "step": "checkout_engine",
            "name": engine["name"],
            "repo": engine["repo"],
            "commit": engine["commit"],
        },
        {
            "step": "verify_checkpoints",
            "count": len(pin_data["checkpoints"]),
            "source": "local_media" if from_media is not None else "pins",
        },
    ]
    if prefetch_qa:
        qa_models = [
            c["model_id"]
            for c in pin_data["checkpoints"]
            if c.get("role") in {"separator", "whisper", "style"}
        ]
        plan.append(
            {
                "step": "prefetch_qa_models",
                "models": qa_models,
                "offline_env": {"HF_HUB_OFFLINE": "1"},
            }
        )

    if dry_run:
        return {
            "ok": True,
            "dry_run": True,
            "backend": backend,
            "install_dir": sanitize_display_path(root),
            "engine": {
                "name": engine["name"],
                "commit": engine["commit"],
                "license": engine.get("license", "MIT"),
            },
            "checkpoints": [
                {
                    "id": c["id"],
                    "filename": c["filename"],
                    "sha256": c["sha256"],
                    "required": bool(c.get("required", False)),
                    "role": c.get("role", ""),
                }
                for c in pin_data["checkpoints"]
            ],
            "plan": plan,
            "offline_ready_env": {"HF_HUB_OFFLINE": "1"},
        }

    if verify_only:
        vrep = verify_checkpoints(root, pin_data)
        return {
            "ok": vrep["ok"],
            "verify_only": True,
            "backend": backend,
            "install_dir": sanitize_display_path(root),
            "engine": {"name": engine["name"], "commit": engine["commit"]},
            "verification": vrep,
        }

    root.mkdir(parents=True, exist_ok=True)
    (root / "checkpoints").mkdir(parents=True, exist_ok=True)

    media_report: dict[str, Any] | None = None
    if from_media is not None:
        media_path = Path(from_media)
        if not media_path.exists():
            return {
                "ok": False,
                "backend": backend,
                "install_dir": sanitize_display_path(root),
                "errors": ["from_media path does not exist"],
            }
        media_report = _sync_from_media(media_path, root, pin_data)

    # Even for local media sync, verify disk margin is available (safety measure)
    root_runner = InstallRunner() if runner is None else runner
    try:
        root_runner.check_disk(root, DISK_MARGIN_BYTES)
    except DiskSpaceError as exc:
        return {
            "ok": False,
            "backend": backend,
            "install_dir": sanitize_display_path(root),
            "errors": [str(exc)],
        }
    
    # When from_media is not provided, media_report is None; treat it as an empty sync report
    media_has_errors = media_report is not None and media_report.get("rejected", [])

    if media_has_errors:
            return {
                "ok": False,
                "backend": backend,
                "install_dir": sanitize_display_path(root),
                "media_sync": media_report,
                "errors": [
                    f"Checkpoint SHA-256 mismatch for {r['id']} ({r['filename']})"
                    for r in media_report["rejected"]
                ],
            }

    # ENG-2/3: online install path (clone → env → download) unless files come
    # from local media. The runner is injectable so tests substitute a fake.
    online_report: dict[str, Any] | None = None
    if from_media is None:
        try:
            online_report = _install_online(
                root, backend, pin_data, runner if runner is not None else InstallRunner()
            )
        except (InstallStepError, DiskSpaceError) as exc:
            return {
                "ok": False,
                "backend": backend,
                "install_dir": sanitize_display_path(root),
                "errors": [str(exc)],
            }

    vrep = verify_checkpoints(root, pin_data)

    # ENG-2/4: vulkan records the device actually selected via vulkaninfo;
    # other backends keep their static mapping.
    selected_device = (online_report or {}).get("device") or device_for(backend)

    # Record clean, OPSEC-safe install state inside install_dir (never inside repo)
    state = {
        "schema": "melos-install-state/1",
        "backend": backend,
        "engine": {"name": engine["name"], "commit": engine["commit"]},
        "engine_kind": engine_kind_for(backend),
        "engine_family": engine_family_for(backend),
        "device": selected_device,
        "offline_ready": bool(vrep["ok"]),
        "verified_checkpoints": [v["filename"] for v in vrep["verified"]],
    }
    (root / "install_state.json").write_text(
        json.dumps(state, indent=2) + "\n", encoding="utf-8"
    )

    result: dict[str, Any] = {
        "ok": vrep["ok"],
        "dry_run": False,
        "backend": backend,
        "install_dir": sanitize_display_path(root),
        "engine": {"name": engine["name"], "commit": engine["commit"]},
        "engine_kind": engine_kind_for(backend),
        "engine_family": engine_family_for(backend),
        "device": selected_device,
        "plan": plan,
        "verification": vrep,
        "offline_ready": bool(vrep["ok"]),
    }
    if media_report is not None:
        result["media_sync"] = media_report
    if online_report is not None:
        result["install"] = online_report
    if not vrep["ok"]:
        errs: list[str] = []
        for m in vrep["mismatched"]:
            errs.append(f"SHA-256 mismatch: {m['id']} ({m['filename']})")
        for m in vrep["missing"]:
            if m["required"]:
                errs.append(f"Missing required checkpoint: {m['id']} ({m['filename']})")
        result["errors"] = errs
    return result


def get_engine_checkout_status(install_dir: str | Path | None = None) -> dict[str, Any]:
    """Read-only inspection of installed engine checkout and pins for melos doctor."""
    pins = load_pins()
    pin_errors = validate_pins(pins)
    root = Path(install_dir) if install_dir is not None else default_install_dir()
    eng_dir = root / "ace-step-1.5"
    installed_commit: str | None = None
    if (eng_dir / ".git").exists() and shutil.which("git"):
        proc = subprocess.run(
            ["git", "-C", str(eng_dir), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
        )
        if proc.returncode == 0:
            installed_commit = proc.stdout.strip()

    vrep = verify_checkpoints(root, pins) if root.exists() else {
        "ok": False,
        "verified": [],
        "missing": [
            {"id": c["id"], "filename": c["filename"], "required": bool(c.get("required", False))}
            for c in pins.get("checkpoints", [])
        ],
        "mismatched": [],
    }
    return {
        "engine_name": pins["engine"]["name"],
        "pinned_commit": pins["engine"]["commit"],
        "installed_commit": installed_commit,
        "engine_present": eng_dir.is_dir(),
        "pins_policy_ok": len(pin_errors) == 0,
        "checkpoints_ok": vrep["ok"],
        "checkpoints_verified": len(vrep["verified"]),
        "checkpoints_missing": len(vrep["missing"]),
        "checkpoints_mismatched": len(vrep["mismatched"]),
    }
