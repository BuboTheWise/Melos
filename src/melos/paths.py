"""Discover Melos, Opsis, and song-project locations without hardcoded paths.

Resolution order for each root:
1. Environment variables (`MELOS_HOME`, `OPSIS_HOME`, `PITHOS_MUSIC_HOME`)
2. Shared config `~/.config/bubo/paths.toml` (same keys Opsis uses)
3. Installed package location
4. Bounded marker-file search of `~/Desktop` and `~`

On first run, discovered values are written back to the shared config.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

SCHEMA = "melos-where/1"
PROJECTS_SCHEMA = "melos-projects/1"
CONFIG_KEYS = ("opsis_home", "melos_home", "pithos_music_home", "project_roots")

MELOS_MARKERS = (
    Path("skills") / "melos" / "SKILL.md",
    Path("src") / "melos" / "cli.py",
)
OPSIS_MARKERS = (
    Path("skills") / "opsis" / "SKILL.md",
    Path("src") / "opsis",
    Path("opsis"),
)
PROJECT_MARKERS = (
    Path("tracks"),
    Path("job.json"),
)

SEARCH_SKIP = {
    ".git",
    ".hg",
    ".svn",
    ".venv",
    "venv",
    "node_modules",
    "__pycache__",
    ".cache",
    ".local",
    ".cursor",
    "agent-tools",
}


def config_path() -> Path:
    xdg = os.environ.get("XDG_CONFIG_HOME")
    base = Path(xdg).expanduser() if xdg else Path.home() / ".config"
    return base / "bubo" / "paths.toml"


def install_dir() -> Path:
    env_dir = os.environ.get("MELOS_INSTALL_DIR")
    if env_dir:
        return Path(env_dir).expanduser()
    # Historical MELOS_HOME meant the engine install root. Keep that only when
    # the value is not a Melos source checkout.
    legacy = os.environ.get("MELOS_HOME")
    if legacy:
        candidate = Path(legacy).expanduser()
        if not is_melos_repo(candidate):
            return candidate
    return Path.home() / ".local" / "share" / "melos"


def is_melos_repo(path: Path) -> bool:
    return path.is_dir() and any((path / marker).exists() for marker in MELOS_MARKERS)


def is_opsis_repo(path: Path) -> bool:
    if not path.is_dir():
        return False
    if any((path / marker).exists() for marker in OPSIS_MARKERS):
        return True
    pyproject = path / "pyproject.toml"
    if pyproject.is_file():
        text = pyproject.read_text(encoding="utf-8", errors="ignore").lower()
        return 'name = "opsis"' in text or "name = 'opsis'" in text
    return False


def is_song_project(path: Path) -> bool:
    if not path.is_dir():
        return False
    tracks = path / "tracks"
    if tracks.is_dir():
        return True
    return (path / "job.json").is_file()


def _parse_toml(text: str) -> dict[str, Any]:
    try:
        import tomllib
    except ImportError:  # pragma: no cover - 3.10 fallback
        tomllib = None  # type: ignore[assignment]
    if tomllib is not None:
        loaded = tomllib.loads(text)
        return loaded if isinstance(loaded, dict) else {}
    data: dict[str, Any] = {}
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip()
        if value.startswith("[") and value.endswith("]"):
            inner = value[1:-1].strip()
            items = []
            if inner:
                for part in inner.split(","):
                    items.append(part.strip().strip('"').strip("'"))
            data[key] = items
        else:
            data[key] = value.strip('"').strip("'")
    return data


def read_config(path: Path | None = None) -> dict[str, Any]:
    cfg = path or config_path()
    if not cfg.is_file():
        return {}
    try:
        data = _parse_toml(cfg.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    out: dict[str, Any] = {}
    for key in ("opsis_home", "melos_home", "pithos_music_home"):
        val = data.get(key)
        if isinstance(val, str) and val.strip():
            out[key] = val.strip()
    roots = data.get("project_roots")
    if isinstance(roots, list):
        out["project_roots"] = [str(x) for x in roots if str(x).strip()]
    elif isinstance(roots, str) and roots.strip():
        out["project_roots"] = [roots.strip()]
    return out


def write_config(data: dict[str, Any], path: Path | None = None) -> Path:
    cfg = path or config_path()
    cfg.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Shared local path config for Melos and Opsis.",
        "# Values are machine-local and must never be committed.",
    ]
    for key in ("opsis_home", "melos_home", "pithos_music_home"):
        val = data.get(key)
        if val:
            lines.append(f'{key} = "{val}"')
    roots = list(data.get("project_roots") or [])
    lines.append("project_roots = [")
    for root in roots:
        lines.append(f'  "{root}",')
    lines.append("]")
    cfg.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return cfg


def _existing_dir(value: str | Path | None) -> Path | None:
    if not value:
        return None
    path = Path(value).expanduser()
    try:
        resolved = path.resolve()
    except OSError:
        return None
    return resolved if resolved.is_dir() else None


def _installed_melos_repo() -> Path | None:
    pkg = Path(__file__).resolve().parent
    for candidate in (pkg.parent.parent, pkg.parent, pkg):
        if is_melos_repo(candidate):
            return candidate
    return None


def _bounded_search(roots: list[Path], predicate, *, max_depth: int, max_dirs: int) -> Path | None:
    seen = 0
    for root in roots:
        if not root.is_dir():
            continue
        stack: list[tuple[Path, int]] = [(root, 0)]
        while stack:
            current, depth = stack.pop()
            seen += 1
            if seen > max_dirs:
                return None
            try:
                if predicate(current):
                    return current.resolve()
            except OSError:
                continue
            if depth >= max_depth:
                continue
            try:
                children = sorted(current.iterdir(), key=lambda p: p.name)
            except OSError:
                continue
            for child in children:
                if not child.is_dir() or child.name in SEARCH_SKIP or child.name.startswith("."):
                    continue
                stack.append((child, depth + 1))
    return None


def _search_roots() -> list[Path]:
    home = Path.home()
    return [home / "Desktop", home]


def discover_melos_home() -> tuple[Path | None, str]:
    env = _existing_dir(os.environ.get("MELOS_HOME"))
    if env and is_melos_repo(env):
        return env, "env:MELOS_HOME"
    cfg = read_config()
    cfg_home = _existing_dir(cfg.get("melos_home"))
    if cfg_home and is_melos_repo(cfg_home):
        return cfg_home, "config"
    installed = _installed_melos_repo()
    if installed:
        return installed, "package"
    found = _bounded_search(_search_roots(), is_melos_repo, max_depth=3, max_dirs=500)
    if found:
        return found, "search"
    return None, "missing"


def discover_opsis_home() -> tuple[Path | None, str]:
    env = _existing_dir(os.environ.get("OPSIS_HOME"))
    if env:
        return env, "env:OPSIS_HOME"
    cfg_home = _existing_dir(read_config().get("opsis_home"))
    if cfg_home:
        return cfg_home, "config"
    found = _bounded_search(_search_roots(), is_opsis_repo, max_depth=3, max_dirs=500)
    if found:
        return found, "search"
    return None, "missing"


def discover_project_home() -> tuple[Path | None, str]:
    env = _existing_dir(os.environ.get("PITHOS_MUSIC_HOME"))
    if env:
        return env, "env:PITHOS_MUSIC_HOME"
    cfg = read_config()
    cfg_home = _existing_dir(cfg.get("pithos_music_home"))
    if cfg_home:
        return cfg_home, "config"
    for root in cfg.get("project_roots") or []:
        candidate = _existing_dir(root)
        if candidate and is_song_project(candidate):
            return candidate, "config:project_roots"
    found = _bounded_search(_search_roots(), is_song_project, max_depth=3, max_dirs=500)
    if found:
        return found, "search"
    return None, "missing"


def venv_binary() -> str | None:
    which = None
    for name in ("melos",):
        from shutil import which as _which

        which = _which(name)
        if which:
            return str(Path(which).resolve())
    candidate = Path(sys.executable).resolve().parent / "melos"
    if candidate.is_file():
        return str(candidate)
    return str(Path(sys.executable).resolve())


def skills_dir(melos_home: Path | None) -> Path | None:
    if melos_home and (melos_home / "skills" / "melos" / "SKILL.md").is_file():
        return (melos_home / "skills").resolve()
    hermes_home = os.environ.get("HERMES_HOME")
    if hermes_home:
        skill = Path(hermes_home).expanduser() / "skills"
        if skill.is_dir():
            return skill.resolve()
    return None


def model_locations() -> dict[str, Any]:
    root = install_dir()
    engine = Path(os.environ["MELOS_ACESTEP_DIR"]).expanduser() if os.environ.get("MELOS_ACESTEP_DIR") else root / "ace-step-1.5"
    return {
        "install_dir": str(root),
        "engine_dir": str(engine),
        "engine_present": engine.is_dir(),
        "checkpoints_dir": str(root / "checkpoints"),
        "checkpoints_present": (root / "checkpoints").is_dir(),
    }


def tracks_dir_for(project_home: Path | None) -> Path | None:
    if project_home is None:
        return None
    tracks = project_home / "tracks"
    if tracks.is_dir():
        return tracks.resolve()
    return project_home.resolve()


def _parse_version(text: str) -> tuple[int, ...]:
    parts: list[int] = []
    for chunk in str(text).strip().split("."):
        digits = "".join(ch for ch in chunk if ch.isdigit())
        parts.append(int(digits) if digits else 0)
    return tuple(parts or (0,))


def skill_min_cli_version(melos_home: Path | None) -> str | None:
    if melos_home is None:
        return None
    skill = melos_home / "skills" / "melos" / "SKILL.md"
    if not skill.is_file():
        return None
    text = skill.read_text(encoding="utf-8", errors="ignore")
    if not text.startswith("---"):
        return None
    end = text.find("\n---", 3)
    block = text[3:end] if end != -1 else text[3:]
    for line in block.splitlines():
        if line.strip().startswith("min_cli_version:"):
            return line.split(":", 1)[1].strip().strip('"').strip("'")
    return None


def installed_cli_version() -> str:
    from melos import __version__

    return str(__version__)


def detect_stale_install(melos_home: Path | None) -> dict[str, Any]:
    import melos

    pkg = Path(melos.__file__).resolve().parent
    in_site = "site-packages" in pkg.parts or "dist-packages" in pkg.parts
    editable = (not in_site) and melos_home is not None and (
        pkg == (melos_home / "src" / "melos").resolve() or pkg.parent.parent == melos_home
    )
    stale = False
    reason = None
    if in_site and melos_home is not None:
        checkout_cli = melos_home / "src" / "melos" / "cli.py"
        installed_cli = pkg / "cli.py"
        if checkout_cli.is_file() and installed_cli.is_file():
            if checkout_cli.stat().st_mtime > installed_cli.stat().st_mtime + 1:
                stale = True
                reason = "non-editable install is older than the Melos checkout"
        checkout_ver = None
        pyproject = melos_home / "pyproject.toml"
        if pyproject.is_file():
            for line in pyproject.read_text(encoding="utf-8").splitlines():
                if line.strip().startswith("version"):
                    checkout_ver = line.split("=", 1)[1].strip().strip('"').strip("'")
                    break
        if checkout_ver and _parse_version(checkout_ver) > _parse_version(installed_cli_version()):
            stale = True
            reason = f"installed version {installed_cli_version()} is older than checkout {checkout_ver}"
    update = None
    if melos_home is not None:
        update = (
            f"cd '{melos_home}'; and '{sys.executable}' -m pip install -e '.[dev]'"
        )
    return {
        "editable": bool(editable),
        "stale": stale,
        "reason": reason,
        "update_command": update,
        "package_dir": str(pkg),
    }


def resolve_where(*, write: bool = True) -> dict[str, Any]:
    melos_home, melos_src = discover_melos_home()
    opsis_home, opsis_src = discover_opsis_home()
    project_home, project_src = discover_project_home()
    cfg = read_config()
    roots: list[str] = []
    for item in list(cfg.get("project_roots") or []):
        path = _existing_dir(item)
        if path:
            roots.append(str(path))
    if project_home is not None and str(project_home) not in roots:
        roots.append(str(project_home))

    missing: list[str] = []
    errors: list[str] = []
    hints: list[str] = []
    if melos_home is None:
        missing.append("melos_home")
        errors.append("Melos repo root was not found.")
        hints.append(
            "Set MELOS_HOME to the Melos checkout (the directory that contains skills/melos/SKILL.md), "
            "or install Melos from that checkout, then rerun `melos where --json`."
        )
    if project_home is None:
        missing.append("pithos_music_home")
        errors.append("Song-project root was not found.")
        hints.append(
            "Set PITHOS_MUSIC_HOME to the song-project checkout (the directory that contains tracks/), "
            "then rerun `melos where --json`."
        )

    installed = installed_cli_version()
    minimum = skill_min_cli_version(melos_home)
    version_ok = True
    if minimum and _parse_version(installed) < _parse_version(minimum):
        version_ok = False
        missing.append("cli_version")
        errors.append(f"Installed Melos {installed} is older than skill min_cli_version {minimum}.")
    install_health = detect_stale_install(melos_home)
    if install_health.get("stale"):
        version_ok = False
        missing.append("stale_install")
        errors.append(str(install_health.get("reason") or "Stale non-editable Melos install detected."))
    if not version_ok and install_health.get("update_command"):
        hints.append(f"Update with: {install_health['update_command']}")

    payload: dict[str, Any] = {
        "schema": SCHEMA,
        "ok": melos_home is not None and version_ok,
        "installed_version": installed,
        "min_cli_version": minimum,
        "version_ok": version_ok,
        "install": install_health,
        "melos_home": str(melos_home) if melos_home else None,
        "opsis_home": str(opsis_home) if opsis_home else None,
        "pithos_music_home": str(project_home) if project_home else None,
        "project_roots": roots,
        "tracks_dir": str(tracks_dir_for(project_home)) if project_home else None,
        "venv_binary": venv_binary(),
        "python": str(Path(sys.executable).resolve()),
        "skills_dir": str(skills_dir(melos_home)) if skills_dir(melos_home) else None,
        "models": model_locations(),
        "sources": {
            "melos_home": melos_src,
            "opsis_home": opsis_src,
            "pithos_music_home": project_src,
        },
        "config_file": str(config_path()),
        "missing": missing,
        "errors": errors,
        "hints": hints,
        "next_command": (
            install_health.get("update_command")
            if not version_ok and install_health.get("update_command")
            else (
                "melos projects --json"
                if melos_home is not None
                else "Set MELOS_HOME to the Melos checkout, then rerun `melos where --json`."
            )
        ),
        "steps": [],
    }
    payload["steps"] = where_steps(payload)

    if write:
        to_store = {
            "opsis_home": payload["opsis_home"] or cfg.get("opsis_home"),
            "melos_home": payload["melos_home"] or cfg.get("melos_home"),
            "pithos_music_home": payload["pithos_music_home"] or cfg.get("pithos_music_home"),
            "project_roots": roots or cfg.get("project_roots") or [],
        }
        write_config(to_store)
        payload["config_written"] = True
    else:
        payload["config_written"] = False
    return payload


def list_projects() -> dict[str, Any]:
    where = resolve_where(write=True)
    projects: list[dict[str, Any]] = []
    roots = [Path(p) for p in where.get("project_roots") or []]
    if where.get("pithos_music_home"):
        home = Path(str(where["pithos_music_home"]))
        if home not in roots:
            roots.insert(0, home)
    missing_errors: list[str] = []
    hints: list[str] = []
    if not roots:
        missing_errors.append("No song-project roots are configured.")
        hints.append("Run `melos where --json` and set PITHOS_MUSIC_HOME if the song-project checkout is missing.")
    for root in roots:
        tracks_dir = tracks_dir_for(root)
        tracks: list[dict[str, Any]] = []
        if tracks_dir and tracks_dir.is_dir():
            for child in sorted(tracks_dir.iterdir(), key=lambda p: p.name):
                if not child.is_dir():
                    continue
                job = child / "job.json"
                tracks.append(
                    {
                        "id": child.name,
                        "path": str(child.resolve()),
                        "job": str(job.resolve()) if job.is_file() else None,
                    }
                )
        projects.append(
            {
                "root": str(root.resolve()),
                "tracks_dir": str(tracks_dir) if tracks_dir else None,
                "tracks": tracks,
            }
        )
    report = {
        "schema": PROJECTS_SCHEMA,
        "ok": bool(roots),
        "where": {
            "melos_home": where.get("melos_home"),
            "pithos_music_home": where.get("pithos_music_home"),
            "tracks_dir": where.get("tracks_dir"),
        },
        "projects": projects,
        "errors": missing_errors,
        "hints": hints,
        "next_command": "",
        "steps": [],
    }
    report["next_command"] = _projects_next_command(projects, roots)
    report["steps"] = projects_steps(report)
    return report


def _projects_next_command(projects: list[dict[str, Any]], roots: list[Path]) -> str:
    if not roots:
        return "melos where --json"
    for project in projects:
        for track in project.get("tracks") or []:
            if track.get("job"):
                return f"melos produce {track['job']} --json"
    return "melos where --json"


def _row(name: str, ok: bool, detail: str) -> dict[str, Any]:
    return {"name": name, "status": "PASS" if ok else "FAIL", "ok": bool(ok), "detail": detail}


def where_steps(report: dict[str, Any]) -> list[dict[str, Any]]:
    models = report.get("models") or {}
    return [
        {
            "step": 1,
            "title": "Resolve Melos home",
            "ok": bool(report.get("melos_home")),
            "detail": report.get("melos_home") or "missing",
        },
        {
            "step": 2,
            "title": "Resolve skills and venv binary",
            "ok": bool(report.get("skills_dir") and report.get("venv_binary")),
            "detail": f"skills={report.get('skills_dir') or 'missing'} venv={report.get('venv_binary') or 'missing'}",
        },
        {
            "step": 3,
            "title": "Resolve model and backend locations",
            "ok": bool(models.get("install_dir")),
            "detail": f"install={models.get('install_dir')} engine_present={models.get('engine_present')}",
        },
        {
            "step": 4,
            "title": "Resolve project roots",
            "ok": bool(report.get("project_roots")),
            "detail": ", ".join(report.get("project_roots") or []) or "none found",
        },
    ]


def projects_steps(report: dict[str, Any]) -> list[dict[str, Any]]:
    track_count = sum(len(p.get("tracks") or []) for p in report.get("projects") or [])
    return [
        {
            "step": 1,
            "title": "Discover project roots",
            "ok": bool(report.get("projects")),
            "detail": f"{len(report.get('projects') or [])} root(s)",
        },
        {
            "step": 2,
            "title": "List tracks",
            "ok": track_count > 0 or bool(report.get("projects")),
            "detail": f"{track_count} track(s)",
        },
    ]


def _format_table(rows: list[dict[str, Any]]) -> list[str]:
    lines = ["", f"{'Check':<28} {'Result':<6} Detail", f"{'-' * 28} {'-' * 6} {'-' * 40}"]
    for row in rows:
        lines.append(f"{row['name']:<28} {row['status']:<6} {row['detail']}")
    return lines


def format_where_report(report: dict[str, Any]) -> str:
    lines: list[str] = []
    steps = report.get("steps") or where_steps(report)
    total = len(steps)
    for step in steps:
        lines.append(f"Step {step['step']}/{total}  {step['title']}")
        lines.append(f"  {'PASS' if step['ok'] else 'FAIL'}  {step['detail']}")
    rows = [
        _row("melos_home", bool(report.get("melos_home")), str(report.get("melos_home") or "missing")),
        _row("venv_binary", bool(report.get("venv_binary")), str(report.get("venv_binary") or "missing")),
        _row("skills_dir", bool(report.get("skills_dir")), str(report.get("skills_dir") or "missing")),
        _row(
            "models.install_dir",
            bool((report.get("models") or {}).get("install_dir")),
            str((report.get("models") or {}).get("install_dir") or "missing"),
        ),
        _row("project_roots", bool(report.get("project_roots")), ", ".join(report.get("project_roots") or []) or "none"),
        _row("tracks_dir", bool(report.get("tracks_dir")), str(report.get("tracks_dir") or "missing")),
    ]
    lines.extend(_format_table(rows))
    lines.append("")
    lines.append(f"Result  {'PASS' if report.get('ok') else 'FAIL'}")
    for err in report.get("errors") or []:
        lines.append(f"error: {err}")
    for hint in report.get("hints") or []:
        lines.append(f"hint: {hint}")
    lines.append(f"next: {report.get('next_command')}")
    return "\n".join(lines) + "\n"


def format_projects_report(report: dict[str, Any]) -> str:
    lines: list[str] = []
    steps = report.get("steps") or projects_steps(report)
    total = len(steps)
    for step in steps:
        lines.append(f"Step {step['step']}/{total}  {step['title']}")
        lines.append(f"  {'PASS' if step['ok'] else 'FAIL'}  {step['detail']}")
    rows: list[dict[str, Any]] = []
    for project in report.get("projects") or []:
        tracks = project.get("tracks") or []
        rows.append(_row(str(project.get("root")), True, f"{len(tracks)} track(s)"))
        for track in tracks:
            rows.append(
                _row(
                    str(track.get("id")),
                    True,
                    str(track.get("job") or track.get("path") or ""),
                )
            )
    if not rows:
        rows.append(_row("projects", False, "no project roots"))
    lines.extend(_format_table(rows))
    lines.append("")
    lines.append(f"Result  {'PASS' if report.get('ok') else 'FAIL'}")
    for err in report.get("errors") or []:
        lines.append(f"error: {err}")
    for hint in report.get("hints") or []:
        lines.append(f"hint: {hint}")
    lines.append(f"next: {report.get('next_command')}")
    return "\n".join(lines) + "\n"
