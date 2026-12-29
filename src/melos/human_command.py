"""Build fish-ready Melos commands with absolute paths for humans and agents."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

LONG_VERBS = {
    "produce",
    "qa-loop",
    "run",
    "analyze",
    "qa",
    "cover-sweep",
    "style-sweep",
    "agent-test",
    "tui",
    "fix-word",
}

PATH_FLAGS = {
    "--out-dir",
    "--out",
    "--job",
    "--analysis",
    "--audio",
    "--src-mix",
    "--src-vocal",
    "--patch-vocal",
    "--vocal-stem",
    "--backing-stem",
    "--north-star",
    "--lyrics",
    "--lyrics-file",
    "--install-dir",
    "--root",
    "--from-media",
    "--roster",
    "--dest-dir",
    "--dir",
    "--bundle",
    "--reference-slice-file",
    "--intent-template",
    "--low-register-reference",
    "--progress-jsonl",
    "--qa-config",
    "--words-json",
    "--critic-out",
    "--src-audio",
}


def fish_quote(value: str) -> str:
    return "'" + value.replace("'", "'\\''") + "'"


def melos_bin() -> str:
    from melos.paths import venv_binary

    found = venv_binary()
    if found:
        return str(Path(found).resolve())
    return str(Path(sys.executable).resolve())


def _looks_like_path(token: str) -> bool:
    if token.startswith("-"):
        return False
    if "/" in token or token.startswith(".") or token.startswith("~"):
        return True
    suffixes = (".json", ".wav", ".mp3", ".flac", ".txt", ".md", ".toml", ".zip")
    return token.endswith(suffixes)


def absolutize_argv(argv: list[str]) -> list[str]:
    """Return argv with the melos binary and path arguments made absolute."""
    if not argv:
        return [melos_bin()]
    out = [melos_bin()]
    expect_path = False
    for token in argv:
        if token in PATH_FLAGS:
            out.append(token)
            expect_path = True
            continue
        if expect_path or _looks_like_path(token):
            out.append(str(Path(token).expanduser().resolve()))
            expect_path = False
            continue
        out.append(token)
        expect_path = False
    return out


def fish_command(argv: list[str]) -> str:
    parts = absolutize_argv(argv)
    rendered: list[str] = []
    for i, part in enumerate(parts):
        if i == 0 or _looks_like_path(part) or "/" in part or part.startswith("/"):
            rendered.append(fish_quote(part))
        elif part.startswith("-"):
            rendered.append(part)
        else:
            rendered.append(fish_quote(part) if any(ch.isspace() for ch in part) else part)
    return " ".join(rendered)


def _flag_value(argv: list[str], flag: str) -> str | None:
    if flag in argv:
        idx = argv.index(flag)
        if idx + 1 < len(argv):
            return argv[idx + 1]
    return None


def _job_and_out(argv: list[str]) -> tuple[str | None, str | None]:
    verb = argv[0] if argv else ""
    job = None
    out = _flag_value(argv, "--out-dir")
    if verb in {"produce", "qa-loop", "run", "tui"} and len(argv) > 1 and not argv[1].startswith("-"):
        job = str(Path(argv[1]).expanduser().resolve())
        if out is None and job:
            stem = Path(job).with_suffix("")
            out = str(stem) + ("_produce" if verb in {"produce", "qa-loop", "tui"} else "_out")
    if verb == "cover-sweep":
        job = _flag_value(argv, "--job")
        if job:
            job = str(Path(job).expanduser().resolve())
    if out:
        out = str(Path(out).expanduser().resolve())
    return job, out


def detach_and_reattach(argv: list[str]) -> tuple[str | None, str | None]:
    verb = argv[0] if argv else ""
    if verb not in LONG_VERBS:
        return None, None
    job, out = _job_and_out(argv)
    foreground = fish_command(argv if "--json" in argv else [*argv, "--json"])
    log_path = str(Path(out or Path.cwd()).resolve() / ".melos-job.log")
    detach = f"begin; {foreground}; end > {fish_quote(log_path)} 2>&1 &"
    if job:
        tui_argv = ["tui", job]
        if out:
            tui_argv.extend(["--out-dir", out])
        reattach = fish_command(tui_argv)
    else:
        reattach = f"tail -f {fish_quote(log_path)}"
    return detach, reattach


def default_next_command(argv: list[str], payload: dict[str, Any]) -> str | None:
    if payload.get("next_command"):
        return str(payload["next_command"])
    verb = argv[0] if argv else ""
    ok = payload.get("ok", payload.get("status") in {None, "pass", True})
    job, out = _job_and_out(argv)
    if verb == "where":
        return fish_command(["projects", "--json"])
    if verb == "projects":
        return payload.get("next_command") or fish_command(["where", "--json"])
    if verb == "validate":
        target = job
        if target is None and len(argv) > 1 and not argv[1].startswith("-"):
            target = str(Path(argv[1]).expanduser().resolve())
        if target:
            return fish_command(["produce", target, "--json"])
    if verb in {"produce", "qa-loop"}:
        manifest = None
        if out:
            manifest = str(Path(out) / "manifest.json")
        if ok and manifest:
            return fish_command(["verify", manifest, "--json"])
        if job:
            return fish_command(["produce", job, "--json"])
    if verb == "doctor":
        return fish_command(["where", "--json"])
    if verb == "agent-test":
        scenarios = payload.get("scenarios") or []
        for row in scenarios:
            if row.get("manifest_path"):
                return fish_command(["verify", str(row["manifest_path"]), "--json"])
        return fish_command(["agent-test", "--backend", "mock", "--agent", "stub"])
    return None


def enrich_json_payload(payload: dict[str, Any], argv: list[str] | None = None) -> dict[str, Any]:
    """Add human_command / next_command / detach fields to a JSON payload."""
    args = list(argv if argv is not None else sys.argv[1:])
    enriched = dict(payload)
    enriched["human_command"] = fish_command(args)
    nxt = default_next_command(args, enriched)
    if nxt:
        enriched["next_command"] = nxt
    detach, reattach = detach_and_reattach(args)
    if detach:
        enriched["detach_command"] = detach
        enriched["reattach_command"] = reattach
    # Keep a copy of the invoking cwd for agents that need to resolve relatives.
    enriched.setdefault("cwd", str(Path.cwd().resolve()))
    return enriched


def current_argv() -> list[str]:
    env = os.environ.get("MELOS_CLI_ARGV")
    if env:
        return env.split("\x1f")
    return sys.argv[1:]
