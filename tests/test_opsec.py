"""Repo-wide OPSEC and song-agnosticism hygiene test."""

from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

FORBIDDEN_PATTERNS = [
    re.compile(r"/home/(?!<user>)\w+", re.IGNORECASE),
    re.compile(r"\b(?:192\.168\.\d+\.\d+|10\.\d+\.\d+\.\d+)\b"),
    re.compile(r"pithos-music", re.IGNORECASE),
    re.compile(r"\b(?:cthugha|glaux|otus|nyarlathotep|yog-sothoth)\b", re.IGNORECASE),
]

SCAN_DIRS = ("src", "tests", "skills", "docs", "hermes_plugin", "agent-tests")
SCAN_FILES = ("README.md", "AGENTS.md", "pyproject.toml")


def test_repo_wide_opsec_clean() -> None:
    self_path = Path(__file__).resolve()
    files: list[Path] = [REPO_ROOT / f for f in SCAN_FILES if (REPO_ROOT / f).exists()]
    for d in SCAN_DIRS:
        p = REPO_ROOT / d
        if p.exists():
            files.extend(
                x
                for x in p.rglob("*")
                if x.is_file()
                and x.suffix in {".py", ".md", ".toml", ".json", ".yaml", ".js", ".css"}
                and "results" not in x.parts
            )

    violations: list[str] = []
    for f in files:
        if f.resolve() == self_path:
            continue
        text = f.read_text(encoding="utf-8", errors="ignore")
        for pat in FORBIDDEN_PATTERNS:
            m = pat.search(text)
            if m:
                violations.append(f"{f.relative_to(REPO_ROOT)}: matched '{m.group(0)}'")

    assert violations == [], "OPSEC violations found:\n" + "\n".join(violations)
