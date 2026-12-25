"""Declarative plugin.yaml loader and schema validator (stdlib-only fallback)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

REQUIRED_TOOLS = (
    "music_render",
    "music_validate",
    "music_doctor",
    "music_library",
    "music_status",
    "music_job",
    "music_jobs",
    "music_cancel",
)

PLUGIN_DIR = Path(__file__).resolve().parent
DEFAULT_MANIFEST_PATH = PLUGIN_DIR / "plugin.yaml"


def _parse_scalar(val: str) -> Any:
    s = val.strip()
    if s in ("[]",):
        return []
    if s in ("{}",):
        return {}
    if s.lower() == "true":
        return True
    if s.lower() == "false":
        return False
    if s.startswith('"') and s.endswith('"'):
        return s[1:-1]
    if s.startswith("'") and s.endswith("'"):
        return s[1:-1]
    try:
        return int(s)
    except ValueError:
        pass
    try:
        return float(s)
    except ValueError:
        pass
    return s


def _parse_simple_yaml(text: str) -> dict[str, Any]:
    """Minimal stdlib YAML parser covering Melos plugin.yaml without PyYAML."""
    try:
        import yaml  # type: ignore[import-not-found]
        loaded = yaml.safe_load(text)
        if isinstance(loaded, dict):
            return loaded
    except ImportError:
        pass

    lines = [
        raw
        for raw in text.splitlines()
        if raw.strip() and not raw.lstrip().startswith("#")
    ]
    root: dict[str, Any] = {}
    stack: list[tuple[int, Any]] = [(-1, root)]

    for idx, raw in enumerate(lines):
        indent = len(raw) - len(raw.lstrip(" "))
        stripped = raw.strip()

        while len(stack) > 1 and indent <= stack[-1][0]:
            stack.pop()
        parent = stack[-1][1]

        if stripped.startswith("- "):
            item_text = stripped[2:].strip()
            if not isinstance(parent, list):
                continue
            if ":" in item_text:
                k, _, v = item_text.partition(":")
                obj: dict[str, Any] = {k.strip(): _parse_scalar(v) if v.strip() else {}}
                parent.append(obj)
                stack.append((indent + 1, obj))
            else:
                parent.append(_parse_scalar(item_text))
        elif ":" in stripped:
            k, _, v = stripped.partition(":")
            key = k.strip()
            v_str = v.strip()
            if v_str:
                if isinstance(parent, dict):
                    parent[key] = _parse_scalar(v_str)
            else:
                # Look ahead to see if next non-empty line is a list item
                next_is_list = False
                if idx + 1 < len(lines):
                    nxt = lines[idx + 1]
                    nxt_indent = len(nxt) - len(nxt.lstrip(" "))
                    if nxt_indent > indent and nxt.strip().startswith("- "):
                        next_is_list = True
                container: Any = [] if next_is_list else {}
                if isinstance(parent, dict):
                    parent[key] = container
                stack.append((indent, container))
    return root


def load_plugin_manifest(path: str | Path | None = None) -> dict[str, Any]:
    """Load hermes_plugin/plugin.yaml into a Python dictionary."""
    p = Path(path) if path is not None else DEFAULT_MANIFEST_PATH
    return _parse_simple_yaml(p.read_text(encoding="utf-8"))


def validate_plugin_manifest(manifest: dict[str, Any]) -> list[str]:
    """Validate Hermes public plugin contract requirements (LIC-3, FR-10..FR-12)."""
    errors: list[str] = []
    if not isinstance(manifest, dict):
        return ["manifest must be a mapping"]

    for req in ("name", "version", "provides_tools", "config_schema", "requires_env"):
        if req not in manifest:
            errors.append(f"missing required field '{req}'")

    tools = manifest.get("provides_tools")
    if not isinstance(tools, list):
        errors.append("provides_tools must be a list")
    else:
        missing = [t for t in REQUIRED_TOOLS if t not in tools]
        if missing:
            errors.append(f"provides_tools missing required tools: {', '.join(missing)}")

    deps = manifest.get("dependencies", [])
    if deps:
        errors.append(f"LIC-3 violation: plugin must have zero third-party plugin dependencies, got {deps}")

    if not isinstance(manifest.get("config_schema"), dict):
        errors.append("config_schema must be an object")

    if not isinstance(manifest.get("requires_env"), list):
        errors.append("requires_env must be a list")

    return errors
