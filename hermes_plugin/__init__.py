"""Self-contained native Hermes Agent plugin for Melos.

Zero third-party plugin runtime dependencies beyond Melos and Hermes public
contracts (LIC-3). Never modifies ~/.hermes/hermes-agent.
"""

import inspect
import json
from pathlib import Path
from typing import Any, Callable

from hermes_plugin.manifest import REQUIRED_TOOLS, load_plugin_manifest, validate_plugin_manifest
from hermes_plugin.queue import MelosJobQueue
from hermes_plugin.tools import (
    music_cancel,
    music_doctor,
    music_job,
    music_jobs,
    music_library,
    music_render,
    music_status,
    music_validate,
    register_tools,
)


def _tool_schema(name: str, description: str, properties: dict[str, Any], required: list[str]) -> dict[str, Any]:
    return {
        "name": name,
        "description": description,
        "parameters": {
            "type": "object",
            "properties": properties,
            "required": required,
        },
    }


def _wrap(fn: Callable[..., dict[str, Any]]) -> Callable[..., str]:
    def handler(args: dict[str, Any] | None = None, **_kwargs: Any) -> str:
        incoming = dict(args or {})
        try:
            sig = inspect.signature(fn)
            accepted = {
                name
                for name, param in sig.parameters.items()
                if param.kind in (param.POSITIONAL_OR_KEYWORD, param.KEYWORD_ONLY)
            }
            incoming = {k: v for k, v in incoming.items() if k in accepted}
        except (TypeError, ValueError):
            pass
        if fn is music_library and "library_dir" not in incoming:
            incoming["library_dir"] = str(Path.home() / ".hermes" / "melos-library")
        payload = fn(**incoming)
        return json.dumps(payload)

    handler.__name__ = getattr(fn, "__name__", "melos_tool")
    return handler


def register(ctx: Any) -> None:
    """Hermes directory-plugin entrypoint (``register(ctx)``).

    Current Hermes loads user plugins from ``$HERMES_HOME/plugins/<name>/`` and
    calls ``register(ctx)`` (NousResearch/hermes-agent ``hermes_cli/plugins_loader.py``).
    """
    tools = register_tools()
    specs = {
        "music_render": _tool_schema(
            "music_render",
            "Queue a Melos render and return MEDIA lines or a job_id.",
            {
                "job_path": {"type": "string"},
                "out_dir": {"type": "string"},
                "device": {"type": "string"},
                "wait_seconds": {"type": "number"},
            },
            ["job_path"],
        ),
        "music_validate": _tool_schema(
            "music_validate",
            "Validate a melos-job/1 JSON file.",
            {"job_path": {"type": "string"}},
            ["job_path"],
        ),
        "music_doctor": _tool_schema("music_doctor", "Run Melos preflight.", {}, []),
        "music_library": _tool_schema("music_library", "List local Melos renders.", {}, []),
        "music_status": _tool_schema("music_status", "Report Melos backend and queue status.", {}, []),
        "music_job": _tool_schema(
            "music_job",
            "Inspect one Melos render job.",
            {"job_id": {"type": "string"}},
            ["job_id"],
        ),
        "music_jobs": _tool_schema(
            "music_jobs",
            "List Melos render jobs.",
            {"status": {"type": "string"}},
            [],
        ),
        "music_cancel": _tool_schema(
            "music_cancel",
            "Cancel a Melos render job.",
            {"job_id": {"type": "string"}},
            ["job_id"],
        ),
    }
    register_tool = getattr(ctx, "register_tool", None)
    if not callable(register_tool):
        return
    for name, fn in tools.items():
        spec = specs[name]
        register_tool(
            name=name,
            toolset="melos",
            schema=spec,
            handler=_wrap(fn),
            description=spec["description"],
        )
from hermes_plugin.worker_bridge import WorkerBridge

__all__ = [
    "REQUIRED_TOOLS",
    "MelosJobQueue",
    "WorkerBridge",
    "load_plugin_manifest",
    "validate_plugin_manifest",
    "music_render",
    "music_validate",
    "music_doctor",
    "music_library",
    "music_status",
    "music_job",
    "music_jobs",
    "music_cancel",
    "register_tools",
    "register",
]
