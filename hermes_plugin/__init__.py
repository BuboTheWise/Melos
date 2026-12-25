"""Self-contained native Hermes Agent plugin for Melos.

Zero third-party plugin runtime dependencies beyond Melos and Hermes public
contracts (LIC-3). Never modifies ~/.hermes/hermes-agent.
"""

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
]
