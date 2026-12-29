"""Optional job notifications from ~/.config/bubo/notify.toml.

Off by default. No secrets are committed. The file may name a generic webhook
URL and/or a shell command hook. Events: done, failed, worker_died.
"""

from __future__ import annotations

import json
import os
import subprocess
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from melos.paths import config_path


def notify_config_path() -> Path:
    return config_path().parent / "notify.toml"


def read_notify_config() -> dict[str, Any]:
    path = notify_config_path()
    data: dict[str, Any] = {
        "enabled": False,
        "webhook_url": "",
        "command": "",
    }
    if not path.is_file():
        return data
    try:
        from melos.paths import _parse_toml

        loaded = _parse_toml(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return data
    if isinstance(loaded.get("enabled"), bool):
        data["enabled"] = loaded["enabled"]
    elif str(loaded.get("enabled", "")).lower() in {"1", "true", "yes"}:
        data["enabled"] = True
    if isinstance(loaded.get("webhook_url"), str):
        data["webhook_url"] = loaded["webhook_url"].strip()
    if isinstance(loaded.get("command"), str):
        data["command"] = loaded["command"].strip()
    return data


def send_notification(event: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg = read_notify_config()
    result = {"enabled": bool(cfg.get("enabled")), "event": event, "sent": False, "errors": []}
    if not cfg.get("enabled"):
        return result
    body = {"event": event, **(payload or {})}
    url = str(cfg.get("webhook_url") or "")
    if url:
        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                resp.read()
            result["sent"] = True
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
            result["errors"].append(f"webhook: {exc}")
    command = str(cfg.get("command") or "")
    if command:
        env = dict(os.environ)
        env["MELOS_NOTIFY_EVENT"] = event
        env["MELOS_NOTIFY_JSON"] = json.dumps(body)
        try:
            subprocess.run(command, shell=True, check=False, env=env, timeout=15)
            result["sent"] = True
        except (OSError, subprocess.TimeoutExpired) as exc:
            result["errors"].append(f"command: {exc}")
    return result
