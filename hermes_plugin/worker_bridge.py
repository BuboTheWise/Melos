"""Optional LAN/tailnet GPU worker HTTP bridge for Hermes Melos plugin.

Reads peer worker configuration from ~/.hermes/melos-workers.json (git-ignored,
never committed, OPS-3) or an explicit worker_url + MELOS_WORKER_TOKEN env var.
Falls back cleanly to local execution when no worker is configured or reachable.
"""

from __future__ import annotations

import ipaddress
import json
import os
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable

from melos.orchestrator import DEFAULT_ROSTER_PATH, load_workers_roster, probe_worker, rank_workers

HttpPostFn = Callable[[str, dict[str, Any], dict[str, str], float], tuple[int, dict[str, Any]]]


def is_allowed_worker_url(url: str) -> bool:
    """Allow HTTPS anywhere, or HTTP only on loopback / private LAN / tailnet hosts."""
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme == "https":
        return bool(parsed.hostname)
    if parsed.scheme != "http" or not parsed.hostname:
        return False
    host = parsed.hostname.lower()
    if host in {"localhost", "127.0.0.1", "::1"}:
        return True
    if host.endswith((".local", ".internal", ".lan", ".home.arpa", ".ts.net")):
        return True
    try:
        ip = ipaddress.ip_address(host)
        return ip.is_private or ip.is_loopback or ip.is_link_local
    except ValueError:
        return False


def _default_post(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str],
    timeout_s: float,
) -> tuple[int, dict[str, Any]]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", **headers},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        body = resp.read().decode("utf-8", errors="ignore")
        return int(resp.status), json.loads(body) if body.strip() else {}


class WorkerBridge:
    """Thin HTTP bridge to a local/LAN GPU worker with automatic local fallback."""

    def __init__(
        self,
        *,
        worker_url: str | None = None,
        roster_path: str | Path | None = None,
        token_env: str = "MELOS_WORKER_TOKEN",
        timeout_s: float = 5.0,
        http_post: HttpPostFn | None = None,
        probe_fn: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    ) -> None:
        self.worker_url = (worker_url or "").strip()
        self.roster_path = Path(roster_path) if roster_path is not None else DEFAULT_ROSTER_PATH
        self.token_env = token_env
        self.timeout_s = timeout_s
        self._http_post = http_post or _default_post
        self._probe_fn = probe_fn or probe_worker

    def _resolve_target_url(self) -> tuple[str | None, str | None]:
        if self.worker_url:
            if not is_allowed_worker_url(self.worker_url):
                return None, "worker_url rejected (non-HTTPS public URL)"
            return self.worker_url.rstrip("/"), "explicit-worker"

        try:
            roster = load_workers_roster(self.roster_path)
        except (ValueError, OSError):
            return None, None
        if not roster:
            return None, None

        for w in rank_workers(list(roster.get("workers") or [])):
            url = str(w.get("worker_url") or "").strip()
            if not url or not is_allowed_worker_url(url):
                continue
            probe = self._probe_fn(w)
            if probe.get("available"):
                return url.rstrip("/"), str(w.get("id", "remote-worker"))
        return None, None

    def dispatch_render(self, job_payload: dict[str, Any]) -> dict[str, Any] | None:
        """Attempt remote render dispatch; returns None to trigger local fallback."""
        url, worker_id = self._resolve_target_url()
        if not url:
            return None

        headers: dict[str, str] = {}
        token = os.environ.get(self.token_env, "").strip()
        if token:
            headers["Authorization"] = f"Bearer {token}"

        try:
            status, body = self._http_post(
                f"{url}/render",
                job_payload,
                headers,
                self.timeout_s,
            )
            if status == 200 and isinstance(body, dict) and body.get("ok"):
                body.setdefault("executed_on", worker_id or "remote-worker")
                body.setdefault("remote", True)
                return body
        except (urllib.error.URLError, TimeoutError, OSError, ValueError, json.JSONDecodeError):
            return None
        return None

    def status(self) -> dict[str, Any]:
        """Report configured worker availability without leaking secrets."""
        try:
            roster = load_workers_roster(self.roster_path)
        except (ValueError, OSError) as exc:
            return {"roster_present": True, "error": str(exc), "workers": []}
        if not roster:
            return {"roster_present": False, "workers": []}

        rows = []
        for w in rank_workers(list(roster.get("workers") or [])):
            probe = self._probe_fn(w)
            rows.append(
                {
                    "id": str(w.get("id", "")),
                    "backend": str(w.get("backend", "cpu")),
                    "vram_gb": float(w.get("vram_gb", 0.0)),
                    "available": bool(probe.get("available", False)),
                    "reason": str(probe.get("reason", "")),
                }
            )
        return {"roster_present": True, "workers": rows}
