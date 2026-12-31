"""Mode C: Adaptive Orchestrator and Kanban Fan-Out (melos-workers/1).

Every host running Melos can execute the entire pipeline locally. When a local
git-ignored worker roster (~/.hermes/melos-workers.json) exists, Melos probes
configured peer GPU workers in priority order and fans multi-variant sweep
tasks out to idle peers—falling back silently to 100% local execution when no
roster exists or all workers are busy/unreachable.
"""

from __future__ import annotations

import json
import subprocess
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable

WORKERS_SCHEMA = "melos-workers/1"
DEFAULT_ROSTER_PATH = Path.home() / ".hermes" / "melos-workers.json"
VALID_BACKENDS = frozenset({"cuda", "rocm", "xpu", "cpu", "vulkan"})
VALID_BUSY_CHECK_TYPES = frozenset({"ollama_ps", "http", "command"})

HttpGetFn = Callable[[str, float], tuple[int, str]]
RunCmdFn = Callable[[list[str], float], int]
ProbeFn = Callable[[dict[str, Any]], dict[str, Any]]


def _default_http_get(url: str, timeout_s: float) -> tuple[int, str]:
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return int(resp.status), resp.read().decode("utf-8", errors="ignore")


def _default_run_cmd(cmd: list[str], timeout_s: float) -> int:
    proc = subprocess.run(
        cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        timeout=timeout_s,
        check=False,
    )
    return int(proc.returncode)


def validate_workers_roster(data: dict[str, Any]) -> list[str]:
    """Validate a melos-workers/1 roster dictionary and return error strings."""
    errors: list[str] = []
    if not isinstance(data, dict):
        return ["roster must be a JSON object"]

    if data.get("schema") != WORKERS_SCHEMA:
        errors.append(f"schema must be '{WORKERS_SCHEMA}', got '{data.get('schema')}'")

    orch = data.get("orchestrator")
    if orch is not None:
        if not isinstance(orch, dict):
            errors.append("orchestrator must be an object")
        else:
            b = orch.get("backend")
            if b is not None and b not in VALID_BACKENDS:
                errors.append(f"orchestrator.backend '{b}' invalid; expected one of {sorted(VALID_BACKENDS)}")

    workers = data.get("workers")
    if not isinstance(workers, list):
        errors.append("workers must be a list")
        return errors

    seen_ids: set[str] = set()
    for idx, w in enumerate(workers):
        label = f"workers[{idx}]"
        if not isinstance(w, dict):
            errors.append(f"{label} must be an object")
            continue
        wid = w.get("id")
        if not isinstance(wid, str) or not wid.strip():
            errors.append(f"{label}.id must be a non-empty string")
        elif wid in seen_ids:
            errors.append(f"duplicate worker id '{wid}'")
        else:
            seen_ids.add(wid)

        backend = w.get("backend")
        if backend not in VALID_BACKENDS:
            errors.append(f"{label}.backend '{backend}' invalid; expected one of {sorted(VALID_BACKENDS)}")

        vram = w.get("vram_gb", 0)
        if not isinstance(vram, (int, float)) or isinstance(vram, bool) or float(vram) < 0:
            errors.append(f"{label}.vram_gb must be a non-negative number")

        prio = w.get("priority")
        if prio is not None and (not isinstance(prio, (int, float)) or isinstance(prio, bool)):
            errors.append(f"{label}.priority must be a number")

        bc = w.get("busy_check")
        if bc is not None:
            if not isinstance(bc, dict):
                errors.append(f"{label}.busy_check must be an object")
            elif bc.get("type") not in VALID_BUSY_CHECK_TYPES:
                errors.append(
                    f"{label}.busy_check.type '{bc.get('type')}' invalid; "
                    f"expected one of {sorted(VALID_BUSY_CHECK_TYPES)}"
                )

    return errors


def load_workers_roster(roster_path: str | Path | None = None) -> dict[str, Any] | None:
    """Load and validate ~/.hermes/melos-workers.json; returns None if missing."""
    path = Path(roster_path) if roster_path is not None else DEFAULT_ROSTER_PATH
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    errors = validate_workers_roster(data)
    if errors:
        raise ValueError("Invalid workers roster: " + "; ".join(errors))
    return data


def _backend_tier(worker: dict[str, Any]) -> int:
    backend = str(worker.get("backend", "cpu")).lower()
    vram = float(worker.get("vram_gb", 0.0))
    if backend == "cuda" and vram >= 24.0:
        return 0
    if backend == "cuda":
        return 1
    if backend == "rocm":
        return 2
    if backend == "xpu":
        return 3
    return 4


def rank_workers(workers: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Order workers by explicit priority (lower wins), then backend tier & VRAM."""
    def _sort_key(w: dict[str, Any]) -> tuple[int, float, int, float, str]:
        has_prio = 0 if w.get("priority") is not None else 1
        prio = float(w.get("priority", 1000.0))
        return (
            has_prio,
            prio,
            _backend_tier(w),
            -float(w.get("vram_gb", 0.0)),
            str(w.get("id", "")),
        )

    return sorted(workers, key=_sort_key)


def probe_worker(
    worker: dict[str, Any],
    *,
    timeout_s: float = 2.0,
    http_get: HttpGetFn | None = None,
    run_cmd: RunCmdFn | None = None,
) -> dict[str, Any]:
    """Probe whether a peer worker is reachable and idle. Never raises."""
    wid = str(worker.get("id", "unknown"))
    bc = worker.get("busy_check")
    if not isinstance(bc, dict):
        return {"id": wid, "available": True, "reason": "no busy_check configured"}

    btype = bc.get("type")
    get_fn = http_get or _default_http_get
    cmd_fn = run_cmd or _default_run_cmd

    try:
        if btype == "ollama_ps":
            base = str(bc.get("url") or worker.get("ollama_url") or "").rstrip("/")
            if not base:
                return {"id": wid, "available": False, "reason": "missing ollama_url"}
            url = base if base.endswith("/api/ps") else f"{base}/api/ps"
            status, body = get_fn(url, timeout_s)
            if status != 200:
                return {"id": wid, "available": False, "reason": f"http {status}"}
            payload = json.loads(body) if body.strip() else {}
            models = payload.get("models") or []
            if models:
                return {"id": wid, "available": False, "reason": f"busy ({len(models)} model(s) loaded)"}
            return {"id": wid, "available": True, "reason": "idle"}

        if btype == "http":
            url = str(bc.get("url") or "")
            if not url:
                return {"id": wid, "available": False, "reason": "missing busy_check.url"}
            status, body = get_fn(url, timeout_s)
            if status != 200:
                return {"id": wid, "available": False, "reason": f"http {status}"}
            if body.strip():
                try:
                    payload = json.loads(body)
                    if isinstance(payload, dict) and payload.get("busy") is True:
                        return {"id": wid, "available": False, "reason": "reported busy"}
                except json.JSONDecodeError:
                    pass
            return {"id": wid, "available": True, "reason": "idle"}

        if btype == "command":
            cmd = bc.get("command")
            if isinstance(cmd, str):
                cmd_list = cmd.split()
            elif isinstance(cmd, list) and all(isinstance(x, str) for x in cmd):
                cmd_list = cmd
            else:
                return {"id": wid, "available": False, "reason": "invalid busy_check.command"}
            rc = cmd_fn(cmd_list, timeout_s)
            if rc == 0:
                return {"id": wid, "available": True, "reason": "idle"}
            return {"id": wid, "available": False, "reason": f"command exited {rc}"}

        return {"id": wid, "available": False, "reason": f"unknown busy_check.type '{btype}'"}
    except (urllib.error.URLError, TimeoutError, OSError, ValueError, json.JSONDecodeError, subprocess.SubprocessError) as exc:
        return {"id": wid, "available": False, "reason": f"unreachable ({type(exc).__name__})"}


def expand_job_tasks(job: dict[str, Any]) -> list[dict[str, Any]]:
    """Expand a melos-job/1 dict into individual (variant_id, seed) execution tasks."""
    job_id = str(job.get("job_id", "job"))
    base_seeds = list(job.get("seeds") or [0])
    variants = job.get("variants") or []
    tasks: list[dict[str, Any]] = []
    if variants:
        for var in variants:
            vid = str(var.get("id", "variant"))
            vseeds = list(var.get("seeds") or base_seeds)
            for s in vseeds:
                tasks.append({"job_id": job_id, "variant_id": vid, "seed": int(s)})
    else:
        for s in base_seeds:
            tasks.append({"job_id": job_id, "variant_id": "default", "seed": int(s)})
    return tasks


def plan_routing(
    job: dict[str, Any],
    *,
    roster_path: str | Path | None = None,
    roster: dict[str, Any] | None = None,
    probe_fn: ProbeFn | None = None,
    max_tasks_per_worker: int | None = None,
) -> dict[str, Any]:
    """Build an Adaptive Orchestrator routing plan for a job.

    - Single-task jobs, missing rosters, or 0 available workers route 100% locally.
    - Multi-task sweeps fan out to idle workers in priority order and fall back
      locally for any remaining tasks (e.g., if max_tasks_per_worker is capped).
    """
    tasks = expand_job_tasks(job)
    loaded = roster if roster is not None else load_workers_roster(roster_path)
    if loaded is not None:
        errs = validate_workers_roster(loaded)
        if errs:
            raise ValueError("Invalid workers roster: " + "; ".join(errs))

    orch_id = str((loaded or {}).get("orchestrator", {}).get("id", "orchestrator-local"))
    orch_backend = str((loaded or {}).get("orchestrator", {}).get("backend", "cpu"))

    def _local_plan(reason: str, probes: list[dict[str, Any]]) -> dict[str, Any]:
        assignments = [
            {
                **t,
                "target": orch_id,
                "backend": orch_backend,
                "remote": False,
                "kanban_card": None,
            }
            for t in tasks
        ]
        return {
            "schema": "melos-routing-plan/1",
            "mode": "local",
            "reason": reason,
            "task_count": len(tasks),
            "remote_task_count": 0,
            "local_task_count": len(tasks),
            "worker_probes": probes,
            "assignments": assignments,
        }

    if loaded is None:
        return _local_plan("no worker roster found; running 100% locally", [])

    if len(tasks) < 2:
        return _local_plan("single quick task; running locally without fan-out", [])

    ranked = rank_workers(list(loaded.get("workers") or []))
    prober = probe_fn or probe_worker
    probes: list[dict[str, Any]] = []
    idle_workers: list[dict[str, Any]] = []

    for w in ranked:
        res = prober(w)
        probes.append(
            {
                "id": str(w.get("id", "")),
                "backend": str(w.get("backend", "cpu")),
                "vram_gb": float(w.get("vram_gb", 0.0)),
                "available": bool(res.get("available", False)),
                "reason": str(res.get("reason", "")),
            }
        )
        if res.get("available"):
            idle_workers.append(w)

    if not idle_workers:
        return _local_plan("all configured workers busy or unreachable; falling back locally", probes)

    assignments: list[dict[str, Any]] = []
    assigned_per_worker: dict[str, int] = {str(w["id"]): 0 for w in idle_workers}
    cursor = 0

    for t in tasks:
        chosen: dict[str, Any] | None = None
        for _ in range(len(idle_workers)):
            cand = idle_workers[cursor % len(idle_workers)]
            cursor += 1
            cid = str(cand["id"])
            if max_tasks_per_worker is None or assigned_per_worker[cid] < max_tasks_per_worker:
                chosen = cand
                assigned_per_worker[cid] += 1
                break

        if chosen is not None:
            assignee = str(chosen.get("kanban_assignee") or chosen["id"])
            assignments.append(
                {
                    **t,
                    "target": str(chosen["id"]),
                    "backend": str(chosen["backend"]),
                    "remote": True,
                    "kanban_card": {
                        "assignee": assignee,
                        "title": f"melos {t['job_id']} {t['variant_id']} seed={t['seed']}",
                        "job_id": t["job_id"],
                        "variant_id": t["variant_id"],
                        "seed": t["seed"],
                    },
                }
            )
        else:
            assignments.append(
                {
                    **t,
                    "target": orch_id,
                    "backend": orch_backend,
                    "remote": False,
                    "kanban_card": None,
                }
            )

    remote_count = sum(1 for a in assignments if a["remote"])
    local_count = len(assignments) - remote_count
    return {
        "schema": "melos-routing-plan/1",
        "mode": "adaptive_fanout" if remote_count > 0 else "local",
        "reason": f"fanned out {remote_count}/{len(tasks)} task(s) across {len(idle_workers)} idle worker(s)",
        "task_count": len(tasks),
        "remote_task_count": remote_count,
        "local_task_count": local_count,
        "worker_probes": probes,
        "assignments": assignments,
    }


def run_qa_loop(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """Closed-loop QA-and-retry engine (see melos.qa_loop.run_qa_loop)."""
    from melos.qa_loop import run_qa_loop as _run

    return _run(*args, **kwargs)
