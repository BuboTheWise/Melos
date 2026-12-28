"""Shared ui-state/1 and ui-event/1 primitives. Standard library only."""

from __future__ import annotations

import json
import sys
import threading
import time
import uuid
from contextlib import contextmanager
from contextvars import ContextVar, Token
from pathlib import Path
from typing import Any, Callable, Iterator

SCHEMA_STATE = "ui-state/1"
SCHEMA_EVENT = "ui-event/1"
APP = "melos"
STATUSES = ("queued", "running", "passed", "failed", "reused")
STEP_IDS = ("validate", "produce", "verify")
EVENT_TYPES = ("run_started", "item", "run_finished")
EVENT_STEPS = ("validate", "produce", "verify")

_WRITER: ContextVar["EventWriter | None"] = ContextVar("melos_ui_event_writer", default=None)

DEFAULT_ARTIFACTS: dict[str, Any] = {
    "manifest": None,
    "contact_sheet": None,
    "final": None,
    "review": None,
    "history": [],
}
DEFAULT_OPTIONS: dict[str, Any] = {
    "device": "auto",
    "critic": False,
    "no_separate": False,
    "allow_best_effort": False,
}
DEFAULT_RUN: dict[str, Any] = {
    "run_id": None,
    "step": None,
    "status": "queued",
    "cancelled": False,
    "elapsed_s": 0,
    "eta_s": None,
    "completed": 0,
    "total": 0,
    "exit_code": None,
    "item_ids": [],
}


def make_item(
    id: str,
    *,
    label: str | None = None,
    section: str = "",
    stage: str = "produce",
    status: str = "queued",
    duration_s: float | None = None,
    attempt: int | None = None,
    seed: int | None = None,
    artifact: str | None = None,
    error: str | None = None,
) -> dict[str, Any]:
    item_id = str(id)
    return {
        "id": item_id,
        "label": item_id if label is None else str(label),
        "section": section,
        "stage": stage,
        "status": status,
        "duration_s": duration_s,
        "attempt": attempt,
        "seed": seed,
        "artifact": artifact,
        "error": error,
    }


def _copy_defaults(defaults: dict[str, Any], provided: dict[str, Any] | None) -> dict[str, Any]:
    merged = json.loads(json.dumps(defaults))
    if provided:
        merged.update(provided)
    return merged


def make_state(
    project: dict[str, Any],
    steps: list[dict[str, Any]],
    items: list[dict[str, Any]],
    active_step: str,
    *,
    artifacts: dict[str, Any] | None = None,
    options: dict[str, Any] | None = None,
    warnings: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "schema": SCHEMA_STATE,
        "app": APP,
        "project": dict(project),
        "active_step": active_step,
        "steps": [dict(step) for step in steps],
        "items": [dict(item) for item in items],
        "run": json.loads(json.dumps(DEFAULT_RUN)),
        "artifacts": _copy_defaults(DEFAULT_ARTIFACTS, artifacts),
        "options": _copy_defaults(DEFAULT_OPTIONS, options),
        "warnings": list(warnings or []),
    }


def validate_state(state: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(state, dict):
        raise ValueError("state must be an object")
    if state.get("schema") != SCHEMA_STATE:
        raise ValueError(f"schema must be {SCHEMA_STATE}")
    if state.get("app") != APP:
        raise ValueError(f"app must be {APP}")
    for key in ("project", "active_step", "steps", "items", "run", "artifacts", "options", "warnings"):
        if key not in state:
            raise ValueError(f"missing field: {key}")
    steps = state["steps"]
    if not isinstance(steps, list) or not steps:
        raise ValueError("steps must be a non-empty list")
    step_ids: list[str] = []
    for step in steps:
        if not isinstance(step, dict) or "id" not in step:
            raise ValueError("each step must be an object with an id")
        if step.get("status") not in STATUSES:
            raise ValueError(f"invalid step status: {step.get('status')}")
        step_ids.append(str(step["id"]))
    if state["active_step"] not in step_ids:
        raise ValueError("active_step must be one of the step ids")
    items = state["items"]
    if not isinstance(items, list):
        raise ValueError("items must be a list")
    seen: set[str] = set()
    for item in items:
        if not isinstance(item, dict) or "id" not in item:
            raise ValueError("each item must be an object with an id")
        item_id = str(item["id"])
        if item_id in seen:
            raise ValueError(f"duplicate item id: {item_id}")
        seen.add(item_id)
        if item.get("status") not in STATUSES:
            raise ValueError(f"invalid item status: {item.get('status')}")
    run = state["run"]
    if not isinstance(run, dict) or run.get("status") not in STATUSES:
        raise ValueError("invalid run status")
    return state


def _item_map(state: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {str(item["id"]): item for item in state.get("items") or []}


def _recount(state: dict[str, Any]) -> None:
    run = state["run"]
    ids = [str(x) for x in run.get("item_ids") or []]
    run["item_ids"] = ids
    run["total"] = len(ids)
    items = _item_map(state)
    run["completed"] = sum(
        1 for item_id in ids if items.get(item_id, {}).get("status") in {"passed", "failed", "reused"}
    )


def _set_step_status(state: dict[str, Any], step: str | None, status: str) -> None:
    if not step:
        return
    for entry in state.get("steps") or []:
        if entry.get("id") == step:
            entry["status"] = status
            return


def apply_event(state: dict[str, Any], event: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(event, dict):
        return state
    event_type = event.get("type")
    run = state.setdefault("run", json.loads(json.dumps(DEFAULT_RUN)))
    if event_type != "run_started" and event.get("run_id") != run.get("run_id"):
        return state

    if event_type == "run_started":
        if event.get("run_id") != run.get("run_id"):
            fresh = json.loads(json.dumps(DEFAULT_RUN))
            fresh["run_id"] = event.get("run_id")
            fresh["step"] = event.get("step")
            state["run"] = fresh
            run = state["run"]
        item_ids = [str(x) for x in (event.get("item_ids") or [])]
        if item_ids:
            run["item_ids"] = item_ids
            items = _item_map(state)
            for item_id in item_ids:
                if item_id in items:
                    items[item_id]["status"] = "queued"
        run["status"] = "running"
    elif event_type == "item":
        payload = event.get("item") or {}
        item_id = str(payload.get("id") or "")
        if not item_id:
            return state
        items = _item_map(state)
        if item_id not in items:
            state["items"].append(
                make_item(
                    item_id,
                    stage=str(payload.get("stage") or "produce"),
                    status=str(payload.get("status") or "queued"),
                    attempt=payload.get("attempt"),
                    seed=payload.get("seed"),
                    artifact=payload.get("artifact"),
                    error=payload.get("error"),
                )
            )
        else:
            item = items[item_id]
            item["status"] = payload.get("status")
            item["stage"] = payload.get("stage")
            item["error"] = payload.get("error")
            if payload.get("attempt") is not None:
                item["attempt"] = payload.get("attempt")
            if payload.get("seed") is not None:
                item["seed"] = payload.get("seed")
            if payload.get("artifact") is not None:
                item["artifact"] = payload.get("artifact")
    elif event_type == "run_finished":
        run["exit_code"] = event.get("exit_code")
        run["cancelled"] = bool(event.get("cancelled"))
        run["status"] = "passed" if event.get("exit_code") == 0 else "failed"
        items = _item_map(state)
        for item_id in list(run.get("item_ids") or []):
            item = items.get(str(item_id))
            if item and item.get("status") == "running":
                item["status"] = "failed"
                item["error"] = "cancelled" if run["cancelled"] else "run ended before item finished"
        if event.get("exit_code") == 0:
            existing = {str(item["id"]): item for item in state.get("items") or []}
            run["item_ids"] = [
                str(item_id)
                for item_id in (run.get("item_ids") or [])
                if str(item_id) in existing and existing[str(item_id)].get("status") != "queued"
            ]
    else:
        return state

    if event.get("elapsed_s") is not None:
        run["elapsed_s"] = event.get("elapsed_s")
    if "eta_s" in event:
        run["eta_s"] = event.get("eta_s")
    _recount(state)
    _set_step_status(state, event.get("step") or run.get("step"), run["status"])
    return state


class EventWriter:
    def __init__(
        self,
        path: str | Path,
        step: str,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.path = Path(path)
        self.step = step
        self.clock = clock
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text("", encoding="utf-8")
        self.run_id = uuid.uuid4().hex[:16]
        self.seq = 0
        self._lock = threading.Lock()
        self._t0 = float(self.clock())
        self._item_starts: dict[str, float] = {}
        self._durations: list[float] = []
        self._done: set[str] = set()
        self._targets: list[str] = []
        self._disabled = False

    def emit(
        self,
        type: str,
        *,
        item: dict[str, Any] | None = None,
        item_ids: list[str] | None = None,
        exit_code: int | None = None,
        cancelled: bool = False,
        message: str | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            now = float(self.clock())
            elapsed = max(0.0, now - self._t0)
            if type == "run_started" and item_ids:
                self._targets = [str(x) for x in item_ids]
            if type == "item" and item:
                item_id = str(item.get("id") or "")
                status = item.get("status")
                if item_id and status == "running" and item_id not in self._item_starts:
                    self._item_starts[item_id] = now
                if item_id and status in {"passed", "failed"} and item_id not in self._done:
                    started = self._item_starts.get(item_id, now)
                    self._durations.append(max(0.0, now - started))
                    self._durations = self._durations[-5:]
                    self._done.add(item_id)
                if item_id and status == "reused":
                    self._done.add(item_id)
            eta: float | None
            if type == "run_finished":
                eta = 0 if exit_code == 0 else None
            elif not self._durations:
                eta = None
            else:
                remaining = [item_id for item_id in self._targets if item_id not in self._done]
                eta = (sum(self._durations) / len(self._durations)) * len(remaining)
            self.seq += 1
            event = {
                "schema": SCHEMA_EVENT,
                "app": APP,
                "run_id": self.run_id,
                "seq": self.seq,
                "type": type,
                "step": self.step,
                "elapsed_s": round(elapsed, 3),
                "eta_s": None if eta is None else round(float(eta), 3),
                "item_ids": list(item_ids or []),
                "item": item,
                "exit_code": exit_code,
                "cancelled": bool(cancelled),
                "message": message,
            }
            if not self._disabled:
                try:
                    with self.path.open("a", encoding="utf-8") as handle:
                        handle.write(json.dumps(event, ensure_ascii=True) + "\n")
                        handle.flush()
                except OSError as exc:
                    self._disabled = True
                    print(f"[melos] progress event write failed: {exc}", file=sys.stderr, flush=True)
            return event


class EventReader:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.offset = 0
        self.warnings: list[str] = []

    def poll(self) -> list[dict[str, Any]]:
        if not self.path.is_file():
            return []
        try:
            size = self.path.stat().st_size
        except OSError as exc:
            self.warnings.append(f"cannot stat event file: {exc}")
            return []
        if size < self.offset:
            self.offset = 0
        try:
            with self.path.open("rb") as handle:
                handle.seek(self.offset)
                chunk = handle.read()
        except OSError as exc:
            self.warnings.append(f"cannot read event file: {exc}")
            return []
        if not chunk:
            return []
        last_nl = chunk.rfind(b"\n")
        if last_nl < 0:
            return []
        complete = chunk[: last_nl + 1]
        self.offset += len(complete)
        events: list[dict[str, Any]] = []
        pos = self.offset - len(complete)
        for raw in complete.split(b"\n")[:-1]:
            line_offset = pos
            pos += len(raw) + 1
            if not raw.strip():
                continue
            try:
                text = raw.decode("utf-8")
            except UnicodeDecodeError:
                self.warnings.append(f"invalid UTF-8 at byte {line_offset}")
                continue
            try:
                obj = json.loads(text)
            except ValueError:
                self.warnings.append(f"invalid JSON at byte {line_offset}")
                continue
            if not isinstance(obj, dict):
                self.warnings.append(f"event is not an object at byte {line_offset}")
                continue
            if obj.get("schema") != SCHEMA_EVENT or obj.get("app") != APP:
                self.warnings.append(f"wrong schema or app at byte {line_offset}")
                continue
            if obj.get("type") not in EVENT_TYPES:
                self.warnings.append(f"unknown event type at byte {line_offset}")
                continue
            events.append(obj)
        return events


@contextmanager
def event_session(path: str | Path, step: str) -> Iterator[EventWriter]:
    writer = EventWriter(path, step)
    token: Token[EventWriter | None] = _WRITER.set(writer)
    try:
        yield writer
    finally:
        _WRITER.reset(token)


def current_writer() -> EventWriter | None:
    return _WRITER.get()


def emit_item(
    id: str,
    status: str,
    *,
    stage: str,
    attempt: int | None = None,
    seed: int | None = None,
    artifact: str | None = None,
    error: str | None = None,
) -> None:
    writer = current_writer()
    if writer is None:
        return
    writer.emit(
        "item",
        item={
            "id": str(id),
            "status": status,
            "stage": stage,
            "attempt": attempt,
            "seed": seed,
            "artifact": artifact,
            "error": error,
        },
    )


def emit_targets(item_ids: list[str]) -> None:
    writer = current_writer()
    if writer is None:
        return
    writer.emit("run_started", item_ids=[str(x) for x in item_ids])
