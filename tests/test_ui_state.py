"""ui-state/1 and ui-event/1 primitives."""

from __future__ import annotations

from pathlib import Path

import pytest

from melos.ui_state import (
    EventReader,
    EventWriter,
    apply_event,
    make_item,
    make_state,
    validate_state,
)


def _state() -> dict:
    return make_state(
        {
            "name": "01-demo",
            "input": "/tmp/job.json",
            "out_dir": "/tmp/job_produce",
            "hardware_profile": "auto",
        },
        [
            {"number": 1, "id": "validate", "label": "Validate job", "status": "queued"},
            {"number": 2, "id": "produce", "label": "Produce: render, QA, retry", "status": "queued"},
            {"number": 3, "id": "verify", "label": "Verify provenance", "status": "queued"},
        ],
        [make_item("attempt-01", duration_s=4, seed=11)],
        "produce",
    )


def test_validate_rejects_bad_status() -> None:
    state = _state()
    state["items"][0]["status"] = "done"
    with pytest.raises(ValueError):
        validate_state(state)


def test_event_round_trip_partial_and_truncate(tmp_path: Path) -> None:
    path = tmp_path / "events.jsonl"
    writer = EventWriter(path, "produce")
    writer.emit("run_started")
    writer.emit(
        "item",
        item={
            "id": "attempt-01",
            "status": "running",
            "stage": "produce",
            "attempt": 1,
            "seed": 11,
            "artifact": None,
            "error": None,
        },
    )
    reader = EventReader(path)
    first = reader.poll()
    assert [e["type"] for e in first] == ["run_started", "item"]
    with path.open("ab") as handle:
        handle.write(b'{"schema":"ui-event/1"')
    assert reader.poll() == []
    with path.open("ab") as handle:
        handle.write(
            b',"app":"melos","run_id":"%s","seq":3,"type":"run_finished","step":"produce","elapsed_s":1,"eta_s":0,"item_ids":[],"item":null,"exit_code":0,"cancelled":false,"message":null}\n'
            % writer.run_id.encode()
        )
    finished = reader.poll()
    assert finished and finished[0]["type"] == "run_finished"
    path.write_text("", encoding="utf-8")
    writer2 = EventWriter(path, "produce")
    writer2.emit("run_started")
    again = reader.poll()
    assert again and again[0]["type"] == "run_started"


def test_reader_skips_malformed_lines(tmp_path: Path) -> None:
    path = tmp_path / "events.jsonl"
    path.write_bytes(b'not-json\n{"schema":"ui-event/1","app":"melos","type":"nope"}\n')
    reader = EventReader(path)
    assert reader.poll() == []
    assert reader.warnings


def test_apply_start_item_finish_and_cancel() -> None:
    state = _state()
    apply_event(
        state,
        {
            "schema": "ui-event/1",
            "app": "melos",
            "run_id": "abc",
            "seq": 1,
            "type": "run_started",
            "step": "produce",
            "elapsed_s": 0,
            "eta_s": None,
            "item_ids": ["attempt-01"],
            "item": None,
            "exit_code": None,
            "cancelled": False,
            "message": None,
        },
    )
    assert state["run"]["status"] == "running"
    assert state["items"][0]["status"] == "queued"
    apply_event(
        state,
        {
            "schema": "ui-event/1",
            "app": "melos",
            "run_id": "abc",
            "seq": 2,
            "type": "item",
            "step": "produce",
            "elapsed_s": 1,
            "eta_s": None,
            "item_ids": [],
            "item": {
                "id": "attempt-01",
                "status": "running",
                "stage": "produce",
                "attempt": 1,
                "seed": 11,
                "artifact": None,
                "error": None,
            },
            "exit_code": None,
            "cancelled": False,
            "message": None,
        },
    )
    apply_event(
        state,
        {
            "schema": "ui-event/1",
            "app": "melos",
            "run_id": "abc",
            "seq": 3,
            "type": "run_finished",
            "step": "produce",
            "elapsed_s": 2,
            "eta_s": None,
            "item_ids": [],
            "item": None,
            "exit_code": 130,
            "cancelled": True,
            "message": None,
        },
    )
    assert state["run"]["status"] == "failed"
    assert state["run"]["cancelled"] is True
    assert state["items"][0]["status"] == "failed"
    assert state["items"][0]["error"] == "cancelled"
    assert state["run"]["completed"] == 1


def test_eta_uses_last_five_and_skips_reused(tmp_path: Path) -> None:
    path = tmp_path / "events.jsonl"
    clock = {"t": 0.0}

    def now() -> float:
        return clock["t"]

    writer = EventWriter(path, "produce", clock=now)
    writer.emit("run_started", item_ids=["a", "b", "c", "d", "e", "f", "g"])
    assert writer.emit("item", item={"id": "a", "status": "running", "stage": "produce"})["eta_s"] is None
    clock["t"] = 10
    writer.emit("item", item={"id": "a", "status": "passed", "stage": "produce"})
    clock["t"] = 11
    writer.emit("item", item={"id": "b", "status": "reused", "stage": "produce"})
    event = None
    for idx, item_id in enumerate(["c", "d", "e", "f"], start=1):
        clock["t"] = 11 + idx * 10
        writer.emit("item", item={"id": item_id, "status": "running", "stage": "produce"})
        clock["t"] += 10
        event = writer.emit("item", item={"id": item_id, "status": "failed", "stage": "produce"})
    assert event is not None
    assert event["eta_s"] == 10
