"""Thin Mitos subclass for the Melos guided path."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from mitos.action import KeyHint, NextAction
from mitos.app import MitosApp
from mitos.engine import TableEngine, next_payload
from mitos.logs import WangpLogParser
from mitos.remedies import Remedy, RemedyRegistry
from mitos.steps import StepModel

from melos.schema import validate_job
from melos.ui_manifest import load_state


def _steps_from_disk(config: dict[str, Any]) -> StepModel:
    source = Path(config["input"])
    out_dir = Path(config["out_dir"])
    validate_done = False
    try:
        import json

        job = json.loads(source.read_text(encoding="utf-8"))
        validate_done = not validate_job(job)
    except (OSError, ValueError):
        validate_done = False
    produce_done = (out_dir / "manifest.json").is_file()
    verify_done = (out_dir / "verify.json").is_file()
    rows = [
        {"id": "validate", "number": 1, "label": "Validate", "status": "done" if validate_done else "pending", "needs_work": not validate_done},
        {"id": "produce", "number": 2, "label": "Produce", "status": "done" if produce_done else "pending", "needs_work": not produce_done},
        {"id": "verify", "number": 3, "label": "Verify", "status": "done" if verify_done else "pending", "needs_work": not verify_done},
    ]
    model = StepModel.from_iterable(rows)
    model.open_on_first_needing_work()
    return model


class MelosAdapter:
    tool = "melos"

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config

    def load_steps(self, snapshot: dict[str, Any] | None = None) -> StepModel:
        return _steps_from_disk(self.config)

    def current_step_id(self) -> str:
        return self.load_steps().active_id or "validate"


def melos_table(snapshot: dict[str, Any], steps: StepModel) -> NextAction:
    active = steps.active()
    step_id = active.id if active else "validate"
    items = snapshot.get("items") or []
    pending = [item for item in items if item.get("status") not in {"passed", "reused"}]
    if step_id == "verify" and not steps.first_needing_work().needs_work:
        return NextAction(
            kind="done",
            step_id="verify",
            title="Done",
            what="Nothing left to run",
            why="Validate, produce, and verify are complete",
            how_many=0,
            command="melos next --json",
            keys=[KeyHint("q", "Detach")],
        )
    labels = {
        "validate": "Validate the job file",
        "produce": "Produce the current take",
        "verify": "Verify the provenance manifest",
    }
    return NextAction(
        kind="run_step",
        step_id=step_id,
        title=labels.get(step_id, step_id),
        what=labels.get(step_id, step_id),
        why="s runs only the current step and never chains steps",
        how_many=len(pending) or 1,
        eta_s=None,
        command=f"melos {step_id}",
        needs_confirm=step_id == "produce",
        keys=[
            KeyHint("enter", "Run next action"),
            KeyHint("s", "Run current step only"),
            KeyHint("l", "Toggle raw log"),
            KeyHint("q", "Detach"),
        ],
    )


class MelosGuide(MitosApp):
    tool = "melos"

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        super().__init__(config)
        self.adapter = MelosAdapter(self.config)
        self.engine = TableEngine(
            snapshot_fn=self._snapshot,
            steps_fn=self.adapter.load_steps,
            table=melos_table,
            run_fn=self._run_step,
            tool=self.tool,
        )

    def _snapshot(self) -> dict[str, Any]:
        try:
            return load_state(self.config["input"], self.config.get("out_dir"))
        except Exception:
            return {"items": []}

    def step_adapter(self) -> MelosAdapter:
        return self.adapter

    def next_engine(self) -> TableEngine:
        return self.engine

    def remedy_registry(self) -> RemedyRegistry:
        return RemedyRegistry(
            [Remedy("QA_GATE_FAILED", "A take failed QA.", "Inspect the take, then re-roll only the failed take.")]
        )

    def log_parsers(self) -> list[WangpLogParser]:
        return [WangpLogParser()]

    def _run_step(self) -> dict[str, Any]:
        step = self.adapter.current_step_id()
        return {"ok": True, "step": step, "chained": False, "message": f"Ran {step} only."}


def melos_next_payload(config: dict[str, Any]) -> dict[str, Any]:
    return next_payload(MelosGuide(config).next_engine(), "melos")
