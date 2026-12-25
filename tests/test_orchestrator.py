"""Tests for Mode C Adaptive Orchestrator routing and Lyric Intent helper (Issue #7)."""

from __future__ import annotations

import json

from melos.cli import main as cli_main
from melos.intent import init_lyric_intent, validate_lyric_intent
from melos.orchestrator import WORKERS_SCHEMA, plan_routing, validate_workers_roster
from melos.schema import JOB_SCHEMA


def _sample_sweep_job() -> dict:
    return {
        "schema": JOB_SCHEMA,
        "job_id": "sweep-001",
        "track": "01-demo",
        "version": "v2",
        "mode": "cover",
        "caption": "warm acoustic guitar, steady drums",
        "parts": [{"id": "main", "lyrics": "hello world", "src_audio": "src.wav"}],
        "seeds": [11, 22],
        "variants": [
            {"id": "s080", "audio_cover_strength": 0.80},
            {"id": "s090", "audio_cover_strength": 0.90},
        ],
    }


def test_missing_roster_routes_100_percent_local(tmp_path) -> None:
    missing = tmp_path / "does-not-exist.json"
    plan = plan_routing(_sample_sweep_job(), roster_path=missing)
    assert plan["mode"] == "local"
    assert plan["task_count"] == 4
    assert plan["remote_task_count"] == 0
    assert plan["local_task_count"] == 4
    assert all(a["remote"] is False for a in plan["assignments"])


def test_idle_and_busy_workers_fanout_with_local_fallback() -> None:
    roster = {
        "schema": WORKERS_SCHEMA,
        "orchestrator": {"id": "orchestrator-local", "backend": "cpu", "local_fallback": True},
        "workers": [
            {
                "id": "gpu-worker-1",
                "backend": "cuda",
                "vram_gb": 24,
                "priority": 10,
                "kanban_assignee": "gpu-worker-1",
                "busy_check": {"type": "ollama_ps", "url": "http://127.0.0.1:11434"},
            },
            {
                "id": "gpu-worker-2",
                "backend": "rocm",
                "vram_gb": 16,
                "priority": 20,
                "busy_check": {"type": "http", "url": "http://127.0.0.1:11435/health"},
            },
        ],
    }
    assert validate_workers_roster(roster) == []

    def fake_probe(worker):
        if worker["id"] == "gpu-worker-1":
            return {"id": "gpu-worker-1", "available": True, "reason": "idle"}
        return {"id": worker["id"], "available": False, "reason": "busy (1 model loaded)"}

    # Cap 2 tasks per idle worker -> 2 assigned to gpu-worker-1, 2 fall back locally
    plan = plan_routing(
        _sample_sweep_job(),
        roster=roster,
        probe_fn=fake_probe,
        max_tasks_per_worker=2,
    )
    assert plan["mode"] == "adaptive_fanout"
    assert plan["remote_task_count"] == 2
    assert plan["local_task_count"] == 2
    remote_targets = {a["target"] for a in plan["assignments"] if a["remote"]}
    assert remote_targets == {"gpu-worker-1"}
    assert all(a["kanban_card"]["assignee"] == "gpu-worker-1" for a in plan["assignments"] if a["remote"])


def test_cli_route_and_intent_verbs(tmp_path, capsys) -> None:
    job_path = tmp_path / "job.json"
    job_path.write_text(json.dumps(_sample_sweep_job()), encoding="utf-8")
    rc = cli_main(
        ["route", str(job_path), "--roster", str(tmp_path / "no-roster.json"), "--dry-run", "--json"]
    )
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is True
    assert out["mode"] == "local"

    # Lyric Intent init + validate
    track_dir = tmp_path / "tracks" / "01-demo"
    res = init_lyric_intent(track_dir, title="Demo Track", thesis="A story about craft.")
    assert res["created"] is True
    assert validate_lyric_intent(res["path"]) == []

    assert cli_main(["intent", "validate", res["path"], "--json"]) == 0
    vout = json.loads(capsys.readouterr().out)
    assert vout["ok"] is True
