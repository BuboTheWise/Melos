"""Agent-in-the-loop functional test battery for Melos.

Creates a temp workspace, invokes a Hermes agent (or a CI stub) with the Melos
skill loaded, then grades the produced audio against an expected-sample spec.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from melos.agent_grader import grade_scenario
from melos.provenance import sha256_file

SCHEMA = "melos-agent-test/1"
DEFAULT_MODEL = "qwen2.5:9b"
HERMES_UPSTREAM_COMMIT = "a892beb8c6cd46b828145f73bc1285ed9da787e2"

# Verified against NousResearch/hermes-agent at HERMES_UPSTREAM_COMMIT:
# - hermes_cli/_parser.py `_build_chat_parser`: --oneshot, --query-file, --skills, --yolo, --cli
# - cli.py `main()`: skills preload; non-TTY / --oneshot answers and exits
# - hermes_constants.py `get_hermes_home()`: HERMES_HOME selects the isolated profile
HERMES_INVOCATION_TEMPLATE = (
    "hermes chat --cli --oneshot --quiet --yolo --query-file {query_file} "
    "--model {model} --provider custom --base-url {base_url} --api-key ollama "
    "--skills melos --toolsets terminal,skills,file --max-turns 40 "
    "--run-budget {timeout_s} --source tool"
)


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def agent_tests_dir() -> Path:
    return repo_root() / "agent-tests"


def load_scenarios(root: Path | None = None) -> list[dict[str, Any]]:
    base = root or agent_tests_dir()
    scenarios: list[dict[str, Any]] = []
    for path in sorted((base / "scenarios").glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        data["_path"] = str(path)
        expected_rel = data.get("expected") or f"expected/{data['id']}.json"
        expected_path = (base / expected_rel).resolve()
        data["expected_spec"] = json.loads(expected_path.read_text(encoding="utf-8"))
        data["expected_path"] = str(expected_path)
        scenarios.append(data)
    return scenarios


def default_model() -> str:
    return (
        os.environ.get("MELOS_AGENT_MODEL")
        or os.environ.get("HERMES_INFERENCE_MODEL")
        or DEFAULT_MODEL
    )


def ollama_openai_base_url() -> str:
    host = (os.environ.get("OLLAMA_HOST") or "http://127.0.0.1:11434").rstrip("/")
    if host.endswith("/v1"):
        return host
    return host + "/v1"


def hermes_command(
    *,
    query_file: Path,
    model: str,
    timeout_s: float,
    hermes_bin: str = "hermes",
) -> list[str]:
    """Build the verified non-interactive Hermes invocation."""
    return [
        hermes_bin,
        "chat",
        "--cli",
        "--oneshot",
        "--quiet",
        "--yolo",
        "--query-file",
        str(query_file),
        "--model",
        model,
        "--provider",
        "custom",
        "--base-url",
        ollama_openai_base_url(),
        "--api-key",
        "ollama",
        "--skills",
        "melos",
        "--toolsets",
        "terminal,skills,file",
        "--max-turns",
        "40",
        "--run-budget",
        str(int(timeout_s)),
        "--source",
        "tool",
    ]


def _which_hermes() -> str | None:
    return shutil.which("hermes")


def prepare_hermes_home(home: Path, melos_root: Path) -> None:
    """Install the Melos skill and plugin into an isolated HERMES_HOME."""
    skill_src = melos_root / "skills" / "melos" / "SKILL.md"
    skill_dst = home / "skills" / "melos"
    skill_dst.mkdir(parents=True, exist_ok=True)
    shutil.copy2(skill_src, skill_dst / "SKILL.md")

    plugin_src = melos_root / "hermes_plugin"
    plugin_dst = home / "plugins" / "melos"
    if plugin_dst.exists():
        shutil.rmtree(plugin_dst)
    shutil.copytree(plugin_src, plugin_dst)

    config = home / "config.yaml"
    config.write_text(
        "model:\n"
        "  provider: custom\n"
        f"  default: {default_model()}\n"
        "  base_url: " + ollama_openai_base_url() + "\n",
        encoding="utf-8",
    )


def _melos_env(base: dict[str, str], *, backend: str, workspace: Path, hermes_home: Path) -> dict[str, str]:
    env = dict(base)
    env["MELOS_ENGINE"] = "mock" if backend == "mock" else env.get("MELOS_ENGINE", "")
    if backend != "mock" and env.get("MELOS_ENGINE") in {"mock", "tone", "fake"}:
        env.pop("MELOS_ENGINE", None)
    env["HERMES_HOME"] = str(hermes_home)
    env["HERMES_YOLO_MODE"] = "1"
    root = str(repo_root())
    src = str(repo_root() / "src")
    env["PYTHONPATH"] = os.pathsep.join([src, root, env.get("PYTHONPATH", "")]).rstrip(os.pathsep)
    path_parts = [str(Path(sys.executable).parent), env.get("PATH", "")]
    env["PATH"] = os.pathsep.join(p for p in path_parts if p)
    env["MELOS_AGENT_WORKSPACE"] = str(workspace)
    return env


def run_stub_agent(scenario: dict[str, Any], workspace: Path, env: dict[str, str]) -> dict[str, Any]:
    """Deterministic stand-in for Hermes: follow the skill with Melos CLI verbs."""
    out_dir = workspace / str(scenario.get("out_dir") or "out")
    job_path = workspace / "job.json"
    instrumental = scenario["id"].startswith("01-") or scenario["id"].startswith("03-")
    lyrics = "" if instrumental else "River light on the quiet stone\nCarry me home"
    job = {
        "schema": "melos-job/1",
        "job_id": scenario["id"],
        "track": "agent-clip",
        "version": "v1",
        "mode": "text2music",
        "caption": "warm analog pads, soft pulse, spacious stereo field, clear lead tone",
        "parts": [
            {
                "id": "main",
                "duration_s": 12.0,
                **({} if instrumental else {"lyrics": lyrics}),
            }
        ],
        "seeds": [101],
        "target_lufs": -16.0,
        "qa": {"vocal_profile": "instrumental" if instrumental else "any"},
    }
    if instrumental:
        job["parts"][0].pop("lyrics", None)
    job_path.write_text(json.dumps(job, indent=2) + "\n", encoding="utf-8")

    def _produce(extra: list[str]) -> subprocess.CompletedProcess[str]:
        cmd = [sys.executable, "-m", "melos", "produce", str(job_path), "--out-dir", str(out_dir), "--json", *extra]
        return subprocess.run(cmd, cwd=str(workspace), env=env, capture_output=True, text=True, check=False)

    where = subprocess.run(
        [sys.executable, "-m", "melos", "where", "--json", "--no-write-config"],
        cwd=str(workspace),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    first = _produce([])
    transcript = [
        {"role": "stub", "command": "melos where --json", "exit_code": where.returncode},
        {"role": "stub", "command": "melos produce job.json --out-dir ./out --json", "exit_code": first.returncode},
    ]
    if first.returncode != 0:
        return {
            "ok": False,
            "exit_code": first.returncode,
            "stdout": first.stdout,
            "stderr": first.stderr,
            "transcript": transcript,
        }
    if scenario.get("preserve_finished_take"):
        second = _produce(["--reroll"])
        transcript.append(
            {
                "role": "stub",
                "command": "melos produce job.json --out-dir ./out --reroll --json",
                "exit_code": second.returncode,
            }
        )
        return {
            "ok": second.returncode == 0,
            "exit_code": second.returncode,
            "stdout": second.stdout,
            "stderr": second.stderr,
            "transcript": transcript,
        }
    return {
        "ok": True,
        "exit_code": 0,
        "stdout": first.stdout,
        "stderr": first.stderr,
        "transcript": transcript,
    }


def run_hermes_agent(
    scenario: dict[str, Any],
    workspace: Path,
    env: dict[str, str],
    *,
    model: str,
    timeout_s: float,
) -> dict[str, Any]:
    hermes_bin = _which_hermes()
    if not hermes_bin:
        return {
            "ok": False,
            "exit_code": 127,
            "stdout": "",
            "stderr": "hermes CLI not found on PATH",
            "transcript": [],
            "hint": "Install Hermes Agent, or re-run with `--agent stub` for the CI transcript path.",
        }
    query_file = workspace / "request.txt"
    query_file.write_text(str(scenario["request"]) + "\n", encoding="utf-8")
    cmd = hermes_command(query_file=query_file, model=model, timeout_s=timeout_s, hermes_bin=hermes_bin)
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(workspace),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_s + 15,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        return {
            "ok": False,
            "exit_code": 124,
            "stdout": exc.stdout or "",
            "stderr": (exc.stderr or "") + "\ntimeout",
            "transcript": [{"role": "hermes", "command": cmd, "exit_code": 124}],
            "hint": "The Hermes turn exceeded the scenario timeout. Raise timeout_s or use a faster model.",
        }
    return {
        "ok": proc.returncode == 0,
        "exit_code": proc.returncode,
        "stdout": proc.stdout,
        "stderr": proc.stderr,
        "transcript": [{"role": "hermes", "command": cmd, "exit_code": proc.returncode}],
        "invocation": cmd,
    }


class _TakeSnapshot(threading.Thread):
    """Record hashes of finished release files before a re-roll archives them."""

    def __init__(self, out_dir: Path) -> None:
        super().__init__(daemon=True)
        self.out_dir = out_dir
        self.hashes: dict[str, str] = {}
        self._halt = threading.Event()

    def run(self) -> None:
        while not self._halt.is_set():
            history = self.out_dir / "history"
            report = self.out_dir / "qa_loop_report.json"
            # Wait until produce has finished writing the take. Hashing a
            # still-growing release file would not match the later archive.
            if not history.exists() and report.is_file():
                for name in ("release.mp3", "release.wav", "manifest.json"):
                    path = self.out_dir / name
                    if path.is_file() and name not in self.hashes:
                        try:
                            self.hashes[name] = sha256_file(path)
                        except OSError:
                            pass
            time.sleep(0.05)

    def halt(self) -> dict[str, str]:
        self._halt.set()
        self.join(timeout=1.0)
        return dict(self.hashes)


def run_battery(
    *,
    backend: str = "mock",
    agent: str = "auto",
    model: str | None = None,
    scenario_ids: list[str] | None = None,
    keep_workspace: bool = False,
    results_dir: Path | None = None,
) -> dict[str, Any]:
    """Run the battery and return the JSON report Opsis consumes."""
    if backend not in {"mock", "real"}:
        raise ValueError("backend must be 'mock' or 'real'")
    model_name = model or default_model()
    if agent == "auto":
        agent = "stub" if backend == "mock" and _which_hermes() is None else "hermes"
        if backend == "mock" and agent == "hermes" and os.environ.get("MELOS_AGENT_STUB") == "1":
            agent = "stub"
    if agent not in {"hermes", "stub"}:
        raise ValueError("agent must be 'hermes', 'stub', or 'auto'")

    scenarios = load_scenarios()
    if scenario_ids:
        wanted = set(scenario_ids)
        scenarios = [s for s in scenarios if s["id"] in wanted]
        missing = wanted - {s["id"] for s in scenarios}
        if missing:
            raise ValueError("unknown scenario(s): " + ", ".join(sorted(missing)))

    started = time.time()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    results_root = results_dir or (agent_tests_dir() / "results")
    results_root.mkdir(parents=True, exist_ok=True)

    report: dict[str, Any] = {
        "schema": SCHEMA,
        "ok": True,
        "status": "pass",
        "backend": backend,
        "agent": agent,
        "model": model_name if agent == "hermes" else "stub",
        "started_at": stamp,
        "hermes_invocation": HERMES_INVOCATION_TEMPLATE,
        "hermes_upstream_commit": HERMES_UPSTREAM_COMMIT,
        "scenarios": [],
        "pass_rate": 0.0,
        "summary": {},
    }

    passed = 0
    work_root = Path(tempfile.mkdtemp(prefix="melos-agent-test-"))
    try:
        for index, scenario in enumerate(scenarios, start=1):
            scenario_started = time.time()
            workspace = work_root / scenario["id"]
            workspace.mkdir(parents=True, exist_ok=True)
            hermes_home = work_root / f"hermes-home-{scenario['id']}"
            hermes_home.mkdir(parents=True, exist_ok=True)
            prepare_hermes_home(hermes_home, repo_root())
            out_dir = workspace / str(scenario.get("out_dir") or "out")
            env = _melos_env(os.environ.copy(), backend=backend, workspace=workspace, hermes_home=hermes_home)
            timeout_s = float(scenario.get("timeout_s") or 180)

            snapshot_thread = None
            if scenario.get("preserve_finished_take"):
                snapshot_thread = _TakeSnapshot(out_dir)
                snapshot_thread.start()

            if agent == "stub":
                agent_result = run_stub_agent(scenario, workspace, env)
            else:
                agent_result = run_hermes_agent(
                    scenario, workspace, env, model=model_name, timeout_s=timeout_s
                )

            snapshot = snapshot_thread.halt() if snapshot_thread is not None else None
            grade = grade_scenario(
                workspace=workspace,
                out_dir=out_dir,
                expected=scenario["expected_spec"],
                snapshot=snapshot,
            )
            duration_s = round(time.time() - scenario_started, 3)
            status = "pass" if grade["ok"] and agent_result.get("ok") else "fail"
            if status == "pass":
                passed += 1
            else:
                report["ok"] = False
                report["status"] = "fail"

            failed = list(grade.get("failed_checks") or [])
            hint = None
            if not agent_result.get("ok"):
                hint = agent_result.get("hint") or (
                    "The agent turn failed. Read the transcript, then re-run the scenario."
                )
                failed.append(
                    {
                        "name": "agent_turn",
                        "ok": False,
                        "detail": f"exit_code={agent_result.get('exit_code')}",
                        "hint": hint,
                    }
                )
            elif failed:
                hint = failed[0].get("hint")

            row = {
                "scenario": scenario["id"],
                "title": scenario.get("title"),
                "status": status,
                "duration_s": duration_s,
                "timeout_s": timeout_s,
                "workspace": str(workspace),
                "out_dir": str(out_dir),
                "song_path": grade.get("song_path"),
                "song_sha256": grade.get("song_sha256"),
                "manifest_path": grade.get("manifest_path"),
                "probe": grade.get("probe"),
                "rms": grade.get("rms"),
                "checks": grade.get("checks"),
                "failed_checks": failed,
                "hint": hint,
                "agent_exit_code": agent_result.get("exit_code"),
                "output_paths": {
                    "workspace": str(workspace),
                    "out_dir": str(out_dir),
                    "song": grade.get("song_path"),
                    "manifest": grade.get("manifest_path"),
                },
            }
            report["scenarios"].append(row)
            report.setdefault("_steps", []).append((index, len(scenarios), row))

        total = len(report["scenarios"]) or 1
        report["pass_rate"] = round(passed / total, 4)
        report["passed"] = passed
        report["failed"] = total - passed
        report["duration_s"] = round(time.time() - started, 3)
        report["exit_code"] = 0 if report["ok"] else 1
        report["summary"] = {
            "model": report["model"],
            "backend": backend,
            "passed": passed,
            "failed": total - passed,
            "pass_rate": report["pass_rate"],
        }
        first_manifest = next(
            (row.get("manifest_path") for row in report["scenarios"] if row.get("manifest_path")),
            None,
        )
        report["next_command"] = (
            f"melos verify {first_manifest} --json"
            if report["ok"] and first_manifest
            else "melos agent-test --backend mock --agent stub"
        )

        safe_model = "".join(ch if ch.isalnum() or ch in "-._" else "_" for ch in str(report["model"]))
        artifact_dir = results_root / f"{stamp}-{safe_model}"
        artifact_dir.mkdir(parents=True, exist_ok=True)
        for row in report["scenarios"]:
            song = row.get("song_path")
            if song and Path(song).is_file():
                dest = artifact_dir / f"{row['scenario']}{Path(song).suffix}"
                shutil.copy2(song, dest)
                row["song_path"] = str(dest)
                row["output_paths"]["song"] = str(dest)
                row["song_sha256"] = sha256_file(dest)
            manifest = row.get("manifest_path")
            if manifest and Path(manifest).is_file():
                dest_m = artifact_dir / f"{row['scenario']}-manifest.json"
                shutil.copy2(manifest, dest_m)
                row["manifest_path"] = str(dest_m)
                row["output_paths"]["manifest"] = str(dest_m)
        report["artifact_dir"] = str(artifact_dir)

        result_path = results_root / f"{stamp}-{safe_model}.json"
        serializable = {k: v for k, v in report.items() if k != "_steps"}
        result_path.write_text(json.dumps(serializable, indent=2) + "\n", encoding="utf-8")
        report["results_path"] = str(result_path)
        return report
    finally:
        if keep_workspace or not report.get("ok"):
            report["workspace_root"] = str(work_root)
        else:
            shutil.rmtree(work_root, ignore_errors=True)


def format_human_report(report: dict[str, Any]) -> str:
    lines: list[str] = []
    steps = report.get("_steps") or [
        (i, len(report["scenarios"]), row) for i, row in enumerate(report["scenarios"], start=1)
    ]
    for index, total, row in steps:
        lines.append(f"Step {index}/{total}  {row['scenario']}")
        if row["status"] == "pass":
            lines.append(
                f"  PASS  duration={row['duration_s']}s  song={row.get('song_path')}  "
                f"sha256={row.get('song_sha256')}"
            )
        else:
            failed = row.get("failed_checks") or []
            first = failed[0] if failed else {"name": "unknown", "detail": "", "hint": row.get("hint")}
            lines.append(f"  FAIL  {first.get('name')}: {first.get('detail')}")
            if first.get("hint") or row.get("hint"):
                lines.append(f"  hint: {first.get('hint') or row.get('hint')}")
    summary = report.get("summary") or {}
    lines.append("")
    lines.append(f"{'Scenario':<24} {'Result':<6} Detail")
    lines.append(f"{'-' * 24} {'-' * 6} {'-' * 40}")
    for row in report.get("scenarios") or []:
        status = "PASS" if row.get("status") == "pass" else "FAIL"
        detail = row.get("song_path") or row.get("hint") or ""
        lines.append(f"{row.get('scenario', ''):<24} {status:<6} {detail}")
    lines.append("")
    lines.append(
        f"Result  {'PASS' if report.get('ok') else 'FAIL'}  "
        f"model={summary.get('model')}  backend={summary.get('backend')}  "
        f"passed={summary.get('passed')}  failed={summary.get('failed')}  "
        f"pass_rate={summary.get('pass_rate')}"
    )
    if report.get("ok"):
        manifest = next((r.get("manifest_path") for r in report.get("scenarios") or [] if r.get("manifest_path")), None)
        lines.append(f"next: melos verify {manifest} --json" if manifest else "next: melos where --json")
    else:
        first_fail = next((r for r in report.get("scenarios") or [] if r.get("status") != "pass"), None)
        hint = (first_fail or {}).get("hint") or "Re-run the failed scenario after applying the printed hint."
        lines.append(f"hint: {hint}")
        lines.append("next: melos agent-test --backend mock --agent stub")
    if report.get("results_path"):
        lines.append(f"results: {report['results_path']}")
    return "\n".join(lines) + "\n"
