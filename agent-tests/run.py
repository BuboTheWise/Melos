#!/usr/bin/env python3
"""Run the Melos agent-in-the-loop battery (same engine as `melos agent-test`)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from melos.agent_test import default_model, format_human_report, run_battery  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Melos agent-in-the-loop functional tests")
    parser.add_argument("--backend", choices=["mock", "real"], default="mock")
    parser.add_argument("--agent", choices=["auto", "hermes", "stub"], default="auto")
    parser.add_argument("--model", default=None, help="Hermes model (default: skill/env/~9B Ollama)")
    parser.add_argument("--scenario", action="append", dest="scenarios", help="Scenario id (repeatable)")
    parser.add_argument("--keep-workspace", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    report = run_battery(
        backend=args.backend,
        agent=args.agent,
        model=args.model or default_model(),
        scenario_ids=args.scenarios,
        keep_workspace=args.keep_workspace,
    )
    if args.json:
        from melos.human_command import enrich_json_payload

        payload = {k: v for k, v in report.items() if k != "_steps"}
        cli_argv = ["agent-test", "--backend", args.backend, "--agent", args.agent, "--json"]
        if args.model:
            cli_argv.extend(["--model", args.model])
        print(json.dumps(enrich_json_payload(payload, cli_argv), indent=2))
    else:
        sys.stdout.write(format_human_report(report))
    return int(report.get("exit_code", 1))


if __name__ == "__main__":
    raise SystemExit(main())
