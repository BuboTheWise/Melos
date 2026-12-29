# Agent-in-the-loop functional tests

This battery proves a Hermes agent can produce short music clips with [`skills/melos/SKILL.md`](../skills/melos/SKILL.md) (and the Melos Hermes plugin when it is loaded), then grades each clip against a checked-in expected sample.

Opsis can call `melos agent-test --json` from outside this repository. The JSON report includes the final song path and SHA-256 so a later video step can reuse that audio and verify provenance.

## Hermes invocation (verified)

Verified against upstream [NousResearch/hermes-agent](https://github.com/NousResearch/hermes-agent) at commit `a892beb8c6cd46b828145f73bc1285ed9da787e2`:

| Mechanism | Upstream source |
|---|---|
| Non-interactive one-shot chat | `hermes_cli/_parser.py` `_build_chat_parser`: `-q` / `--query-file`, `--oneshot` (answer and exit; also implied on non-TTY stdio and by `-Q`) |
| Skill preload | `hermes_cli/_parser.py`: `-s` / `--skills` ("Preload one or more skills for the session") |
| Model override | `hermes_cli/_parser.py`: `-m` / `--model` |
| Skip approval prompts | `hermes_cli/_parser.py`: `--yolo` |
| Classic CLI (no TUI) | `hermes_cli/_parser.py`: `--cli` |
| Isolated profile | `hermes_constants.py` `get_hermes_home()`: `HERMES_HOME` selects the home; user skills live in `$HERMES_HOME/skills/`, user plugins in `$HERMES_HOME/plugins/` (`hermes_cli/plugins.py`) |
| Plugin load | `hermes_cli/plugins_loader.py` `_load_plugin`: directory plugins call `register(ctx)` |

The runner never modifies a live `~/.hermes/hermes-agent` checkout. Each scenario gets a temp workspace and an isolated `HERMES_HOME`.

Exact command:

```text
HERMES_HOME=<temp>/hermes-home hermes chat --cli --oneshot --quiet --yolo \
  --query-file <workspace>/request.txt \
  --model <model> \
  --provider custom --base-url http://127.0.0.1:11434/v1 --api-key ollama \
  --skills melos --toolsets terminal,skills,file \
  --max-turns 40 --run-budget <timeout_s> --source tool
```

`--model` defaults to `MELOS_AGENT_MODEL`, then `HERMES_INFERENCE_MODEL`, then `qwen2.5:9b` so a ~9B Ollama model can drive the skill.

## Modes

| Mode | What runs | GPU |
|---|---|---|
| `--backend mock` | Deterministic tone generator (`MELOS_ENGINE=mock`). `--agent stub` replays a skill-following transcript and is the CI path. `--agent hermes` still calls a real Hermes agent against the mock engine. | None |
| `--backend real` | ACE-Step 1.5 plus automatic Ollama VRAM handoff (`keep_alive: 0`) already used by `melos produce`. | 24 GB CUDA workstation or 16 GB BC-250 node |

`melos agent-test` starts no network server.

## Run it yourself

```fish
python3 -m venv .venv; and .venv/bin/pip install -e '.[dev]'; and .venv/bin/melos agent-test --backend mock --agent stub
```

Use `--json` when a program such as Opsis needs the machine-readable report. The same battery is available as `python agent-tests/run.py`. For a real Hermes agent and ACE-Step, run `melos agent-test --backend real --agent hermes --model qwen2.5:9b`.

## Ask a Hermes agent

```text
Run the Melos agent-test battery and report PASS or FAIL for each scenario.
```

## How to read results

Human output is numbered `Step 1/3`, `Step 2/3`, `Step 3/3`. Each step prints `PASS` with duration, song path, and SHA-256, or `FAIL` with the exact check name, measured value, and a hint naming the next Melos verb.

The summary line reports pass rate for the model. Machine-readable results are written to `agent-tests/results/<timestamp>-<model>.json` (gitignored).

Exit codes:

| Code | Meaning |
|---|---|
| 0 | Every selected scenario passed |
| 1 | One or more scenarios failed |
| 2 | Usage or setup error |

## JSON shape (`melos agent-test --json`)

```json
{
  "schema": "melos-agent-test/1",
  "ok": true,
  "status": "pass",
  "backend": "mock",
  "agent": "stub",
  "model": "stub",
  "started_at": "20261229T140000Z",
  "hermes_invocation": "hermes chat --cli --oneshot ...",
  "hermes_upstream_commit": "a892beb8c6cd46b828145f73bc1285ed9da787e2",
  "pass_rate": 1.0,
  "passed": 3,
  "failed": 0,
  "duration_s": 4.2,
  "exit_code": 0,
  "results_path": "agent-tests/results/<timestamp>-<model>.json",
  "summary": {
    "model": "stub",
    "backend": "mock",
    "passed": 3,
    "failed": 0,
    "pass_rate": 1.0
  },
  "scenarios": [
    {
      "scenario": "01-instrumental-clip",
      "title": "Generate a 10-15 s instrumental clip from a short brief",
      "status": "pass",
      "duration_s": 1.1,
      "timeout_s": 180,
      "workspace": "/tmp/melos-agent-test-.../01-instrumental-clip",
      "out_dir": "/tmp/melos-agent-test-.../01-instrumental-clip/out",
      "song_path": "/tmp/melos-agent-test-.../01-instrumental-clip/out/release.mp3",
      "song_sha256": "<hex sha256 of the song file>",
      "manifest_path": "/tmp/melos-agent-test-.../01-instrumental-clip/out/manifest.json",
      "probe": {
        "duration_s": 12.02,
        "sample_rate_hz": 48000,
        "channels": 2,
        "codec": "mp3",
        "container": "mp3"
      },
      "rms": 0.12,
      "checks": [{"name": "duration_s", "ok": true, "detail": "...", "hint": "..."}],
      "failed_checks": [],
      "hint": null,
      "agent_exit_code": 0,
      "human_command": "'/home/<user>/Melos/.venv/bin/melos' agent-test --backend mock --agent stub --json",
      "next_command": "'/home/<user>/Melos/.venv/bin/melos' verify '/home/<user>/Melos/agent-tests/results/<stamp>-stub/01-instrumental-clip-manifest.json' --json",
      "output_paths": {
        "workspace": "...",
        "out_dir": "...",
        "song": ".../release.mp3",
        "manifest": ".../manifest.json"
      }
    }
  ]
}
```

Opsis should:

1. Require `ok == true` and process exit code `0`.
2. Read `scenarios[].song_path` and `scenarios[].song_sha256`. After a run, `song_path` points at a durable copy under `artifact_dir` (`agent-tests/results/<timestamp>-<model>/`), so the temp workspace can be removed.
3. Recompute SHA-256 of `song_path` and compare it with `song_sha256`.
4. Optionally verify `manifest_path` with `melos verify`.

On failure, `failed_checks[]` names the first broken expected-sample rule and a hint.

## Scenarios

| Id | Request | Expected sample |
|---|---|---|
| `01-instrumental-clip` | 10-15 s instrumental clip from a short brief | [`agent-tests/expected/01-instrumental-clip.json`](../agent-tests/expected/01-instrumental-clip.json) |
| `02-lyrics-clip` | 10-15 s clip with short original lyrics | [`agent-tests/expected/02-lyrics-clip.json`](../agent-tests/expected/02-lyrics-clip.json) |
| `03-reroll-take` | Re-roll one take in place without overwriting the finished one | [`agent-tests/expected/03-reroll-take.json`](../agent-tests/expected/03-reroll-take.json) |

Each expected sample checks duration range, sample rate, channels, codec/container, RMS floor, required files, manifest fields, checkpoint files, and forbidden outcomes (audio outside the out-dir, overwritten finished takes).
