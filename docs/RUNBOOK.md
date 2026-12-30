# Melos operator runbook

This is the offline operating guide for producing a song with Melos. Commands use **fish** syntax. Complete installation and model downloads while online; afterward, use local jobs, lyrics, and models. Use only original lyrics and original, CC0, or self-owned reference audio.

## Step 0 — Check the installation

From the Melos checkout, install once:

```fish
python3 -m venv .venv
.venv/bin/pip install -e '.[audio,whisper,separator]'
```

Then bootstrap the engine for the host. Choose `--cuda` (NVIDIA), `--rocm` (discrete AMD), `--vulkan` (16 GB BC-250 or Intel Arc/Xe via `acestep.cpp`; planned, not implemented yet), or `--cpu` (planned: acestep.cpp on CPU). Until the engine install issues land, `melos bootstrap` only plans and verifies files; see `docs/specs/engine-install.md`. Use `--from-media <path>` to install from local offline media.

The `--vulkan` commands below are planned and fail until the engine install issues land. Today, use the flag for the host you have (`--cuda`, `--rocm` or `--cpu`) only to print the plan and verify files.

```fish
.venv/bin/melos bootstrap --vulkan --dry-run --json
.venv/bin/melos bootstrap --vulkan --json
.venv/bin/melos bootstrap --verify-only --json
.venv/bin/melos doctor --json
```

Fix anything `melos doctor` reports before rendering. The remaining commands assume `melos` is on `PATH`; otherwise use the full path to `.venv/bin/melos`. Run them from the song project directory.

## Step 1 — Write and validate the job

Save a `melos-job/1` file as `job.json`:

```json
{
  "schema": "melos-job/1",
  "job_id": "song-001-v1",
  "track": "01-song",
  "version": "v1",
  "mode": "text2music",
  "caption": "warm acoustic guitar, steady drums, clear alto lead vocal",
  "bpm": 100,
  "keyscale": "D minor",
  "target_lufs": -16.0,
  "parts": [
    {
      "id": "main",
      "lyrics": "[Verse]\nMorning light across the floor\nOpen windows, open door",
      "duration_s": 30.0
    }
  ],
  "seeds": [101, 102, 103],
  "qa": {
    "vocal_profile": "any",
    "must_contain": ["morning"]
  }
}
```

| Field | Meaning |
| --- | --- |
| `schema`, `job_id`, `track`, `version` | Required identifiers. `schema` must be `melos-job/1`. |
| `mode` | Required: `text2music`, `cover`, or `repaint`. |
| `caption` | Required positive-only description of the desired sound. Do not use negations such as "no", "not", "without", or "never". |
| `parts` | Required non-empty list. Each part has a unique `id`, `lyrics` (unless instrumental), and usually `duration_s`. Parts are concatenated in order. |
| `seeds` | Required non-empty list of non-negative integers. Attempt 1 uses the first seed, later attempts use the following seeds, then increment the last seed. |
| `reference_audio`, `north_star` | Optional reference and comparison audio. Relative paths resolve against the directory containing `job.json`. |
| `qa` | Optional thresholds. `vocal_profile` is `any`, `single_female`, `single_male`, `duet`, or `instrumental`. |

Unknown top-level fields are rejected. For `cover` and `repaint`, set `parts[].src_audio`. A repaint part also needs `repainting_start` and `repainting_end` in seconds (`-1` means the end). See [SPEC.md](SPEC.md) for the full schema.

To start from a library style instead:

```fish
melos profile list --json
melos style-sweep --lyrics lyrics.txt --profiles acoustic-folk-campfire --seeds 101 --out-dir ./sweep --dry-run --json
```

The dry run writes ready-to-use jobs under `sweep/jobs/`. If the project has a north-star recording, analyze it once and reuse the cached analysis:

```fish
melos analyze north-star.wav --out-dir ./cache --unload-ollama --json
```

Validate the job:

```fish
melos validate job.json --json
```

Fix every reported error before continuing.

## Step 2 — Produce with the closed QA loop

A fresh `melos produce` without `--resume` or `--reroll` removes existing `release.*` and `best_effort.*` files from the output directory when it starts and reuses the same `attempt_NN/` directories. Prefer a new output directory for an independent run, or use `--resume` / `--reroll` when you need to keep earlier takes under `history/take_NN/`.

```fish
melos produce job.json --out-dir ./runs/v1-a --max-attempts 3 --json
```

Melos renders a take, separates and transcribes it, runs QA, and stops at the first passing take. After a failure it applies a deterministic remediation and retries, up to 3 attempts by default.

Useful options:

- `--must-contain WORD`: require a lyric word; repeat for more words.
- `--min-lyric-recall 0.70`: minimum lyric coverage (default 0.70).
- `--low-register-reference slice.wav`: original or permitted reference slice for register remediation.
- `--device cuda|rocm|xpu|cpu|auto`: select the device.
- `--critic`: add the optional Tier 2 local critic.
- `--no-separate`: skip stem separation and run vocal checks on the mix. Use only if separation is unavailable.

### VRAM handoff

`melos produce` automatically unloads Ollama models with `keep_alive: 0` before rendering, separation, and transcription. Ollama reloads lazily on the next request. The server is `OLLAMA_HOST`, or `http://127.0.0.1:11434`. For standalone `analyze`, `qa`, `fix-word`, `cover-sweep`, and `style-sweep`, pass `--unload-ollama`, especially on a 16 GB BC-250 node.

Run only one heavy audio or video job per GPU. Avoid sending local LLM requests during the audio pass, because they reload the model. If memory runs out, check `ollama ps`, unload the remaining model with `ollama stop <model>`, and retry.

## Step 3 — Inspect results and remediate

```text
runs/v1-a/
  manifest.json              provenance, hashes, overall qa.status, and attempts[]
  qa_loop_report.json        final loop result, best attempt, shipped file, next_actions[]
  release.mp3                only when a take passed (release.wav if MP3 export failed)
  best_effort.mp3            only when --allow-best-effort exported a failing take
  attempt_01/
    master.wav               mastered take
    qa.json                  Tier 1 audio QA from the renderer
    manifest.json            provenance for this attempt
    loop_qa.json             combined loop QA: status, failure_codes, checks, tier1
    analysis/                separation and transcription working files
  attempt_02/                next attempt, if needed
```

A failed render may leave no `master.wav`, `qa.json`, or `loop_qa.json`; read that attempt's `errors` in `qa_loop_report.json`.

Read the reports in this order:

1. `qa_loop_report.json`: `status`, `exit_code`, `shipped_file`, `best_attempt`, `best_attempt_failure_codes`, and `next_actions[]`.
2. `manifest.json`: `qa.status` and each entry in `attempts[]`, including `seed`, `caption`, `failure_codes`, `qa_findings`, and `remediation_applied`.
3. `attempt_NN/loop_qa.json` and `attempt_NN/qa.json`: detailed checks and `hints[]`.

| Exit code | Meaning | Action |
| --- | --- | --- |
| 0 | A take passed | Verify and listen. |
| 2 | Invalid job | Fix the errors printed by the command and run `melos validate`. |
| 3 | No take passed QA | Apply the remediation below and start a new run. |

On success:

```fish
melos verify ./runs/v1-a/manifest.json --json
```

Listen to the released file for musical problems that automated QA can miss. Never ship a failing take as a release. `--allow-best-effort` is only for exporting a failed take for diagnostic listening.

### Remediation

| Failure | What to change |
| --- | --- |
| `RENDER_FAILED` | Read `errors`, run `melos doctor --json`, and check GPU memory. |
| `LYRIC_QA_UNAVAILABLE` | Install `faster-whisper` (`pip install 'melos[whisper]'`) and make its model available offline. |
| `MISSING_REQUIRED_ANCHOR`, `LYRIC_RECALL_LOW` | Shorten or clarify lyric lines; ask for an upfront vocal with crisp diction. |
| `VOCAL_FORMANT_MISMATCH` | Re-render natively with a matching reference. Do not fix it with DSP pitch shifting; `melos pitch-shift` refuses shifts beyond ±2 semitones. |
| `PIERCING_HIGH_OCTAVE`, `BRIDGE_GENDER_MISMATCH` | Use a register-matched reference slice with `--low-register-reference`, or update `reference_audio`. |
| `VOCAL_TOO_CONTINUOUS`, `PHRASE_TOO_LONG` | Shorten lines to 4–7 words and add rests between lines. |
| `MELODY_TOO_BOUNCY` | Ask for a flatter, steadier delivery. |
| `BACKING_NOT_PERCUSSIVE` | Ask for drier, punchier drums and bass. |
| `TRAILING_SILENCE_LONG` | Let the loop trim it, or use `melos tighten-gap`. |
| `CLIPPING_OR_SEAM` | Re-master linearly or repair the splice. |
| `QA_GATE_FAILED` | Read `tier1.hints` in `loop_qa.json`. |

Automatic caption changes apply only inside that loop. Copy any useful change from the attempt's recorded `caption` into `job.json` if you want to keep it. Then validate and render into a new directory:

```fish
melos validate job.json --json; and melos produce job.json --out-dir ./runs/v1-b --max-attempts 3 --json
```

For a single mispronounced word in an otherwise good take, use `melos fix-word`; for an awkward silence, use `melos tighten-gap`. See `melos fix-word --help` and `melos tighten-gap --help`. Run `melos qa <edited.wav> --unload-ollama --json` on the edited audio afterward.

### Canceling a run

Press **Ctrl+C** and wait for the prompt. Check `ollama ps` and GPU usage. The current version writes the top-level manifest and loop report at the end, so an interrupted directory may contain only partial attempts. Keep any useful files, then start again in a new output directory. Delete the interrupted directory only if nothing in it is needed.

## Resume, re-roll, and the terminal UI

Take-preserving flags and the health monitor are available in this version. Read the [terminal UI guide](TUI-GUIDE.md) for the human walkthrough, keybindings, and detach/reattach steps.

```fish
python -m pip install -e '.[tui]'
melos produce job.json --out-dir ./runs/v1-a --resume --json
melos produce job.json --out-dir ./runs/v1-a --reroll --json
melos tui job.json --out-dir ./runs/v1-a --device auto
```

`--resume` reuses a passing shipped take, or continues remaining takes after an interruption without overwriting finished ones. Each completed take is checkpointed into `manifest.json` atomically, so a power cut loses at most the in-flight take. `--reroll` archives the previous take and renders with a new seed. Neither flag rewrites `job.json`. `q` in the TUI detaches and leaves a running job alive; `x` stops it after confirmation. After a host reboot, a stale PID in `.tui-job.json` is marked idle; press `s` to resume.

The shared contract is documented in [tui-spec.md](tui-spec.md).

## Offline tests

```fish
env PYTHONPATH=src:. python3 -m pytest -q
melos where
melos projects
melos doctor
melos status
melos clean
melos agent-test --backend mock --agent stub
```

See [AGENT-TESTS.md](AGENT-TESTS.md) for the real Hermes battery.
