---
name: melos
description: Drive the Melos local AI music studio CLI (where, projects, status, doctor, clean, analyze, qa, fix-word, tighten-gap, cover-sweep, profile list/export/import, style-sweep) cleanly on 16 GB APUs and workstations.
min_cli_version: "1.0.0"
---

# Melos Studio Skill

Use the high-level deterministic `melos` CLI verbs with `--json`. Never improvise raw `ffmpeg` filter graphs or sample math when a `melos` verb exists. Never assume a repo path, project path, or home directory.

## Step 1 — Locate Melos and the song project

Always start with:

```text
melos where --json
```

Read `melos_home`, `venv_binary`, `skills_dir`, `models`, `project_roots`, and `tracks_dir` from that JSON. Use only those paths in later steps. Then list tracks with:

```text
melos projects --json
```

If `ok` is false, stop and follow `hints[]` and `next_command`. Do not guess a checkout location.

| Missing field | What to do |
|---|---|
| `melos_home` | Stop. Ask for `MELOS_HOME` or install Melos, then rerun `melos where --json`. |
| `skills_dir` | Stop. The Melos skill files are missing from the discovered checkout. |
| `pithos_music_home` / `tracks_dir` | Stop before opening a song project. Ask for `PITHOS_MUSIC_HOME`, then rerun `melos where --json`. |
| `models.engine_present` is false | Run `melos bootstrap` for this host, then `melos doctor --json`. |
| `version_ok` is false or `install.stale` is true | Stop. Run the exact fish update command from `hints[]` / `install.update_command`, then rerun `melos where --json`. |

## 16 GB Unified-Memory Rule

On ~16 GB unified-memory hosts (APUs), pass `--unload-ollama` on heavy passes (`analyze`, `qa`, `fix-word`, `cover-sweep`) so Melos frees local LLM VRAM before loading audio models.

## Feedback-to-Command Playbook

| User Listening Feedback | Action |
|---|---|
| Produce a finished track (default) | `melos produce <job.json from melos projects --json> --must-contain <required_word> --json` (alias `melos qa-loop`). It renders, runs QA, rejects bad takes, remediates, and retries automatically. Use this instead of one-shot renders or manual DSP edits |
| Loop exits non-zero | Read `best_attempt_failure_codes` and `next_actions[]`, apply the listed action, and rerun `melos produce`. Never ship an attempt that failed QA |
| Vocals sound like an elf, goblin, or chipmunk | `VOCAL_FORMANT_MISMATCH`: never DSP pitch-shift by more than 2 semitones. Rerun `melos produce` so it re-renders natively with a low-register anchor |
| Vocal sings continuously, phrases run long, melody bounces, or backing lacks punch | `VOCAL_TOO_CONTINUOUS`, `PHRASE_TOO_LONG`, `MELODY_TOO_BOUNCY`, `BACKING_NOT_PERCUSSIVE`: shorten lyric lines to 4-7 words, add rests between lines, and tighten the caption toward flat deadpan delivery and dry staccato drums, then rerun `melos produce` |
| Choruses too high or piercing | `PIERCING_HIGH_OCTAVE`: rerun `melos produce --low-register-reference <slice.wav>`; the loop strengthens the low-register caption and swaps the anchor |
| New north star chosen | `melos analyze <north_star.wav> --out-dir <cache_dir> --json` (run once; reuse `analysis.json`) |
| Check a candidate render | `melos qa <candidate.wav> --vocal-stem <voc.wav> --north-star <ns.wav> --vocal-profile <profile> --json` — read `hints[]` and run the suggested command |
| Single word slurred or mispronounced | `melos fix-word --src-mix <mix.wav> --src-vocal <voc.wav> --patch-vocal <patch.wav> --analysis <analysis.json> --word <word> --out <out.wav> --json` |
| Awkward long silence / false ending | `melos tighten-gap --audio <mix.wav> --analysis <analysis.json> --target-gap-s 1.0 --out <out.wav> --json` |
| Wrong voice in whispered bridge or register too bright/poppy | Run `melos qa --json` to confirm exact span and F0/formant drift, then update `job.json` with a register-matched 30s `reference_audio` slice and run `melos cover-sweep --job job.json --json` |
| Validate before rendering | `melos validate <job.json> --json` |
| Verify output provenance | `melos verify <manifest.json> --json` |
| Share a sound with others | `melos profile export --name <name> --caption "<positive caption>" --analysis <analysis.json> --out <name>.sonic.json --json` |
| Browse starter styles | `melos profile list --json` (filter with `--tag <tag>`; add `--dir <custom-dir>` for your own styles) |
| Test lyrics across many styles | `melos style-sweep --lyrics <lyrics.txt> --profiles all --vocal-profile <profile> --dry-run --json`, then dispatch each `tasks[].job_file` using `routing_plan`; run live to get ranked `style-sweep-comparison.md` |
| Start from a community sound | `melos profile import <name>.sonic.json --dest-dir <project_dir from melos where --json> --json` |
| Check a running or detached job | `melos status --json` — report PID, alive, last log line, `reattach_command`, and `stop_command` |
| Preflight this host | `melos doctor --json` — read `checks[]` and apply each `hint` |
| Reclaim disk from failed takes | `melos clean --json` (dry-run). Apply only if the human asks: `melos clean --apply --json` |

## Rules

- Default to the closed-loop verb `melos produce` for new renders. Do not fix register or timbre problems with manual DSP pitch shifts; shifts beyond +/-2 semitones are refused by `melos pitch-shift`.
- Captions are **positive-only** (no negations like "no", "not", "without", "never").
- `qa.vocal_profile` defaults to `"any"`; only constrain it when the user's project asks for `single_female`, `single_male`, `duet`, or `instrumental`.
- Never use Meta/Facebook or Google models or derivatives.
- Never write personal names, usernames, local home paths, or private hostnames into manifests, jobs, or Sonic Profiles.
- Whenever you run or propose a `melos` command, also show the human the exact resolved command in one fish-syntax copy block. Use absolute paths from `melos where --json` (or from the command's `--json` field `human_command`). Do not leave placeholders such as `<job.json>`. Do the same when the human asks "give me the command".
- For a long job (`produce`, `run`, `analyze`, `qa`, `cover-sweep`, `style-sweep`, `agent-test`), give the detached launch from `detach_command` and the reattach command from `reattach_command`.

Example shape (fill every path from `melos where --json` or the verb's `human_command`):

```fish
'/home/<user>/.local/bin/melos' produce '/home/<user>/project/tracks/01-example/job.json' --out-dir '/home/<user>/project/tracks/01-example/runs/v1' --json
```
