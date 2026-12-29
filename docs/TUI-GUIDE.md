# Melos terminal UI guide

This is the plain-English operator guide for `melos tui`, the keyboard-first health monitor for a Melos job. It is meant for a person sitting at a terminal, including over SSH or inside tmux. Local LLM agents can keep using the deterministic CLI verbs; they do not need this screen.

The TUI never renders, scores QA, or edits `job.json` itself. It launches the existing `melos validate`, `melos produce`, and `melos verify` commands, then reads their manifests and progress events.

## Install and launch

From the Melos checkout:

```fish
python -m pip install -e ".[tui]"
melos tui job.json --device auto
```

Useful launch options:

| Option | Meaning |
| --- | --- |
| `job.json` | The `melos-job/1` file. Defaults to `job.json` in the current directory. |
| `--out-dir` | Where takes, `manifest.json`, and `.tui-job.json` live. Defaults to `<job-stem>_produce` next to the job. |
| `--device auto\|cuda\|rocm\|xpu\|cpu` | Device forwarded to `melos produce`. |
| `--max-attempts` | Retry budget forwarded to `melos produce` (default 3). |
| `--snapshot` | Print the current `ui-state/1` JSON and exit. Works without Textual and without a terminal. |

Opening the TUI never starts a render. If Textual is missing, Melos prints an install hint and exits 2.

## What do I press first?

When the dashboard opens and nothing is running, the idle line says:

```text
Idle — press s to start/resume this step, 1-N to switch steps, ? for help
```

1. Press `?` if you want the in-app cheat sheet. Press `Esc` or `?` again to close it.
2. Press `1` to look at job validation, `2` for production, or `3` for provenance verify. Step 2 is the usual place to work.
3. Press `s` to start or resume the active step.
4. Watch the health bar. If a yellow banner appears, press `i` on the failed take before spending more GPU time.
5. Press `q` to leave the screen. A running render keeps going. Re-open `melos tui` later to reattach.

## Numbered workflow

1. Validate the job on Step 1 (`1`, then `s`) or with `melos validate job.json --json`.
2. Produce on Step 2 (`2`, then `s`). Melos renders a take, runs QA, and retries until a take passes or `--max-attempts` is used up.
3. If a take fails, read the failure code and the metric-versus-threshold lines in the table and inspector. Fix lyrics, caption, or references in the song project if the banner says the same code keeps repeating.
4. If you want another take without losing the previous one, mark nothing special and press `r`. Melos archives the current take under `history/take_NN/` and renders with a new seed. `job.json` is not rewritten.
5. If a previous run was interrupted, press `s` on Step 2. Resume reuses a passing shipped take, or continues the remaining takes without overwriting finished ones.
6. When a take ships, switch to Step 3 and press `s` to verify hashes.
7. Listen to the released file. Automated QA can miss musical problems.

## Keybinding cheat sheet

| Key | Action |
| --- | --- |
| `s` | Start or resume the active step. |
| `r` | Re-roll this track. Previous takes are archived first. |
| `1` `2` `3` | Switch Validate / Produce / Verify. |
| Up / Down | Move through takes. Mouse-wheel scrolling also stays put while a job refreshes. |
| Space | Mark or unmark the highlighted take. |
| Enter or `i` | Open the QA inspector modal. Escape closes it. |
| `l` | Show or hide the raw log pane. |
| `c` | Toggle the optional Tier 2 critic (`--critic`). |
| `n` | Toggle stem separation (`--no-separate`). |
| `b` | Toggle `--allow-best-effort`. |
| `x` | Stop the running job. Confirms with `y` / `n`. |
| `q` or Ctrl+C | Detach. Leaves a running job alive. |
| `f` | Reload state from disk. |
| `?` | Open or close help. |
| Tab | Move focus between the table and the log. |

While a command is running, start, re-roll, step changes, and option toggles are refused with `A command is already running.`

## Reading the health bar

The health bar is the first place to look:

```text
Passed 1  Failed 1  Retrying 1  Active 1  Pending 1  Skipped 0  50%  Elapsed 1:12  ETA 2:04  Worker PID 12345 alive
```

| Field | Meaning |
| --- | --- |
| Passed | Takes that cleared QA. |
| Failed | Takes that failed QA or were interrupted. |
| Retrying | A take that is running on attempt 2 or later. |
| Active | Takes currently rendering or in QA. |
| Pending | Takes not started yet. |
| Skipped | Reused takes from a resume. |
| `%` | Share of takes that have finished. |
| Elapsed / ETA | Wall time so far and a rolling estimate from recent take durations. |
| Worker | `idle`, or the live PID. `detached` means the TUI reattached to a job that kept running. |

The live line under the banner shows inner-step progress parsed from the job log, such as `attempt 2 · QA` or denoise `12/50` when the engine prints it.

You can keep a later take selected, or scroll the table with the mouse wheel, while a job is running. The dashboard updates statuses in place and does not jump the list back to the top.

GPU vitals appear when `nvidia-smi` or `rocm-smi` is installed. Missing tools simply show `GPU: not available`.

## Anomaly banner

A yellow banner appears when:

- one or more takes failed QA, with the concrete failure codes;
- a retry is underway, because repeated failures often mean a systemic problem;
- consecutive takes failed with the same code, for example `PIERCING_HIGH_OCTAVE`;
- every recorded take failed and nothing passed.

Treat a repeated code as a job or caption problem, not as bad luck. Inspect the take, then change the song project or re-roll after you understand the code.

Common codes: `VOCAL_FORMANT_MISMATCH`, `PIERCING_HIGH_OCTAVE`, `MISSING_REQUIRED_ANCHOR`, `LYRIC_RECALL_LOW`, `LYRIC_QA_UNAVAILABLE`, `BRIDGE_GENDER_MISMATCH`, `VOCAL_TOO_CONTINUOUS`, `PHRASE_TOO_LONG`, `MELODY_TOO_BOUNCY`, `BACKING_NOT_PERCUSSIVE`, `CLIPPING_OR_SEAM`, `TRAILING_SILENCE_LONG`, `RENDER_FAILED`, `QA_GATE_FAILED`.

## QA inspector

The right-hand pane follows the highlighted take: status, attempt, failure codes, and the measured QA values next to the threshold that was applied. Artifact and manifest paths are listed under those lines.

When a take fails QA, each finding is written in plain words, for example:

```text
lyric recall 0.52 (fail below 0.70)
register share above 380 Hz 0.18 (fail above 0.10)
loudness -18.4 LUFS (fail outside -16.0 +/- 1.5)
formant mismatch share 0.35 (fail above 0.20)
```

Those lines are stored on each attempt in `manifest.json` as `qa_findings`, and also in `attempt_NN/loop_qa.json`. Older manifests that only have `failure_codes` or `checks` still open; the inspector rebuilds the same wording from the recorded metrics when it can, and otherwise shows the failure codes.

Press Enter or `i` for the modal. It lists the take id, status, error, the same QA metric lines, artifact path, manifest path, release path, QA report path, and archived take manifests. Missing paths show `not available`. Escape closes the modal.

The table columns are ID, Section, Status, Duration, Attempt / Seed, and QA. The QA cell shows the metric-versus-threshold findings when they exist. Marked rows are prefixed with `*`.

Periodic refreshes update take rows in place. Selecting a take past the first page, or scrolling with the keyboard or mouse wheel, keeps the same scroll offset while a job is running.

## Marking and re-rolling takes safely

Melos re-roll is track-level, not a surgical edit of one attempt row. Pressing `r` always:

1. Archives `manifest.json`, `qa_loop_report.json`, release files, and `attempt_*` directories into the next `history/take_NN/` folder.
2. Leaves unrelated files in the output directory alone.
3. Chooses a new seed from the job and archived manifests (`max(seed) + 9973`).
4. Renders a new take without modifying `job.json`.

A passing take is never overwritten in place. Resume of a passing shipped take renders nothing and marks the recorded attempts `reused`. Resume after an interruption keeps every finished take on disk and continues with the next unfinished attempt. A finished failed loop has no remaining takes; press `r` to archive it and re-roll.

Do not delete `history/` if you may want an earlier take. `--allow-best-effort` still exports only `best_effort.*`, never a failing `release.*`.

## Detach, SSH drops, and reboots of the client

Long renders are detached from the TUI process:

- Starting a step writes `<out-dir>/.tui-job.json` with the worker PID, command, log path, and event path.
- stdout/stderr go to `<out-dir>/.tui-job.log`. Progress events go to `<project-dir>/.melos/ui/<step>.events.jsonl`.
- `q`, Ctrl+C, closing the terminal, or an SSH hangup (`SIGHUP`) **detach only**. Generation and QA keep running on the GPU host.
- `x` is the only stop action. It asks `y` to send SIGTERM to the worker process group, or `n` to keep running.
- Reopening `melos tui` against the same job and output directory reattaches to a live PID, restores the log tail, and continues the health bar.

If the GPU host itself reboots, the worker is gone. Reopen the TUI, inspect leftover `attempt_*` directories, then press `s` to resume.

Do not kill the worker PID by hand unless you mean to stop the render. Prefer `x` then `y` so Melos can clean up descendants.

## Power loss and hard reboot

Pithos hardware may lose power without warning. Melos treats that as a normal recovery case:

1. As soon as a take finishes QA, Melos writes that take's files and updates `manifest.json` atomically (temporary file, `fsync`, then rename). A power cut can lose only the single in-flight take. A torn or half-written manifest is not left behind.
2. Finished `attempt_NN/` directories stay on disk. Resume never overwrites a take that already checkpointed.
3. After a hard reboot, `.tui-job.json` may still name the old worker PID. The TUI treats a dead or reused PID as stale, marks the worker idle, and keeps the completed takes visible.
4. Press `s` on Step 2 to resume. Melos skips finished takes, redoes only the interrupted in-flight take if needed, and continues until a take passes or `--max-attempts` is used up.
5. If every allowed take already finished and none passed, resume does not start over. Press `r` to archive that finished failed loop and render a new take.

Client SSH drops are different from GPU-host power loss: `q` or `SIGHUP` leaves the worker running. Host power loss stops the worker; the checkpointed takes are what make the next `s` safe.

## Headless snapshot

```fish
melos tui job.json --snapshot
```

This prints `ui-state/1` and exits. Use it from scripts or when you only need the current health counts.

## Related docs

- [Operator runbook](RUNBOOK.md)
- [Terminal UI specification](tui-spec.md)
- [README](../README.md)
