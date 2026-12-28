# Melos terminal UI specification

Status: **implemented**. This document defines `melos tui`, a keyboard-first terminal view of the Melos pipeline. Melos and Opsis implement the same `ui-state/1` and `ui-event/1` contracts independently; neither package depends on the other. Human operators should start with [TUI-GUIDE.md](TUI-GUIDE.md).

The existing deterministic CLI remains the only way to execute work. A small local model (about 9B) on a standalone 16 GB BC-250 box continues to drive every numbered step through the CLI, without installing or opening the TUI.

## 1. Architecture

```d2
direction: down
engine: Layer 1 - Existing melos CLI verbs {
  shape: rectangle
}
data: Layer 1 - Manifests + NDJSON events {
  state: ui-state/1
}
tui: Layer 2 - melos tui (Textual)
future: Layer 3 - Future web or desktop UI
engine -> data: writes
data -> tui: reads
data -> future: reads
tui -> engine: launches CLI subprocess
future -> engine: launches CLI subprocess
```

| Layer | Responsibility |
|---|---|
| 1. Deterministic engine and state/event contract | Existing CLI verbs, existing manifests, optional NDJSON progress events, and a standard-library-only adapter that produces `ui-state/1`. |
| 2. Thin terminal UI | Textual renders `ui-state/1`, displays logs, and launches existing CLI verbs as managed child processes. |
| 3. Future web/desktop UI | Any later frontend reads the same state and events and invokes the same CLI verbs. |

Rules for every layer:

- The UI never renders, runs QA, chooses seeds, retries, or edits `job.json`, audio, or manifests itself.
- Existing CLI behavior, exit codes, human-readable output, and `--json` output stay unchanged when the new optional flags are absent.
- Existing manifest schemas stay readable. No migration is required.
- VRAM handoff, QA gates, and provenance remain inside the existing CLI.
- v1 targets Linux. Distributed worker routing, sweeps, and surgical audio edits remain available through the existing CLI.

## 2. Pipeline steps and inputs

| Step | id | Label | CLI verb | Source of truth |
|---|---|---|---|---|
| 1 | validate | Validate job | `melos validate` | `job.json` |
| 2 | produce | Produce: render, QA, retry | `melos produce` (alias `melos qa-loop`) | `<out-dir>/manifest.json` |
| 3 | verify | Verify provenance | `melos verify` | `<out-dir>/manifest.json` |

Melos remains song-agnostic. The TUI reads every track name, mode, duration, and seed from the user's job and its manifests.

Definitions used below:

- `<project-dir>` is the directory containing `job.json`.
- `<out-dir>` is `--out-dir` when given, otherwise `<project-dir>/<job-stem>_produce`.
- All paths passed to child commands are absolute, resolved against the current working directory when the TUI starts.
- Event files live in `<project-dir>/.melos/ui/<step>.events.jsonl`. They are local runtime data and must not be committed.

The input is one `melos-job/1` file. Each TUI session shows one track; open another job to view another track.

## 3. Layer 1 — Shared state (`ui-state/1`)

`src/melos/ui_state.py` uses only the Python standard library (Python 3.10+). It must not import Textual, Rich, or any rendering backend.

Example state:

```json
{
  "schema": "ui-state/1",
  "app": "melos",
  "project": {
    "name": "01-demo",
    "input": "/home/<user>/project/job.json",
    "out_dir": "/home/<user>/project/job_produce",
    "hardware_profile": "auto"
  },
  "active_step": "produce",
  "steps": [
    {
      "number": 1,
      "id": "validate",
      "label": "Validate job",
      "status": "queued"
    },
    {
      "number": 2,
      "id": "produce",
      "label": "Produce: render, QA, retry",
      "status": "queued"
    },
    {
      "number": 3,
      "id": "verify",
      "label": "Verify provenance",
      "status": "queued"
    }
  ],
  "items": [
    {
      "id": "attempt-01",
      "label": "01-demo",
      "section": "text2music",
      "stage": "produce",
      "status": "queued",
      "duration_s": 4,
      "attempt": null,
      "seed": 11,
      "artifact": null,
      "error": null
    }
  ],
  "run": {
    "run_id": null,
    "step": null,
    "status": "queued",
    "cancelled": false,
    "elapsed_s": 0,
    "eta_s": null,
    "completed": 0,
    "total": 0,
    "exit_code": null,
    "item_ids": []
  },
  "artifacts": {
    "manifest": null,
    "contact_sheet": null,
    "final": null,
    "review": null,
    "history": []
  },
  "options": {
    "device": "auto",
    "critic": false,
    "no_separate": false,
    "allow_best_effort": false
  },
  "warnings": []
}
```

Field rules:

- Every field shown is always present. Unknown values are `null`.
- Status values for steps, items, and runs are exactly `queued`, `running`, `passed`, `failed`, `reused`. Cancellation is represented by `run.cancelled = true`; a cancelled run has status `failed`.
- `project`, item, and artifact paths are absolute local paths or `null`. Frontends display paths under the current home directory with that prefix replaced by `~`.
- `items` preserves attempt order. Item ids are unique strings.
- `duration_s` is the media duration in seconds. `attempt` and `seed` are integers or `null`.
- `run.elapsed_s` and `run.eta_s` are non-negative seconds. `eta_s = null` means unknown.
- `run.item_ids` lists the items targeted by the current run. `run.total` is its length. `run.completed` counts targeted items whose status is `passed`, `failed`, or `reused`.
- `artifacts.history` is a list of absolute paths, empty when there is no history.
- `warnings` is a list of strings.
- Readers ignore unknown additional fields within version 1. A different major schema is rejected.

### 3.1 Functions in `ui_state.py`

| Function | Behavior |
|---|---|
| `make_item(id, *, label=None, section="", stage="produce", status="queued", duration_s=None, attempt=None, seed=None, artifact=None, error=None) -> dict` | Return one item. `id` is converted to `str`; `label` defaults to that id. |
| `make_state(project, steps, items, active_step, *, artifacts=None, options=None, warnings=None) -> dict` | Return a complete state with `schema = "ui-state/1"`, `app = "melos"`, and the initial run object shown above. If `artifacts` or `options` is omitted, use the defaults shown in the example; if provided, merge the provided keys over a fresh copy of those defaults. |
| `validate_state(state) -> dict` | Return the same state if valid; otherwise raise `ValueError`. Check schema, app, required top-level fields, all status values, unique item ids, and that `active_step` is one of the step ids. |
| `apply_event(state, event) -> dict` | Apply one event in place and return the state, following section 4.3. |

## 4. Layer 1 — NDJSON progress events (`ui-event/1`)

### 4.1 Transport

Add optional `--progress-jsonl PATH` to `melos validate`, `melos produce`, `melos qa-loop`, and `melos verify`.

- The command creates the parent directory, truncates `PATH`, and writes one UTF-8 JSON object per line, flushing after every line.
- Each invocation is one run. `run_id` is `uuid.uuid4().hex[:16]`; `seq` starts at 1 and increases by 1 per event.
- Events never go to stdout or stderr, so `--json` output remains parseable.
- Without `--progress-jsonl`, no event file is written.
- If `PATH` resolves to the command's input file, or its basename is `manifest.json`, `shots.json`, `job.json`, `qa_loop_report.json`, or `qa.json`, reject it before executing: print `--progress-jsonl must name a separate event file` to stderr and return 2.
- If writing an event fails with `OSError`, print one warning to stderr, disable further event writing for that run, and let the command continue.

### 4.2 Event object

```json
{
  "schema": "ui-event/1",
  "app": "melos",
  "run_id": "3f2a9c1d8b7e6a50",
  "seq": 2,
  "type": "item",
  "step": "produce",
  "elapsed_s": 1.5,
  "eta_s": null,
  "item_ids": [],
  "item": {
    "id": "attempt-01",
    "status": "running",
    "stage": "produce",
    "attempt": 1,
    "seed": 11,
    "artifact": null,
    "error": null
  },
  "exit_code": null,
  "cancelled": false,
  "message": null
}
```

Every event contains all of these fields.

| `type` | Meaning |
|---|---|
| `run_started` | First event. The CLI wrapper writes it with empty `item_ids`. The engine may write a second `run_started` once it knows the targeted items; that second event replaces the targeted list. |
| `item` | Updates one work item. `item` is an object with the seven fields shown above. |
| `run_finished` | Last event. Contains `exit_code`, `cancelled`, and an optional `message`. |

`step` is `validate`, `produce`, or `verify`.

### 4.3 Writer, reader, and reducer

Implement these in `src/melos/ui_state.py`:

- `EventWriter(path, step, clock=time.monotonic)` and `EventWriter.emit(type, *, item=None, item_ids=None, exit_code=None, cancelled=False, message=None) -> dict`. Use a `threading.Lock` so concurrent writes do not interleave.
- `event_session(path, step)`: context manager that installs an `EventWriter` in a `ContextVar` and restores the previous value on exit. `current_writer() -> EventWriter | None` returns the active writer.
- `emit_item(id, status, *, stage, attempt=None, seed=None, artifact=None, error=None) -> None`: emit an item event if a writer is active; otherwise do nothing.
- `emit_targets(item_ids) -> None`: emit the second `run_started` with the targeted ids if a writer is active; otherwise do nothing.
- `EventReader(path)` with `poll() -> list[dict]` and a `warnings` list:
  - Open in binary mode and remember the byte offset.
  - A missing file returns an empty list.
  - Return only complete newline-terminated lines. Leave a trailing partial line unread until a later poll.
  - If the file size becomes smaller than the saved offset, restart at offset 0.
  - Skip blank lines. For invalid UTF-8, invalid JSON, a non-object, a wrong schema, or a wrong app, append a warning containing the byte offset and skip that line.
  - Skip events with an unknown `type` and append a warning.
- `apply_event`:
  - `run_started`: if `run_id` differs from `state.run.run_id`, reset `run` to its initial values and store the new `run_id` and `step`. If `item_ids` is non-empty, set `run.item_ids` to that list and set each existing targeted item to `queued`. Set `run.status = "running"`.
  - `item`: find the item by id. If absent, append `make_item(...)` with the event's values. Otherwise always replace `status`, `stage`, and `error`; replace `attempt`, `seed`, and `artifact` only when the event value is not `null`.
  - `run_finished`: store `exit_code` and `cancelled`; set `run.status` to `passed` when `exit_code == 0`, otherwise `failed`. If any targeted item is still `running`, set it to `failed` and set its error to `cancelled` when cancelled, otherwise `run ended before item finished`.
  - Ignore an event whose `run_id` differs from the current run unless it is `run_started`.
  - For every applied event, copy `elapsed_s` and `eta_s` into `run`, recompute `completed` and `total`, and set the matching pipeline step's status to `run.status`.
  - On a successful `run_finished`, before recomputing counts, set `run.item_ids` to the targeted ids that exist in `state.items` and are not `queued`. This excludes unused later attempts when Melos stops after a passing take.
  - Readers return events in file order; the reducer does not store a separate history of sequence numbers.

### 4.4 Timing and ETA

`EventWriter` computes `elapsed_s` from its clock. For ETA it keeps the durations of the last five items that reached `passed` or `failed`, excluding `reused` items.

- Start an item's timer on its first `running` event in the run.
- When the item reaches `passed` or `failed`, record its duration once.
- `eta_s` is `null` until at least one duration is recorded. Then it is the average recorded duration multiplied by the number of targeted items not yet `passed`, `failed`, or `reused`.
- On `run_finished`, `eta_s` is `0` for exit code 0 and `null` otherwise.
- Melos may stop after the first passing attempt, so its ETA is an upper estimate based on `--max-attempts`.

## 5. Layer 1 — Manifest adapter

`src/melos/ui_manifest.py` exposes:

```python
def load_state(
    input_path: str | Path,
    out_dir: str | Path | None = None,
    *,
    step: str = "produce",
    device: str = "auto",
) -> dict: ...
```

It is read-only, uses no Textual imports, starts no subprocesses, and returns a validated `ui-state/1`. If the input file is missing, invalid JSON, or not the expected schema, raise `ValueError` with the input filename and reason. If an optional manifest is missing, treat it as absent. If an optional manifest cannot be parsed or is not an object, treat it as absent and append a warning naming that file. Resolve relative artifact paths against the directory containing the manifest that records them.

### 5.1 Project and options

- `project.name`: job `track`.
- `project.hardware_profile` and `options.device`: the `device` argument.
- Other options start as `false`.

### 5.2 Items

Read `<out-dir>/manifest.json` (`melos-provenance/1`). Create one item per entry in `attempts[]`, in order:

- `id`: `attempt-` followed by the attempt number formatted as two digits, for example `attempt-01`.
- `label`: job `track`.
- `section`: job `mode`.
- `stage`: `produce`.
- `status`: `pass` → `passed`; `fail` or `failed` → `failed`; anything else → `queued`.
- `duration_s`: sum of `parts[].duration_s` when every part has a numeric duration; otherwise `null`.
- `attempt`, `seed`: copied from the attempt.
- `artifact`: recorded `master`, if that file exists.
- `error`: `failure_codes` joined by `, `, or `null` if empty.

If there are no attempts, create one `queued` item `attempt-01` with the job's first seed. If the manifest is absent and `<out-dir>/attempt_NN/` directories exist (an interrupted run), create one `failed` item per such directory, in numeric order, with error `interrupted`, and set `artifact` to its `master.wav` if present.

### 5.3 Steps and artifacts

- Step 1 `validate`: `passed` if `melos.schema.validate_job(job)` returns no errors, otherwise `failed`. Append validation errors to `warnings`.
- Step 2 `produce`: `queued` if there is no manifest and no attempt directory; `passed` if `manifest.qa.status == "pass"` and the shipped file exists; otherwise `failed`.
- Step 3 `verify`: initially `queued`. It becomes `passed` or `failed` only from a verification run in the current session.
- `artifacts.manifest`: `<out-dir>/manifest.json` if it exists.
- `artifacts.final`: `<out-dir>/` plus `manifest.qa_loop.shipped_file`, if that file exists.
- `artifacts.review`: `<out-dir>/qa_loop_report.json` if it exists.
- `artifacts.contact_sheet`: always `null`.
- `artifacts.history`: existing `<out-dir>/history/take_*/manifest.json` files, sorted by take number.


## 6. Layer 1 — Emitting events from the CLI

Wrap command execution in `main()` of `src/melos/cli.py`. When `--progress-jsonl` is present:

1. Validate the event path and enter `event_session`.
2. Emit `run_started`.
3. Call the existing command handler.
4. On return, emit `run_finished` with the returned exit code.
5. On `KeyboardInterrupt`, emit `run_finished` with exit code 130 and `cancelled = true`, then re-raise.
6. On any other exception, emit `run_finished` with exit code 1 and the exception class name, then re-raise.

During an event-enabled command only, install a SIGTERM handler in the main thread that raises `KeyboardInterrupt`, and restore the previous handler afterward. This lets existing cleanup and VRAM restoration run when the TUI cancels a command.

Engine hooks in `src/melos/qa_loop.py`:

- Before the attempt loop, call `emit_targets` with `attempt-01` through the formatted `max_attempts`.
- At the start of each attempt, emit `running` with the attempt number and seed.
- Immediately after each `attempts.append(record)`, emit `passed` or `failed` according to `record["status"]`, with the absolute master path when recorded and the failure codes as `error`.
- When an attempt passes, emit nothing further for unused later attempts.
- `validate` and `verify` emit only run start and finish events.


## 7. Layer 1 — Melos resume and re-roll commands

Existing `melos produce` removes previous release files and rewrites attempt directories. Add mutually exclusive `--resume` and `--reroll` flags to `melos produce` and `melos qa-loop` so the TUI can preserve earlier takes through the CLI.

Add keyword arguments `resume: bool = False` and `reroll: bool = False` to `melos.qa_loop.run_qa_loop`. The orchestrator wrapper already forwards keyword arguments.

1. Validate the job first. An invalid job returns the existing invalid-job report and moves nothing.
2. If neither flag is set, keep existing behavior exactly.
3. Determine whether previous output exists: `manifest.json`, `qa_loop_report.json`, or any `attempt_*` directory in `<out-dir>`.
4. `--resume` with a passing manifest and an existing shipped file: do not render or move files. Emit each recorded attempt as `reused`, and return a report with `schema = "melos-qa-loop/1"`, `ok = true`, `status = "pass"`, `exit_code = 0`, `attempts` from the manifest, `attempts_used` equal to their count, `shipped_file` from `manifest.qa_loop.shipped_file`, and `manifest_file = "manifest.json"`.
5. `--reroll` with previous output: archive the previous take.
6. Archiving: choose the next number after the highest existing `history/take_NN` directory, starting at `take_01`. Move only `manifest.json`, `qa_loop_report.json`, `release.mp3`, `release.wav`, `best_effort.mp3`, `best_effort.wav`, and directories matching `attempt_<digits>` into that new history directory. Leave unrelated files in place.
7. `--resume` of an interrupted run keeps checkpointed takes, skips finished attempts, and continues the remaining attempts with the original job seeds. Each completed take updates `manifest.json` atomically (temp file, fsync, rename). A finished failed loop with no remaining attempts returns the existing fail report without overwriting takes.
8. `--reroll`: collect every seed from the job and from current and archived manifests. Set the in-memory job's `seeds` to `[max(collected seeds) + 9973]`, then run the normal loop. Keep the original job directory so relative input paths still resolve. Do not modify the user's `job.json`.
9. If both `resume` and `reroll` are true in a Python call, raise `ValueError` before changing files.

## 8. Layer 2 — Installation and CLI entry

Add this optional dependency under `[project.optional-dependencies]` in `pyproject.toml`:

```toml
tui = ["textual>=0.86,<9"]
```

Textual is MIT licensed. Do not add it to the base dependencies or the `dev` extra.

```fish
python -m pip install -e ".[tui]"
melos tui job.json --device auto
melos tui job.json --snapshot
```

Arguments:

| Argument | Default | Meaning |
|---|---|---|
| `input` | `job.json` | Melos job file. |
| `--out-dir` | `<project-dir>/<job-stem>_produce` | Output directory shown and used by the TUI. |
| `--device` | `auto` | `auto`, `cuda`, `rocm`, `xpu`, or `cpu`. |
| `--max-attempts` | `3` | Positive integer forwarded to `melos produce`. |
| `--snapshot` | off | Print the initial `ui-state/1` as JSON to stdout and exit 0, without importing Textual. |

Behavior:

- `--snapshot` works without Textual.
- If Textual cannot be imported, print exactly this line to stderr and return 2:
  ```text
  melos tui requires the optional Textual dependency. Install it from the Melos checkout with: python -m pip install -e ".[tui]"
  ```
- Import Textual only inside the TUI module, and import the TUI module lazily from the CLI handler.
- If the input cannot be loaded, print `melos tui: <error>` to stderr and return 2.
- If stdout or stdin is not a terminal and `--snapshot` is absent, print `melos tui requires an interactive terminal; use --snapshot for JSON state` to stderr and return 2.
- Opening the TUI never starts a render.
- Add `src/melos/__main__.py` containing `import sys`, `from melos.cli import main`, and `if __name__ == "__main__": sys.exit(main())`, so `python -m melos` works.

- Before the dashboard is implemented, the interactive handler prints `melos tui: dashboard is not installed in this build` to stderr and returns 2 after the checks above. The dashboard build replaces this placeholder.

The CLI handler builds exactly this `config` dictionary: `input` (absolute path), `out_dir` (absolute path), `device`, and `max_attempts`. A `--max-attempts` value below 1 is an argparse error (exit 2).

## 9. Layer 2 — Read-only dashboard

`src/melos/tui.py` defines `MelosApp(textual.app.App)` with constructor `MelosApp(config: dict)`. `config` contains the parsed CLI values as a plain dictionary with absolute `input` and `out_dir` paths.

The TUI works over SSH, in Alacritty, and inside tmux. It requires no browser, X11, or Wayland session. Use Textual's built-in dark theme.

```text
+-------------------------------------------------------------------------------+
| Melos | <project> | Profile: <hardware profile> | <options>                     |
| Step 1 ... [passed] -> Step 2 ... [running] -> Step 3 ... [queued]             |
+---------------------------------------------+---------------------------------+
| Work items                                  | Overall progress                |
| ID | Section | Status | Duration | Attempt/Seed | Elapsed | ETA               |
|                                             | Live log                        |
+---------------------------------------------+---------------------------------+
| Message line                                                                  |
| Footer keybindings                                                            |
+-------------------------------------------------------------------------------+
```

Widgets and ids:

- `Static#ui-header`: application, project name, hardware profile, and current options.
- `Static#ui-steps`: numbered steps joined by ` -> `, each with a text status badge. Mark the active step with surrounding `>` and `<`, for example `>Step 3 Video production + contact sheet [running]<`.
- `Horizontal#ui-body`: contains `DataTable#ui-items` (width 3 fractions) and `Vertical#ui-side` (width 2 fractions).
- `DataTable#ui-items`: cursor type `row`, columns `ID`, `Section`, `Status`, `Duration`, `Attempt / Seed`. Format duration as `6.5s` or `-`; format attempt and seed as `1 / 1000`, using `-` for null values. Prefix marked rows' ids with `*`.
- `ProgressBar#ui-progress`: overall progress for the current run. If no run has occurred, show completed items out of all items.
- `Static#ui-timing`: `<completed>/<total> | Elapsed <time> | ETA <time>`. Show unknown ETA as `--`.
- `RichLog#ui-log`: scrollable, wrapped, `max_lines=1000`, `markup=False`, `highlight=False`.
- `Static#ui-message`: latest warning or action message.
- `Footer`: keybindings.

At widths below 100 columns, stack the side pane below the table by setting `#ui-body` to vertical layout. Render all project data and log lines as plain text, never as markup.

Read-only keys:

| Key | Action |
|---|---|
| Up / Down | Move through work items. |
| `1`–`3` | Select the active pipeline step and reload its state. |
| Space | Mark or unmark the highlighted item. |
| Enter / `i` | Inspect the highlighted item: open a modal showing its id, status, error, artifact path, manifest path, release path, QA report path, and archived take manifests. Show `not available` for missing paths. Escape closes the modal. |
| Tab | Move focus between the table and log. |
| `f` | Reload state from disk. |
| `q` / Ctrl+C | Quit and restore the terminal. |

Preserve the highlighted item by id across refreshes. Clear marks when changing steps. While idle, refresh from manifests every 1 second. If a refresh fails, keep the last good state and show the error in `#ui-message`.

## 10. Layer 2 — Command mapping

`src/melos/ui_controller.py` is standard-library-only and contains both command construction and subprocess management.

```python
def build_command(config: dict, state: dict, action: str, item_ids: list[str] | None = None) -> list[str]: ...
```

`action` is `start`, `reroll`. Raise `ValueError` with a user-readable message when the action is unavailable. Every returned command starts with `[sys.executable, "-m", "melos"]`. The tables below omit that prefix. Append `--progress-jsonl <project-dir>/.melos/ui/<step>.events.jsonl` to every command.

Common produce arguments: `<input> --out-dir <out-dir> --device <options.device> --max-attempts <config max_attempts>`, followed by each enabled flag: `--critic`, `--no-separate`, `--allow-best-effort`.

| Active step | `start` | `reroll` |
|---|---|---|
| `validate` | `validate <input> --json` | Unavailable: `Select Step 2 to re-roll this track.` |
| `produce` | `produce <common>`, plus `--resume` if previous output exists as defined in section 7 | `produce <common> --reroll` |
| `verify` | `verify <out-dir>/manifest.json --json` | Unavailable: `Select Step 2 to re-roll this track.` |

Additional rules:

- `verify` requires an existing manifest; otherwise raise `No manifest exists; start Step 2 first.`
- A Melos re-roll creates one new take of the whole track, regardless of which attempt rows are marked. The engine chooses the new seed.
- If a reroll is requested with unknown item ids, raise `ValueError`.

## 11. Layer 2 — Managed subprocess lifecycle

`class Controller(config)`:

- `state`: current `ui-state/1`.
- `logs`: `collections.deque(maxlen=1000)` of output lines.
- `running`: true while a managed child has not been finalized.
- `select_step(step)` and `refresh()`: reload through `load_state`. Reject `select_step` while running with `ValueError("A command is already running.")`.
- `start(action, item_ids=None)`: build the command and launch it. If already running, raise `ValueError("A command is already running.")`.
- `poll()`: non-blocking update; read new events, drain queued log lines, update elapsed time, and finalize an exited child.
- `cancel()`: stop the active child and all descendants; no-op when idle.
- `close()`: call `cancel()`; idempotent.

Launch with `subprocess.Popen`:

```python
subprocess.Popen(
    argv,
    shell=False,
    stdin=subprocess.DEVNULL,
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    start_new_session=True,
    env={**os.environ, "PYTHONUNBUFFERED": "1"},
)
```

- Delete the previous event file for that step before launching, if it exists. Never delete manifests or media.
- Read output in one daemon thread, decoding UTF-8 with replacement and splitting on both `\n` and `\r`. Put lines into a queue; only the main thread mutates state.
- Preserve user-selected options across manifest reloads.
- While running, apply events to the in-memory state and do not replace it with manifest reloads.
- On exit, join the reader with a timeout of 1 second, drain remaining logs and events, reload manifests, and retain the finished `run` object. If no `run_finished` event arrived, synthesize the finished state from the exit code.
- If the run was cancelled, mark items that were running before cancellation as `failed` with error `cancelled`, unless the reloaded manifest shows them as `passed` or `reused`.
- Set the finished step's status from the run result. This also records the result of Step 3 verification; retain that verification result until the next produce run.

Cancellation must also stop descendants that create their own sessions:

1. During each poll and at the beginning of cancellation, record all descendants by reading Linux `/proc/<pid>/stat` (parent pid and process start time). Track pid plus start time to avoid acting on a reused pid.
2. Send `SIGINT` to the root child so the CLI can clean up and restore VRAM.
3. Wait up to 5 seconds for the root to exit.
4. Collect descendants again, then send `SIGTERM` to the root process group and every recorded descendant that is still alive.
5. Wait up to 2 seconds, then send `SIGKILL` to any remaining recorded processes and the root process group.
6. Reap the root child. Ignore processes that have already exited.
7. On non-Linux POSIX systems, use the root process group for the same sequence.

After a child exits on its own, terminate any recorded descendants that remain alive using the same SIGTERM/SIGKILL sequence. Cancellation and quitting preserve completed artifacts and checkpoints so the next start can resume.

## 12. Layer 2 — Interactive actions

Connect `MelosApp` to `Controller`. Poll the controller every 0.25 seconds with `set_interval`, append new log lines to `#ui-log`, and update widgets.

| Key | Action |
|---|---|
| `s` | Launch or resume the active step using `start`. |
| `r` | Re-roll marked items, or the highlighted item if none are marked. |
| `c` | Toggle the Tier 2 critic (`--critic`). |
| `n` | Toggle stem separation (`--no-separate`). |
| `b` | Toggle `allow_best_effort`. |
| `x` | Cancel the active command and remain in the TUI. |
| `q` / Ctrl+C | Cancel and clean up any active command, then quit. |

- While a command is running, reject launch, re-roll, step changes, and option changes with the message `A command is already running.`
- Show `ValueError` and launch `OSError` messages in `#ui-message`; keep the TUI open.
- Register `q` and Ctrl+C as priority bindings.
- Run cleanup in `on_unmount`, in a `finally` block around the application, and when the TUI receives SIGTERM or SIGHUP. Restore previous signal handlers on exit.
- Run cancellation without freezing the terminal: use a Textual thread worker for `x`; on quit, finish cleanup before the process exits.

## 13. Layer 3 — Future web/desktop UI compatibility

A future web or desktop UI uses the same core elements: pipeline step bar, work-item table, progress and ETA, log tail, and artifact inspector.

| Access | Allowed boundary |
|---|---|
| Read | `job.json`, `<out-dir>/manifest.json`, `<out-dir>/qa_loop_report.json`, archived manifests, through `melos.ui_manifest.load_state` or `melos tui <input> --snapshot`; NDJSON files through `melos.ui_state.EventReader`; state updates through `apply_event`. |
| Write | Only `melos.ui_controller.build_command` and `Controller`, which invoke the existing CLI verbs. |
| Forbidden | Importing `melos.tui` for backend behavior, writing manifests directly, calling render backends directly, or parsing human-readable logs to determine state. |

Adding optional fields keeps version 1. Removing fields, renaming fields, or changing status meanings requires `ui-state/2` or `ui-event/2`. A change to either shared schema must be mirrored in the Opsis specification. A future local web server, if built, must bind to loopback by default; this specification does not add a server.

## 14. Build units and tests

Eight build units implement this specification. Each unit includes its own tests.

| Unit | Change | Files | Requires | Sections |
|---|---|---|---|---|
| B1 | Shared state and event primitives | `src/melos/ui_state.py`, `tests/test_ui_state.py` | none | 3, 4 |
| B2 | Manifest-to-state adapter | `src/melos/ui_manifest.py`, `tests/test_ui_manifest.py` | B1 | 5 |
| B3 | CLI progress event emission | `src/melos/cli.py`, `src/melos/qa_loop.py`, `tests/test_ui_events_cli.py` | B1 | 4.1, 6 |
| B4 | Preserve takes on resume and re-roll | `src/melos/cli.py`, `src/melos/qa_loop.py`, `tests/test_ui_melos_takes.py` | B3 | 7 |
| B5 | Optional extra and CLI entry | `pyproject.toml`, `src/melos/cli.py`, `src/melos/__main__.py`, `tests/test_tui_cli.py` | B2 | 8 |
| B6 | Read-only Textual dashboard | `src/melos/tui.py`, `src/melos/cli.py`, `tests/test_tui_dashboard.py`, `tests/test_tui_cli.py` | B5 | 9 |
| B7 | Headless command and subprocess controller | `src/melos/ui_controller.py`, `tests/test_ui_controller.py` | B2, B3, B4, B5 | 10, 11 |
| B8 | Interactive TUI actions | `src/melos/tui.py`, `tests/test_tui_actions.py`, `tests/test_tui_dashboard.py` | B6, B7 | 12 |

All tests run offline with temporary directories and synthetic data. Use injected fake backends or fake child processes; no GPU, ACE-Step installation, or model download is needed. Textual tests call `pytest.importorskip("textual")` and run `async with app.run_test(size=(120, 40))` inside `asyncio.run()`, so they do not require an additional async pytest plugin. Controller tests inject fake child commands by monkeypatching `build_command`.
## Disconnect-Safe Detached Execution (SSH / Client Reboot Resilience)

Long-running jobs launched from the TUI MUST survive client disconnects (`SIGHUP`), closed terminal windows, or remote client reboots without interrupting the active render on the GPU host:

1. **Detached launch:** The controller spawns the CLI worker in its own session (`start_new_session=True`, or via `systemd-run --user --scope` when available) with stdout/stderr redirected to a persistent job log file and structured progress written to the persistent NDJSON events file, plus a small job state/PID file (`<out-dir>/.tui-job.json` with `pid`, `command`, `started_at`, `log_path`, `events_path`).
2. **Disconnect vs. Cancel:**
   - Exiting the TUI (`q`) or losing the SSH connection (`SIGHUP`) **detaches only**—it MUST NOT terminate the running worker.
   - Only an explicit **Stop / Cancel** action (`x` / confirmation) sends `SIGTERM` (and cleans up child processes in the worker's process group).
3. **Automatic reattach:** Launching `tui` against a workspace with a live `.tui-job.json` PID automatically reattaches to its event stream and log tail, restoring live progress, ETA, and status with zero interruption.
4. **Future web/desktop parity:** Because job lifetime is decoupled from UI client lifetime, closing a browser tab or desktop client later behaves identically.
