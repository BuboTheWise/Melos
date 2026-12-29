# Path discovery

Hermes agents and humans should not need to know where checkouts live. `melos where` finds them.

## Resolution order

1. Environment variables: `MELOS_HOME`, `OPSIS_HOME`, `PITHOS_MUSIC_HOME`
2. Shared config `/home/<user>/.config/bubo/paths.toml` with keys `opsis_home`, `melos_home`, `pithos_music_home`, `project_roots`
3. Installed package location
4. Bounded marker-file search of `/home/<user>/Desktop` and `/home/<user>`

On first run, Melos writes discovered values back to the shared config. `MELOS_HOME` is the Melos checkout. Engine installs stay under `/home/<user>/.local/share/melos` unless `MELOS_INSTALL_DIR` is set.

## Commands

```fish
melos where
melos where --json
melos projects
melos projects --json
```

Default output is numbered steps, a PASS/FAIL table, and a `next:` hint. `--json` is for agents. Exit codes are the same either way: `0` when the required root is present, `2` when it is missing.

## `melos where --json` shape

```json
{
  "schema": "melos-where/1",
  "ok": true,
  "melos_home": "/home/<user>/Melos",
  "opsis_home": "/home/<user>/Opsis",
  "pithos_music_home": "/home/<user>/songs",
  "project_roots": ["/home/<user>/songs"],
  "tracks_dir": "/home/<user>/songs/tracks",
  "venv_binary": "/home/<user>/Melos/.venv/bin/melos",
  "python": "/home/<user>/Melos/.venv/bin/python",
  "skills_dir": "/home/<user>/Melos/skills",
  "models": {
    "install_dir": "/home/<user>/.local/share/melos",
    "engine_dir": "/home/<user>/.local/share/melos/ace-step-1.5",
    "engine_present": false,
    "checkpoints_dir": "/home/<user>/.local/share/melos/checkpoints",
    "checkpoints_present": false
  },
  "sources": {
    "melos_home": "package",
    "opsis_home": "missing",
    "pithos_music_home": "env:PITHOS_MUSIC_HOME"
  },
  "config_file": "/home/<user>/.config/bubo/paths.toml",
  "missing": [],
  "errors": [],
  "hints": [],
  "next_command": "'/home/<user>/Melos/.venv/bin/melos' projects --json",
  "human_command": "'/home/<user>/Melos/.venv/bin/melos' where --json",
  "config_written": true
}
```

Every Melos verb's `--json` output also includes `human_command` (fish-ready, absolute paths) and `next_command` when a follow-up is known. Long jobs also include `detach_command` and `reattach_command`.

`melos where` also reports `installed_version`, `min_cli_version` from the skill frontmatter, `version_ok`, and `install.stale`. On a version mismatch or a stale non-editable install it sets `ok` to false and puts the exact fish update command in `hints[]` and `next_command`.

## Status, doctor, clean, and notifications

```fish
melos status
melos status --json
melos doctor
melos doctor --json
melos clean
melos clean --json
melos clean --apply
```

`melos status` lists running or detached jobs with track, step, take, progress, ETA, worker PID, alive flag, last log line, and fish reattach/stop commands.

`melos doctor` reports free VRAM, loaded Ollama models and the unload command, ffmpeg, backend/model files, and free disk, each with a fix hint.

`melos clean` is a dry-run by default. It never deletes finished takes, checkpoints, or manifests. Pass `--apply` to delete the listed candidates.

Optional notifications live in `/home/<user>/.config/bubo/notify.toml` and stay off until `enabled = true`. The file may set a generic `webhook_url` and/or a `command` hook. Melos sends `done`, `failed`, or `worker_died`. Do not commit that file.

## `melos projects --json` shape

```json
{
  "schema": "melos-projects/1",
  "ok": true,
  "where": {
    "melos_home": "/home/<user>/Melos",
    "pithos_music_home": "/home/<user>/songs",
    "tracks_dir": "/home/<user>/songs/tracks"
  },
  "projects": [
    {
      "root": "/home/<user>/songs",
      "tracks_dir": "/home/<user>/songs/tracks",
      "tracks": [
        {
          "id": "01-demo",
          "path": "/home/<user>/songs/tracks/01-demo",
          "job": "/home/<user>/songs/tracks/01-demo/job.json"
        }
      ]
    }
  ],
  "errors": [],
  "hints": [],
  "next_command": "'/home/<user>/Melos/.venv/bin/melos' produce '/home/<user>/songs/tracks/01-demo/job.json' --json",
  "human_command": "'/home/<user>/Melos/.venv/bin/melos' projects --json"
}
```
