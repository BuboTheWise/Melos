# Melos Native Hermes Agent Plugin

Self-contained Hermes Agent plugin for Melos with zero third-party plugin runtime dependencies (LIC-3).

## Installation

Copy or symlink `hermes_plugin/` into your local Hermes plugins directory without modifying `~/.hermes/hermes-agent`:

```bash
mkdir -p ~/.hermes/plugins
ln -s /path/to/Melos/hermes_plugin ~/.hermes/plugins/melos
```

Validate with Hermes CLI (when installed):

```bash
hermes plugins validate
hermes plugins doctor --ci
```

## Provided Tools

- `music_render` — Non-blocking render queue (`wait_seconds`, `MEDIA: <path>` lines, Desktop Music Card payload)
- `music_validate` — Validate `melos-job/1` JSON
- `music_doctor` — Preflight check
- `music_library` — Read-only local render & provenance index
- `music_status` — Local backend, queue depth, and optional LAN worker status
- `music_job` / `music_jobs` / `music_cancel` — Background job management

## Optional LAN GPU Worker Bridge

Configure peer workers in `~/.hermes/melos-workers.json` (git-ignored, never committed) and pass any bearer token exclusively via the `MELOS_WORKER_TOKEN` environment variable. If no worker is configured or reachable, Melos falls back automatically to local execution.
