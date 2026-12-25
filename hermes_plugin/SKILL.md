# Melos Hermes Plugin Skill

Use the 8 native Melos plugin tools to run local AI music renders without blocking chat:

1. `music_doctor` — Verify local engine, ffmpeg, and audio-separator availability.
2. `music_validate` — Validate a `melos-job/1` JSON file before rendering.
3. `music_render` — Queue a render (`wait_seconds` default 120; returns `job_id` immediately on longer runs and `MEDIA: <path>` on completion).
4. `music_job` / `music_jobs` / `music_cancel` — Poll or cancel background renders.
5. `music_status` — Inspect local backend, queue depth, and optional LAN GPU worker roster.
6. `music_library` — List verified local renders with QA metadata and provenance status.

Rules:
- Captions are always positive-only (no negations).
- Never hardcode vocal constraints; read `qa.vocal_profile` from the song project profile or job.
- Never commit `~/.hermes/melos-workers.json` or modify `~/.hermes/hermes-agent`.
- For finished tracks, prefer the closed-loop CLI verb `melos produce job.json --json` (alias `melos qa-loop`) over one-shot `music_render` calls. It renders, runs QA (including the vocal naturalness / formant-mismatch "elf" gate), rejects bad takes, remediates deterministically, and retries. If it exits non-zero, follow `next_actions[]`; never ship a take that failed QA. For sharp, clipped styles, set the profile phrasing limits (`qa.max_voiced_duty`, `qa.max_median_phrase_s`, `qa.max_within_phrase_semitones`, `qa.min_backing_percussive_ratio`) so sing-song takes fail with `VOCAL_TOO_CONTINUOUS`, `PHRASE_TOO_LONG`, `MELODY_TOO_BOUNCY`, or `BACKING_NOT_PERCUSSIVE`.
- Never fix vocal register with a DSP pitch shift larger than +/-2 semitones; large formant-frozen shifts cause elf vocals. Re-render natively with a low-register reference anchor instead.
