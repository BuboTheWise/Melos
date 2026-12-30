# Melos Requirements

Status: **requirements stub**. Each requirement is written so it can be checked once the tools are migrated. Requirement ids are stable.

## 1. Functional requirements

| ID | Requirement | Check |
|---|---|---|
| FR-1 | Melos renders a valid `job.json` end to end in `text2music` mode and writes the master, review encode, QA results, and provenance manifest. | Run a sample job; all outputs exist and the manifest verifies. |
| FR-2 | `cover` mode conditions on `src_audio` and optional `reference_audio`, honoring `audio_cover_strength`. | A cover job records these inputs in its manifest and keeps the source duration. |
| FR-3 | Surgical `repaint` regenerates only the window between `repainting_start` and `repainting_end`. | Audio outside the window matches the source within the configured tolerance, or only the window is spliced back. |
| FR-4 | Multi-variant sweeps render every variant and write `comparison.json` and `comparison.md` ranked by the documented rule. | A sweep with N variants produces N variant folders and both comparison files. |
| FR-5 | Beat-aligned splicing keeps declared source spans untouched, matches loudness before splicing, and supports tightening a silent gap on beat boundaries. | Kept spans correlate with the source at or above the configured minimum; splice points fall on beats when alignment is requested. |
| FR-6 | Automated QA runs Tier 1 gates: Whisper word-level lyric and enunciation checks, voice profile, register, backing texture, key, loudness, clipping, style, and edit integrity. | Each gate reports pass, fail, skipped, or reported-only, and any hard failure fails the render. |
| FR-7 | An optional local multimodal critic writes `critic.json` and never changes Tier 1 pass or fail. | With the critic unavailable, a fallback `critic.json` is written and the Tier 1 result is unchanged. |
| FR-8 | Every passing render has a provenance manifest with job hash, engine commit, checkpoint hashes, seeds, caption and lyrics hashes, QA metrics, and output SHA-256 values. | The verify command passes on an untouched render and fails after any output is modified. |
| FR-9 | Mode C runs locally by default and fans sweeps out to free roster workers through Kanban cards, falling back locally when none are available. | With no roster, all work runs locally; with a busy worker, it is skipped without error. |
| FR-10 | The Hermes plugin exposes `music_render`, `music_validate`, `music_doctor`, `music_library`, `music_status`, `music_job`, `music_jobs`, and `music_cancel`, and renders return `MEDIA:` lines. | `hermes plugins validate` and `hermes plugins doctor --ci` pass with zero security-scan warnings. |
| FR-11 | The Hermes Desktop Music Card provides waveform seek, Play/Pause, Loop, synced Whisper lyrics, local `ffmpeg` export, and reveal in file manager; a Music Library tab lists local renders. | Manual check in Hermes Desktop; older surfaces fall back to the built-in player or path. |
| FR-12 | `music_render` returns a `job_id` when a render exceeds `wait_seconds`, so the chat is never blocked. | A long render returns a `job_id` within `wait_seconds`. |
| FR-13 | Job validation rejects unknown fields, negations in captions, and `cover`/`repaint` parts without `src_audio`. | Invalid sample jobs fail validation with a clear message. |
| FR-14 | Vocal-only stem splicing repairs a phrase by forming `inst_exact = src_mix - src_vocal`, replacing only the linear-RMS-matched patched vocal at natural breath boundaries with raised-cosine fades, and recombining. The source instrumental outside the vocal patch stays unchanged. | A `fix-word` edit leaves the accompaniment identical to the source outside the patched vocal span, and the boundary steps stay below the click tolerance. |
| FR-15 | Voice-profile QA checks whispered or unvoiced spans with spectral centroid, low-band energy, and formants, not F0 alone. | A whispered span whose low-band share and formants match the opposite profile fails, even when F0 is weak or absent. |
| FR-16 | The hybrid cover workflow can recreate a track with a register-matched reference slice of about 30 seconds, then apply an optional vocal-stem repair when a word inherits a source slur or a whispered section has the wrong voice profile. | A cover job records the reference slice; a later vocal-only repair fixes the target word or whisper without replacing the surrounding instrumental. |
| FR-17 | Small-model and constrained-hardware use is supported through deterministic verbs (`melos fix-word`, `melos tighten-gap`, `melos cover-sweep`, `melos qa`, `melos analyze`), prescriptive plain-English `hints[]` in QA JSON, and automatic VRAM handoff that unloads local LLM servers such as Ollama (`keep_alive: 0`) before ACE-Step, stem separation, or Whisper on about 16 GB unified memory. Larger 24 GB+ GPU hosts may run stages in parallel. | A small-model skill can complete a repair by calling the named verb from a QA hint, and a constrained host unloads the local LLM before the heavy audio stage. |
| FR-18 | `melos analyze` precomputes and caches north-star `analysis.json` plus separated stems: Whisper word and line timestamps, beat grid, section boundaries, silent-gap map, and per-section vocal F0, formant, grit, and loudness baselines. Later fix, gap, cover, and QA commands reuse the cache. | A second command on the same north star reuses the cached analysis instead of repeating separation and transcription. |
| FR-19 | Shareable Sonic Profiles export a portable sound: `profile.json`, anonymized acoustic baselines from `analysis.json`, a positive-only caption recipe, and optionally a CC0 or self-owned reference slice of about 30 seconds or a LoRA adapter, with no copyrighted third-party audio and no personal metadata. | Export and import round-trip on a clean profile; a profile containing a personal path or disallowed audio is rejected. |
| FR-20 | Alongside each track's lyrics, Melos supports structured Lyric Intent & Liner Notes: the overall thesis and a per-section Intent / Philosophy & Meaning breakdown for verses, choruses, bridges, and outros, including references and themes. The intent keeps small local models on the songwriter's message during drafting and surgical word revisions, and it is the source for listener liner notes. | `melos intent init` creates `lyrics/intent.md`, and `melos intent validate` fails when Core Thesis, Stanza-by-Stanza Breakdown, or Liner Notes is missing. |

## 2. Hardware and platform requirements

| ID | Requirement | Check |
|---|---|---|
| HW-1 | NVIDIA CUDA is supported. | Bootstrap and doctor pass on a CUDA host. |
| HW-2 | Discrete AMD GPUs (ROCm) and 16 GB unified-memory APUs such as BC-250 plus Intel Arc/Xe GPUs (Vulkan via `acestep.cpp`) are supported with sequential stages and Ollama VRAM handoff (`docs/specs/engine-install.md`). | A full render completes within the memory ceiling. |
| HW-3 | A CPU fallback works for rendering, separation, and QA. | A full render completes on a CPU-only host. |
| HW-4 | Linux is the primary platform. | Install and test on the supported Linux distributions. |
| HW-5 | Melos can be installed as an optional empowerment module for Project Pithos, with its model checkpoints carried on the swappable `PITHOS-MODELS` USB partition, without bloating the default 64 GB Pithos images. | Default images are unchanged in size when Melos is not selected; an offline install from `PITHOS-MODELS` succeeds. |

## 3. Offline and air-gapped operation

| ID | Requirement | Check |
|---|---|---|
| OFF-1 | After installation, rendering, QA, provenance, and the plugin work with no internet connection. | Run the pipeline with networking disabled. |
| OFF-2 | No paid or hosted cloud API is required at runtime. | Dependency and network review shows no required external service. |
| OFF-3 | Bootstrap can install from local media, verifying hashes, for air-gapped hosts. | Offline bootstrap completes and doctor reports ready. |

## 4. Licensing and dependency hygiene

| ID | Requirement | Check |
|---|---|---|
| LIC-1 | The Melos core is MIT licensed. | `LICENSE` present; dependency licenses compatible. |
| LIC-2 | No Meta/Facebook or Google models or derivatives are used by default, and such overrides are refused. | Model inventory and override tests. |
| LIC-3 | The Hermes plugin has zero third-party plugin runtime dependencies. | Plugin dependency list contains only Melos and Hermes public contracts. |
| LIC-4 | Any adapted third-party code keeps its license and notices, recorded in `THIRD_PARTY_NOTICES.md`. | Notices file matches adapted sources. |
| LIC-5 | Upstream engines are called as installed tools, not vendored. | Repository contains no vendored upstream source. |

## 5. OPSEC and metadata hygiene

| ID | Requirement | Check |
|---|---|---|
| OPS-1 | Exported audio has clean metadata tags, with no personal names, paths, hostnames, or software user names. | Tag dump of exported files. |
| OPS-2 | Manifests, reports, and repository files contain no local home paths, usernames, private hostnames, or network addresses. | OPSEC grep before each commit. |
| OPS-3 | The worker roster `~/.hermes/melos-workers.json` is git-ignored and never committed. | `.gitignore` covers it; repository history contains no roster. |
| OPS-4 | Commits are authored and committed as `BuboTheWise <bubo.the.wise@gmail.com>`. | `git log` authorship check. |

## 6. Song-agnostic design

| ID | Requirement | Check |
|---|---|---|
| GEN-1 | No song title, persona, genre, key, tempo, or vocal constraint is hardcoded in Melos. | Code and docs review; defaults are neutral (`qa.vocal_profile` defaults to `any`). |
| GEN-2 | Vocal constraints are set per project through the profile or `job.json` (`qa.vocal_profile`). | The same Melos install serves projects with different vocal profiles without code changes. |
| GEN-3 | Song project data lives outside this repository. | Repository contains tooling and docs only. |

## 7. Terminal UI and shared UI contract

See [tui-spec.md](tui-spec.md).

| ID | Requirement | Check |
|---|---|---|
| UI-1 | `melos` exposes `ui-state/1` from existing jobs and manifests and optional `ui-event/1` NDJSON through `--progress-jsonl`, using only the standard library. | `tests/test_ui_state.py`, `tests/test_ui_manifest.py`, `tests/test_ui_events_cli.py`. |
| UI-2 | `melos tui` uses Textual through the optional `tui` extra; without it, the command prints the installation command and exits 2. | `tests/test_tui_cli.py`. |
| UI-3 | The TUI displays pipeline steps, attempts, progress, ETA, logs, and artifact paths, and executes work only through existing CLI verbs. | `tests/test_tui_dashboard.py`, `tests/test_tui_actions.py`. |
| UI-4 | Resume and re-roll preserve earlier takes; cancel and quit terminate the managed child and its descendants. | `tests/test_ui_melos_takes.py`, `tests/test_ui_controller.py`. |
| UI-5 | A future web or desktop UI can reuse the same state, events, and CLI command boundary. | Layer 1 and controller modules do not import Textual. |
