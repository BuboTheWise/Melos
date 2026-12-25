# Melos

> For it was Hermes who first made the tortoise a singer.
>
> *Homeric Hymn to Hermes* (ll. 1–29), trans. Hugh G. Evelyn-White (1914)

*Melos* (Greek μέλος) means "song" or "melody". In the hymn, Hermes builds the first lyre on the day he is born and plays it by midday; this project is a tool for making songs, and it is meant to sit alongside Hermes Agent.

**Melos** is an open-source, local-first AI music production framework: a declarative render engine, an automated audio and lyric QA gate, verifiable provenance manifests, portable Shareable Sonic Profiles, structured Lyric Intent & Liner Notes, Mode C Adaptive Orchestrator routing, and a native Hermes Agent plugin with Desktop UI. It is designed to empower the lowest common denominator first—so a standalone 16 GB unified-memory box running a small ~9B model can drive the full studio workflow via deterministic CLI verbs, prescriptive QA hints, and automatic VRAM handoff—while scaling up seamlessly on workstation GPUs. It is also planned as an optional empowerment module for [Project Pithos](https://github.com/BuboTheWise/Pithos).

Melos is **genre-agnostic, artist-agnostic, and vocal-profile-agnostic**. Genre, mood, vocal constraints, key, tempo, loudness targets, reference audio, and QA thresholds belong to each user's song project, in its profile and `job.json` files. They are never hardcoded in Melos (`qa.vocal_profile` defaults to `"any"`).


## Shareable Sonic Profiles

A core Melos idea is **sharing a sound**. A portable sonic profile lets someone else adopt a project's sound and make original music from it, including on a standalone 16 GB box.

A profile is `profile.json` plus anonymized target acoustic baselines taken from the north-star `analysis.json`, a positive-only caption recipe, and optionally a CC0 or self-owned reference slice of about 30 seconds, or a LoRA adapter. It must not contain copyrighted third-party audio or personal metadata. Export and import use `melos profile export` and `melos profile import`, either as `melos-sonic-profile/1` JSON or as a verified `.melos-profile.zip` bundle.

## Lyric Intent and Liner Notes

Alongside every track's lyrics, Melos keeps a structured **Lyric Intent & Liner Notes** document (`lyrics/intent.md`). It records the song's overall thesis and a per-section Intent / Philosophy & Meaning breakdown: what each verse, chorus, bridge, and outro means, and which references and themes it anchors.

That document has two jobs. It keeps small local models (about 9B) locked onto the songwriter's actual message during lyric drafting and surgical word revisions, instead of drifting into generic rhymes. It also supplies clean listener-facing liner notes and song documentation. Scaffold and check it with `melos intent init` and `melos intent validate`.

## Status

**Melos v1.0 live on `main`.** All six v1 milestones are implemented and verified offline with `pytest`:

- [docs/SPEC.md](docs/SPEC.md): architecture specification
- [docs/REQUIREMENTS.md](docs/REQUIREMENTS.md): testable requirements
- [AGENTS.md](AGENTS.md): guidelines for autonomous development agents
- [skills/melos/SKILL.md](skills/melos/SKILL.md): small-model-friendly Hermes studio playbook
- [hermes_plugin/README.md](hermes_plugin/README.md): self-contained native Hermes Agent plugin & Desktop UI

## Quick start

```bash
pip install -e .
melos bootstrap --cpu --dry-run --json
melos doctor --json
melos validate job.json --json
melos analyze north-star.wav --out-dir ./cache --json
melos qa candidate.wav --vocal-stem vocals.wav --north-star north-star.wav --json
melos route job.json --dry-run --json
melos verify manifest.json --json
```

## Studio CLI verbs

Every verb supports `--json` for deterministic automation by local LLM agents:

- `melos bootstrap`: idempotent local setup (`--cuda`, `--rocm`, `--xpu`, `--cpu`, `--from-media`) with pinned ACE-Step 1.5 commits and fail-closed SHA-256 verification.
- `melos doctor`: read-only preflight (Python, `ffmpeg`/`ffprobe`, audio packages, pin verification, Ollama VRAM handoff reachability, offline flags).
- `melos validate <job.json>`: validates `melos-job/1` schemas, positive-only captions, and LIC-2 model policy (zero Meta/Facebook or Google models).
- `melos run <job.json>`: executes ACE-Step 1.5 part renders with automatic Ollama `keep_alive: 0` VRAM handoff, `-1.0 dBTP` linear mastering, Tier 1 QA, and provenance manifests.
- `melos analyze <audio>`: pre-calculates and caches `analysis.json` (BS-RoFormer/Mel-RoFormer/MDX stems via `audio-separator`, `faster-whisper` word sidecars, beat grid, silent-gap map, per-section F0/formant/grit baselines) with SHA-256 cache reuse.
- `melos qa <audio>`: Tier 1 deterministic QA gate (voiced + whispered/unvoiced LPC formant voice-profile check with configurable `qa.*` overrides, register, backing grit, loudness/clipping, north-star similarity, edit integrity, word-level lyrics), optional Tier 2 local multimodal critic (`--critic-out`), and prescriptive plain-English `hints[]`.
- `melos fix-word`: vocal-only stem splice (optionally backed by `--repaint`) so original backing stays untouched.
- `melos tighten-gap`: beat-locked silent-gap tightening using cached `analysis.json`.
- `melos cover-sweep`: plans or executes multi-variant cover sweeps with ranked `comparison.json` / `comparison.md`.
- `melos route <job.json>`: Mode C Adaptive Orchestrator routing plan using local git-ignored `~/.hermes/melos-workers.json` with 100% local fallback.
- `melos verify <manifest.json>`: recomputes SHA-256 hashes for outputs and QA artifacts.
- `melos profile export` / `import`: portable **Shareable Sonic Profiles** (`melos-sonic-profile/1` JSON and verified `.melos-profile.zip` bundles with optional CC0/self-owned `<=30s` reference slice, SHA-256 manifest, and strict OPSEC scanning).
- `melos intent init` / `validate`: structured **Lyric Intent & Liner Notes** (`lyrics/intent.md`) kept alongside every track's lyrics.

## Native Hermes Agent plugin

Install `hermes_plugin/` into `~/.hermes/plugins/melos` (never modifying `~/.hermes/hermes-agent`). Provides `music_render`, `music_validate`, `music_doctor`, `music_library`, `music_status`, `music_job`, `music_jobs`, and `music_cancel`, a non-blocking async job queue, an optional LAN GPU worker bridge, and the Hermes Desktop `tool-media` Music Card & Music Library tab.

## Separation of concerns

| Melos (this repository) | A song project (a separate data repository) |
|---|---|
| Engine, QA gate, provenance, CLI, Hermes plugin | `job.json` files, lyrics, profiles, reference audio, renders |
| Song-agnostic defaults (`vocal_profile: "any"`) | Per-project `vocal_profile`, genre, style, and QA rules |

## License

[MIT](LICENSE), Copyright (c) 2026 BuboTheWise.
