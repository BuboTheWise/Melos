# Melos

> For it was Hermes who first made the tortoise a singer.
>
> *Homeric Hymn to Hermes* (ll. 1–29), trans. Hugh G. Evelyn-White (1914)

*Melos* (Greek μέλος) means "song" or "melody". In the hymn, Hermes builds the first lyre on the day he is born and plays it by midday; this project is a tool for making songs, and it is meant to sit alongside Hermes Agent.

**Melos** is an open-source, local-first AI music production framework: a declarative render engine, an automated audio and lyric QA gate, verifiable provenance manifests, and a native Hermes Agent plugin. It runs standalone on any Linux machine with a supported GPU (or on CPU), and it is planned as an optional empowerment module for [Project Pithos](https://github.com/BuboTheWise/Pithos).

Melos is **genre-agnostic, artist-agnostic, and vocal-profile-agnostic**. Genre, mood, vocal constraints, key, tempo, loudness targets, reference audio, and QA thresholds belong to each user's song project, in its profile and `job.json` files. They are never hardcoded in Melos.

## Status

**Spec and requirements stub.** This repository currently holds only the general specification and requirements:

- [docs/SPEC.md](docs/SPEC.md): architecture specification
- [docs/REQUIREMENTS.md](docs/REQUIREMENTS.md): testable requirements
- [AGENTS.md](AGENTS.md): guidelines for autonomous development agents

No code or tools have been migrated yet. The core CLI tools and the Hermes plugin will be added after an OPSEC audit of the existing tooling. Until then, nothing here is installable or runnable.

## What Melos is planned to do

- **Declarative jobs.** A `job.json` describes a render: `text2music` generation, `cover` conditioning on reference audio, surgical `repaint` edits of a phrase or time window, multi-variant sweeps, and beat-aligned splicing.
- **Local rendering.** ACE-Step 1.5 on NVIDIA CUDA, AMD ROCm, or a CPU fallback, with no mandatory cloud APIs.
- **Automated QA.** Whisper word-level lyric and enunciation checks, acoustic voice-profile, register, and backing-texture checks built without Meta or Google models, loudness (LUFS) and clipping checks, and an optional local multimodal critic such as Qwen-Omni.
- **Verifiable provenance.** Each render records the model checkpoint, seed, prompt and lyrics hashes, QA metrics, and the output SHA-256, so a result can be traced and reproduced.
- **Adaptive execution.** An orchestrator runs locally by default and can fan heavy sweeps out to free peer GPU workers through Hermes Kanban cards, falling back to local execution automatically.
- **Hermes integration.** A native Hermes plugin and a Hermes Desktop Music Card with waveform seek, loop, synced Whisper lyrics, local `ffmpeg` export, and a Music Library tab.

## Separation of concerns

| Melos (this repository) | A song project (a separate data repository) |
|---|---|
| Engine, QA gate, provenance, CLI, Hermes plugin | `job.json` files, lyrics, profiles, reference audio, renders |
| Song-agnostic defaults | Per-project `vocal_profile`, genre, style, and QA rules |

## License

[MIT](LICENSE), Copyright (c) 2026 BuboTheWise.
