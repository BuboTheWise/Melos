# Melos

> For it was Hermes who first made the tortoise a singer.
>
> *Homeric Hymn to Hermes* (ll. 1–29), trans. Hugh G. Evelyn-White (1914)

*Melos* (Greek μέλος) means "song" or "melody". In the hymn, Hermes builds the first lyre on the day he is born and plays it by midday; this project is a tool for making songs, and it is meant to sit alongside Hermes Agent.

**Melos** is an open-source, local-first AI music production framework: a declarative render engine, an automated audio and lyric QA gate, verifiable provenance manifests, portable Shareable Sonic Profiles, and a native Hermes Agent plugin. It is designed to empower the lowest common denominator first—so a standalone 16 GB unified-memory box running a small ~9B model can drive the full studio workflow via deterministic CLI verbs, prescriptive QA hints, and automatic VRAM handoff—while scaling up seamlessly on workstation GPUs. It is also planned as an optional empowerment module for [Project Pithos](https://github.com/BuboTheWise/Pithos).

Melos is **genre-agnostic, artist-agnostic, and vocal-profile-agnostic**. Genre, mood, vocal constraints, key, tempo, loudness targets, reference audio, and QA thresholds belong to each user's song project, in its profile and `job.json` files. They are never hardcoded in Melos (`qa.vocal_profile` defaults to `"any"`).

## Status

**v0.1 core CLI + QA + provenance migrated.** The OPSEC-scrubbed, genre-agnostic Python package (`src/melos/`), studio CLI verbs, Hermes skill stub (`skills/melos/SKILL.md`), and automated `pytest` suite are live on `main`:

- [docs/SPEC.md](docs/SPEC.md): architecture specification
- [docs/REQUIREMENTS.md](docs/REQUIREMENTS.md): testable requirements
- [AGENTS.md](AGENTS.md): guidelines for autonomous development agents
- [skills/melos/SKILL.md](skills/melos/SKILL.md): small-model-friendly Hermes studio playbook

## Quick start

```bash
pip install -e .
melos doctor --json
melos validate job.json --json
melos analyze north-star.wav --out-dir ./cache --json
melos qa candidate.wav --vocal-stem vocals.wav --north-star north-star.wav --json
melos verify manifest.json --json
```

## Studio CLI verbs

Every verb supports `--json` for deterministic automation by local LLM agents:

- `melos doctor`: read-only preflight (Python, `ffmpeg`/`ffprobe`, audio packages, Ollama VRAM handoff reachability, offline flags).
- `melos validate <job.json>`: validates `melos-job/1` schemas, positive-only captions, and LIC-2 model policy (zero Meta/Facebook or Google models).
- `melos analyze <audio>`: pre-calculates and caches `analysis.json` (beat grid, silent-gap map, per-section F0/formant/grit baselines, word timestamps) so constrained hosts never re-analyze the north star.
- `melos qa <audio>`: Tier 1 deterministic QA gate (voiced + whispered/unvoiced LPC formant voice-profile check, register, backing grit, loudness/clipping, north-star similarity, edit integrity, word-level lyrics) with prescriptive plain-English `hints[]`.
- `melos fix-word`: vocal-only stem splice (`inst_exact = src_mix - src_vocal`, linear RMS match, raised-cosine fades) so original backing stays untouched.
- `melos tighten-gap`: beat-locked silent-gap tightening using cached `analysis.json`.
- `melos cover-sweep`: validates and plans multi-variant cover sweeps with optional `--unload-ollama` VRAM handoff.
- `melos verify <manifest.json>`: recomputes SHA-256 hashes for outputs and QA artifacts.
- `melos profile export` / `import`: portable **Shareable Sonic Profiles** (`melos-sonic-profile/1`) to share a sound recipe and acoustic baselines without copyrighted audio or personal metadata.

## Separation of concerns

| Melos (this repository) | A song project (a separate data repository) |
|---|---|
| Engine, QA gate, provenance, CLI, Hermes plugin | `job.json` files, lyrics, profiles, reference audio, renders |
| Song-agnostic defaults (`vocal_profile: "any"`) | Per-project `vocal_profile`, genre, style, and QA rules |

## License

[MIT](LICENSE), Copyright (c) 2026 BuboTheWise.
