# Melos

> For it was Hermes who first made the tortoise a singer.
>
> *Homeric Hymn to Hermes* (ll. 1–29), trans. Hugh G. Evelyn-White (1914)

*Melos* (Greek μέλος) means "song" or "melody". In the hymn, Hermes builds the first lyre on the day he is born and plays it by midday; this project is a tool for making songs, and it is meant to sit alongside Hermes Agent.

**Melos** is an open-source, local-first AI music production framework: a declarative render engine, an automated audio and lyric QA gate, verifiable provenance manifests, portable Shareable Sonic Profiles, structured Lyric Intent & Liner Notes, Mode C Adaptive Orchestrator routing, and a native Hermes Agent plugin with Desktop UI. It is designed to empower the lowest common denominator first—so a standalone 16 GB unified-memory box running a small ~9B model can drive the full studio workflow via deterministic CLI verbs, prescriptive QA hints, and automatic VRAM handoff—while scaling up seamlessly on workstation GPUs. It is also planned as an optional empowerment module for [Project Pithos](https://github.com/BuboTheWise/Pithos).

Melos is **genre-agnostic, artist-agnostic, and vocal-profile-agnostic**. Genre, mood, vocal constraints, key, tempo, loudness targets, reference audio, and QA thresholds belong to each user's song project, in its profile and `job.json` files. They are never hardcoded in Melos (`qa.vocal_profile` defaults to `"any"`).

## Verify your install with a Hermes agent

Paste this prompt into a Hermes agent. It contains no machine paths.

```text
Load the melos skill. Run `melos where`. If Melos is missing, clone from github.com/BuboTheWise/Melos and pip install -e. Run `melos doctor`. Run `melos agent-test --backend mock`. If doctor reports no usable GPU here, run the real battery on a GPU host I name over SSH; otherwise run it locally with `--backend real --model <your ollama model>`. Report the PASS/FAIL table, the song paths, and the human_command for each step.
```

The full song-to-video proof lives in the Opsis README (`opsis agent-test --all --with-melos`).

### Run it yourself

```fish
python3 -m venv .venv; and .venv/bin/pip install -e '.[dev]'; and .venv/bin/melos agent-test --backend mock --agent stub
```

See [docs/AGENT-TESTS.md](docs/AGENT-TESTS.md) for how to read the PASS/FAIL table and the real-backend battery.

## Shareable Sonic Profiles

A core Melos idea is **sharing a sound**. A portable sonic profile lets someone else adopt a project's sound and make original music from it, including on a standalone 16 GB box.

A profile is `profile.json` plus anonymized target acoustic baselines taken from the north-star `analysis.json`, a positive-only caption recipe, and optionally a CC0 or self-owned reference slice of about 30 seconds, or a LoRA adapter. It must not contain copyrighted third-party audio or personal metadata. Export and import use `melos profile export` and `melos profile import`, either as `melos-sonic-profile/1` JSON or as a verified `.melos-profile.zip` bundle.

## Starter Style Library

Melos ships a curated library of 13 portable Sonic Profiles in [`src/melos/data/styles/`](src/melos/data/styles/), packaged inside the installed `melos` package (see also [`profiles/README.md`](profiles/README.md)). Each style is a song-agnostic `melos-sonic-profile/1` JSON file described only by musical and acoustic traits: genre, mood, BPM, key, loudness target, a positive-only caption, tags, and target register, grit, and loudness baselines. No audio is bundled.

Library styles keep `qa.vocal_profile` neutral (`"any"`), except the instrumental ambient style (`"instrumental"`). A song project applies its own vocal constraint at sweep time with `--vocal-profile`.

| Style id | BPM | Key | Character |
|---|---:|---|---|
| `dark-techno-electroclash` | 126 | D minor | Cold underground club techno, distorted analog bass, dry beat-locked chest-voice vocal |
| `electro-industrial-grit` | 112 | D minor | Down-tuned industrial guitars, mechanical drums, smoky raspy whisper-to-snarl vocal |
| `electro-industrial-sharp` | 120 | E minor | Dark mechanical drums, staccato guitar stabs, tight bass, dry clipped deadpan low alto vocal with rests between short phrases |
| `darkwave-post-punk` | 122 | A minor | Chorus-drenched bass guitar, gated drums, brooding synth pads, detached vocal |
| `trip-hop-noir` | 86 | C minor | Swung downtempo breakbeat, deep sub-bass, vinyl warmth, close-mic vocal |
| `cyberpunk-neurofunk-dnb` | 172 | F minor | Rolling breakbeats, growling reese bass, sharp rhythmic vocal |
| `dark-americana-outlaw` | 96 | E minor | Gritty acoustic and slide guitar, stomp percussion, weathered storytelling vocal |
| `acoustic-folk-campfire` | 92 | G major | Fingerpicked steel-string guitar, sparse upright bass, natural unhurried vocal |
| `lofi-boom-bap` | 90 | B minor | Dusty swung breaks, warm electric piano, upfront spoken-word or rap delivery |
| `synthwave-nightdrive` | 118 | D minor | Analog arpeggios, gated-reverb snare, retro bassline, cinematic nighttime vocal |
| `dark-cinematic-hybrid` | 100 | D minor | Low strings, hybrid taiko and sub-bass percussion, haunting vocal that builds |
| `crossover-punk-thrash` | 164 | E minor | Fast palm-muted guitars, tight live drums, raw shouted-sung vocal |
| `ambient-modular-drone` | 78 | C minor | Evolving modular pads, deep sub textures, sparse metallic shimmer (instrumental) |

Browse styles with `melos profile list [--tag <tag>] [--dir <custom-dir>] [--json]`. Batch-test one lyrics file across styles with `melos style-sweep`:

```bash
melos profile list --json
melos style-sweep --lyrics lyrics.txt --profiles all --vocal-profile single_female --seeds 101,102 --dry-run --json
melos style-sweep --lyrics lyrics.txt --profiles all --vocal-profile single_female --out-dir ./style-sweep --unload-ollama --json
```

A dry run writes one valid `melos-job/1` per style and seed under `<out-dir>/jobs/` and returns the task list plus a Mode C routing plan, so agents can fan the styles out across GPU workers when a worker roster exists (otherwise everything stays local). A live sweep renders each job, runs Tier 1 QA, and writes ranked `style-sweep-comparison.json` and `style-sweep-comparison.md`. `--mode cover --src-audio <wav>` restyles an existing recording instead of generating from text.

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

For a complete offline walkthrough, see the [operator runbook](docs/RUNBOOK.md). To watch a job as a live health monitor, see the [terminal UI guide](docs/TUI-GUIDE.md).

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
- `melos produce <job.json>` (alias `melos qa-loop`): closed-loop render, QA, reject, remediate, and retry until QA passes; refuses to ship a failing take. `--resume` reuses a passing take or archives a previous take and retries; `--reroll` archives the previous take and renders with a new seed.
- `melos tui [job.json]`: optional Textual health monitor. `--snapshot` prints `ui-state/1` JSON. See [docs/TUI-GUIDE.md](docs/TUI-GUIDE.md).
- `melos pitch-shift <audio>`: guarded DSP pitch shift that refuses shifts beyond +/-2 semitones.
- `melos run <job.json>`: executes ACE-Step 1.5 part renders with automatic Ollama `keep_alive: 0` VRAM handoff, `-1.0 dBTP` linear mastering, Tier 1 QA, and provenance manifests.
- `melos analyze <audio>`: pre-calculates and caches `analysis.json` (BS-RoFormer/Mel-RoFormer/MDX stems via `audio-separator`, `faster-whisper` word sidecars, beat grid, silent-gap map, per-section F0/formant/grit baselines) with SHA-256 cache reuse.
- `melos qa <audio>`: Tier 1 deterministic QA gate (voiced + whispered/unvoiced LPC formant voice-profile check with configurable `qa.*` overrides, register, backing grit, loudness/clipping, north-star similarity, edit integrity, word-level lyrics), optional Tier 2 local multimodal critic (`--critic-out`), and prescriptive plain-English `hints[]`.
- `melos fix-word`: vocal-only stem splice (optionally backed by `--repaint`) so original backing stays untouched.
- `melos tighten-gap`: beat-locked silent-gap tightening using cached `analysis.json`.
- `melos cover-sweep`: plans or executes multi-variant cover sweeps with ranked `comparison.json` / `comparison.md`.
- `melos route <job.json>`: Mode C Adaptive Orchestrator routing plan using local git-ignored `~/.hermes/melos-workers.json` with 100% local fallback.
- `melos verify <manifest.json>`: recomputes SHA-256 hashes for outputs and QA artifacts.
- `melos profile list`: lists the built-in Starter Style Library (plus `--dir` custom styles) with id, genre, BPM, key, mood, tags, and description; `--tag` filters.
- `melos style-sweep --lyrics <lyrics.txt>`: builds one `melos-job/1` per selected style and seed (`--profiles`, `--styles-dir`, `--vocal-profile`, `--seeds`, `--mode text2music|cover`, `--src-audio`); `--dry-run --json` returns the task list and Mode C routing plan, and a live run writes ranked `style-sweep-comparison.json` / `style-sweep-comparison.md`.
- `melos profile export` / `import`: portable **Shareable Sonic Profiles** (`melos-sonic-profile/1` JSON and verified `.melos-profile.zip` bundles with optional CC0/self-owned `<=30s` reference slice, SHA-256 manifest, and strict OPSEC scanning).
- `melos intent init` / `validate`: structured **Lyric Intent & Liner Notes** (`lyrics/intent.md`) kept alongside every track's lyrics.
- `melos where`: discover the Melos checkout, venv binary, skills, models, and song-project roots. See [docs/PATHS.md](docs/PATHS.md).
- `melos projects`: list tracks under the discovered project roots.
- `melos agent-test`: agent-in-the-loop battery that drives Hermes (or a CI stub) with the Melos skill and grades clips against expected samples. `--json` reports song path and SHA-256. See [docs/AGENT-TESTS.md](docs/AGENT-TESTS.md).

## Closed-loop QA (`melos produce`)

`melos produce job.json --json` (alias `melos qa-loop`) is the default way to make a finished track. It renders a candidate with a deterministic seed, runs Tier 1 QA, rejects bad takes, applies a deterministic fix for the worst failure, and retries, up to `--max-attempts` (default 3). Ollama models are unloaded (`keep_alive: 0`) before each heavy render or separation step. Every attempt (seed, caption, QA checks, pass/fail, failure codes, remediation) is recorded in the sidecar `manifest.json` under `attempts`.

- `--must-contain WORD` (repeatable) requires lyric anchors; `--min-lyric-recall` (default 0.70) sets minimum lyric coverage.
- `--max-above-380` (default 0.10) caps the share of voiced frames above 380 Hz (`PIERCING_HIGH_OCTAVE`).
- `--require-natural-vocals` (default true) fails takes whose low-register vocals carry the upper formants of a much higher voice (`VOCAL_FORMANT_MISMATCH`, the "elf" artifact left by large formant-frozen DSP pitch shifts).
- A pass exports a tag-stripped `release.mp3` (or `.wav`). If every attempt fails, no release is exported and the command exits 3 with the best attempt, the failed gates, and `next_actions`. `--allow-best-effort` exports the best failing attempt only as `best_effort.*`.

Failure codes: `VOCAL_FORMANT_MISMATCH`, `PIERCING_HIGH_OCTAVE`, `MISSING_REQUIRED_ANCHOR`, `LYRIC_RECALL_LOW`, `LYRIC_QA_UNAVAILABLE`, `BRIDGE_GENDER_MISMATCH`, `VOCAL_TOO_CONTINUOUS`, `PHRASE_TOO_LONG`, `MELODY_TOO_BOUNCY`, `BACKING_NOT_PERCUSSIVE`, `CLIPPING_OR_SEAM`, `TRAILING_SILENCE_LONG`, `RENDER_FAILED`, `QA_GATE_FAILED`. Remediation actions: `forbid_large_dsp_pitch_shift` and native re-render for elf vocals; `strengthen_low_register_caption` plus `swap_reference_anchor` (with `--low-register-reference`) for piercing register; `raise_vocal_prominence` for lyric misses; `trim_silence`; `remaster_linear`; `shorten_lyric_lines_and_add_rests` for continuous or long phrases; `flatten_delivery_caption` for bouncy within-phrase melody; `punch_backing_caption` for a backing that lacks percussive punch; and `reroll_seed`.

**Phrasing and percussive-punch gate.** Optional and profile-driven: it runs only when a job or style profile sets one of `qa.max_voiced_duty`, `qa.max_median_phrase_s`, `qa.max_within_phrase_semitones`, or `qa.min_backing_percussive_ratio`. It measures voiced duty across the vocal span, median active phrase length, median within-phrase pitch span (p10 to p90, semitones), and the backing percussive-to-harmonic energy ratio, and reports `VOCAL_TOO_CONTINUOUS`, `PHRASE_TOO_LONG`, `MELODY_TOO_BOUNCY`, and `BACKING_NOT_PERCUSSIVE` with remediation hints (shorten lines to 4-7 words, add rests, flatten the delivery, tighten the caption toward dry staccato drums). The `electro-industrial-sharp` style sets 0.72, 2.2 s, 2.5 st, and 0.28, and `melos style-sweep` copies those limits into each generated job.

**DSP pitch-shift guardrail.** `melos pitch-shift` refuses shifts larger than +/-2.0 semitones (exit 2, `DSP_PITCH_SHIFT_BLOCKED`) unless `--allow-unsafe-pitch-shift` is passed, because large DSP shifts keep the original formants and cause elf vocals. The limit is configurable with `qa.max_dsp_pitch_shift_semitones`. Fix register problems with a native re-render or cover anchored to a low-register reference instead.

## Terminal UI

Install the optional extra, then open the health monitor:

```bash
python -m pip install -e ".[tui]"
melos tui job.json --device auto
melos tui job.json --snapshot
```

`melos tui` shows passed/failed/retrying/active/pending counts, QA failure details, live inner-step progress, and a warning when consecutive takes fail with the same code. `q` detaches and leaves the render running; `x` stops it after confirmation. Reopening the TUI reattaches to a live `.tui-job.json` worker. First-time operators should start with the [terminal UI guide](docs/TUI-GUIDE.md). The shared state and event contract is in the [terminal UI specification](docs/tui-spec.md).

## Native Hermes Agent plugin

Install `hermes_plugin/` into `~/.hermes/plugins/melos` (never modifying `~/.hermes/hermes-agent`). Provides `music_render`, `music_validate`, `music_doctor`, `music_library`, `music_status`, `music_job`, `music_jobs`, and `music_cancel`, a non-blocking async job queue, an optional LAN GPU worker bridge, and the Hermes Desktop `tool-media` Music Card & Music Library tab.

## Separation of concerns

| Melos (this repository) | A song project (a separate data repository) |
|---|---|
| Engine, QA gate, provenance, CLI, Hermes plugin | `job.json` files, lyrics, profiles, reference audio, renders |
| Song-agnostic defaults (`vocal_profile: "any"`) | Per-project `vocal_profile`, genre, style, and QA rules |

## License

[MIT](LICENSE), Copyright (c) 2026 BuboTheWise.
