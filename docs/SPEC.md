# Melos Specification

Status: **spec stub**. This document describes the planned general-purpose framework. No code has been migrated into this repository yet.

Melos is a local-first AI music production framework: a declarative render engine, an automated audio and lyric QA gate, verifiable provenance manifests, and a native Hermes Agent plugin. It is genre-agnostic, artist-agnostic, and vocal-profile-agnostic.

## 1. Scope and separation of concerns

| Concern | Owner |
|---|---|
| Render engine, job runner, QA gate, provenance, CLI, bootstrap and doctor, Hermes plugin and Desktop UI | **Melos** (this repository) |
| `job.json` files, lyrics, project and track profiles, reference audio, renders, listening notes | **The user's song project**, kept in a separate data repository |

Rules:

1. **Song projects are data.** A song project supplies jobs, lyrics, and a profile. Melos supplies the tooling that reads them.
2. **Creative rules are configuration.** Genre, mood, vocal constraints, key, tempo, loudness target, reference audio ("north star"), and QA thresholds are defined per project or per job. Melos never hardcodes them.
3. **Thin layer over upstream engines.** Generation, stem separation, transcription, and mixing come from upstream open-source projects, called as installed tools and never vendored.
4. **Local only.** No cloud music APIs and no telemetry are required at runtime.
5. **Fail closed on hard facts, advise on taste.** Deterministic QA gates decide pass or fail. The optional critic and human listening steer the next job.

### 1.1 Project and track profiles

A **profile** is a small JSON file describing one project or track. A job can point at it with `"profile": "<path>"`. Profile values are defaults; fields written in the job itself win.

```json
{
  "project": "my-album",
  "track": "02-example-track",
  "genre": "acoustic folk",
  "mood": "warm, reflective",
  "north_star": "tracks/02-example-track/audio/north-star.mp3",
  "reference_audio": {"path": "tracks/02-example-track/audio/north-star.mp3", "start_s": 10.0, "end_s": 40.0},
  "bpm": 92,
  "keyscale": "G major",
  "target_lufs": -14,
  "tone_anchor": "Plain-English description of the emotional and sonic target, used by captions and the audio critic.",
  "qa": {
    "vocal_profile": "duet",
    "style_gates": "north_star_similarity",
    "require_minor": false
  }
}
```

| Concern | Where | Options |
|---|---|---|
| Genre, mood, tone | profile `genre`, `mood`, `tone_anchor`; job `caption` | Captions are positive-only (no negations). |
| Vocal constraint | `qa.vocal_profile` | `single_female`, `single_male`, `duet`, `any`, `instrumental`. The Melos default is `any` (report only); a project sets its own constraint. |
| Key / mode | `keyscale`, `qa.expected_key`, `qa.require_minor` | Any key. |
| Tempo | `bpm` | |
| Loudness | `target_lufs`, `qa.lufs_tolerance` | Default -16 LUFS. |
| North star | `north_star` | The cut a result is judged against. |
| Style reference lock | `reference_audio` | Path, or `{path, start_s, end_s}`; a slice of about 30 s is recommended. |
| Style gates | `qa.style_gates` | `north_star_similarity` (default when a north star exists), `off`. A project may define its own calibrated gate set in its data repository. |
| Other thresholds | `qa.*` | Every QA threshold can be overridden per job or profile. |

## 2. Declarative job schema (`job.json`)

A job is producer-agnostic JSON validated against a published schema (`melos-job/1`). Required fields: `schema`, `job_id`, `track`, `version`, `mode`, `caption`, `parts`, `seeds`.

| Field | Meaning |
|---|---|
| `mode` | `text2music`, `cover`, or `repaint` (see 2.1). |
| `caption` | Positive-only style caption. The validator rejects negations. |
| `parts[]` | Pieces rendered separately, in playback order. Each has `id`, `lyrics` (required unless `qa.vocal_profile` is `instrumental`), and for `cover`/`repaint` a `src_audio`; optional `duration_s`, `audio_cover_strength`, `repainting_start`, `repainting_end`. |
| `seeds` | One or more seeds; several seeds form a seed sweep. |
| `reference_audio` | Style/timbre reference: a path, or `{path, start_s, end_s}`. |
| `north_star` | Cut the result is judged against. |
| `variants` | Multi-variant sweep overrides (2.3). |
| `splice_bookends` | Beat-aligned splicing plan (2.4). |
| `edits` | Optional post-render timeline edits, such as tightening a silent gap (2.4). |
| `profile`, `project` | Optional profile path and project id. |
| `feedback`, `parent_version` | Verbatim listening feedback and the version it judged. |
| `qa` | Per-job QA overrides, including `qa.vocal_profile` and `qa.style_gates`. |
| `audio_critic` | Optional critic settings: `enabled`, `endpoint`, `model`, `api`, `clip_s`, `anchor`. |

### 2.1 Render modes

- **`text2music`**: generate from caption and lyrics, with no source audio. Used for discovery of a new track; the best result can be promoted to the project's north star.
- **`cover` (reference conditioning)**: `src_audio` is an existing cut (or its matching part) and the render keeps its structure and sound while following the caption and lyrics. `audio_cover_strength` (0 to 1) sets how closely the source is followed. `reference_audio` adds a style and timbre lock on top of `src_audio`. An exactly 30 s reference slice makes the engine's three 10 s reference windows deterministic; Melos warns when the slice is not about 30 s.
- **`repaint` (surgical phrase or window editing)**: regenerate only a time window of `src_audio`, between `repainting_start` and `repainting_end` (seconds; `-1` means to the end), for example to fix the enunciation of one word or phrase while leaving the rest of the take alone. The window can be located from Whisper word timestamps for the target phrase.
  - A surgical edit is accepted only when the audio outside the window is preserved: Melos compares the result outside the window with `src_audio` (waveform correlation and tone match) and runs word-level lyric checks inside the window.
  - Known engine behaviour: in ACE-Step 1.5, `repaint` can disturb the arrangement or timing around the repainted span, and it is not a reliable way to keep large untouched sections ("bookends"). For that goal, use `cover` plus `reference_audio` and keep the untouched spans with `splice_bookends` (2.4).
  - When a repaint changes the result outside its window beyond tolerance, the runner can splice only the repainted window back into the original `src_audio` on beat-aligned boundaries, so the rest of the take stays exactly as it was.

### 2.2 Multi-part rendering

Long songs can be split at a clean instrumental break or section boundary into `parts`, each with its own lyrics and, for `cover`/`repaint`, its own `src_audio`. On memory-constrained profiles, parts render sequentially, unloading between parts.

### 2.3 Multi-variant sweeps

A job may carry `variants`: a list of overrides applied to the base job.

```json
"variants": [
  {"id": "strength-088", "audio_cover_strength": 0.88, "notes": "baseline"},
  {"id": "strength-082", "audio_cover_strength": 0.82},
  {"id": "caption-b", "caption": "<positive-only caption variant>"},
  {"id": "alt-slice", "reference_audio": {"path": "<north star>", "start_s": 40.0, "end_s": 70.0}}
]
```

- Overridable per variant: `caption`, `seeds`, `audio_cover_strength`, `reference_audio`, `inference_steps`, `shift`, and repaint window bounds.
- Each variant writes its own job copy, report, QA results, master, and provenance. The sweep writes `comparison.json` and `comparison.md`.
- Ranking: passing variants first, then fewer failed Tier 1 checks, then higher similarity to the north star. The ranking is a shortlist, not the verdict.
- A dry run lists every variant, part, and seed task so parallel workers can split a sweep.

### 2.4 Beat-aligned splicing and timeline edits

- **Bookend splice (`splice_bookends`).** Keeps chosen spans of a source (for example an intro or an instrumental break) untouched and replaces the rest with rendered parts.

```json
"splice_bookends": {
  "source": "<north star audio>",
  "keep": [{"start_s": 0.0, "end_s": 6.8, "label": "intro"}],
  "replacements": [{"part": "main", "start_s": 6.8, "end_s": null, "part_offset_s": 0.0}],
  "crossfade_s": 0.05, "match_loudness": true, "true_peak_ceiling_dbtp": -1.0
}
```

  1. Decode the source to 48 kHz stereo.
  2. Linearly gain each rendered part to the source's integrated LUFS, so there is no level step at a splice.
  3. Replace each `replacements` span with the matching part audio; `part_offset_s` places the part on the source timeline.
  4. Crossfade each splice edge with a short raised-cosine curve (default 50 ms). Kept spans stay untouched.
  5. Splice points snap to the nearest beat or section boundary when beat alignment is requested, so edits land in the rhythmic pocket.

- **Gap tightening (`edits`).** A silent or near-silent break can be shortened so it reads as a deliberate pause rather than the end of the song. The cut and rejoin points snap to beat boundaries, and the removed span keeps the surrounding audio unchanged. Optionally, a low-level bed can be kept through the gap instead of shortening it.

- **Mastering.** Pure linear gain to `target_lufs` (default -16 LUFS), with true peak at or below -1.0 dBTP. No dynamic loudness normalization, which pumps and shifts spectral scores. Review encodes use clean metadata tags.

### 2.5 Project-wide consistency (optional LoRA)

A project can train an ACE-Step 1.5 LoRA on its own accepted renders and north stars, plus the user's own recordings, to keep a singer and sonic palette consistent across tracks. Never use copyrighted third-party audio. Training needs a CUDA GPU with 24 GB or more. Record the dataset list, steps, rank, and adapter hash, and A/B the adapter against the no-LoRA baseline in a variant sweep before adopting it.

## 3. Local rendering backends

- **Engine:** ACE-Step 1.5 (turbo 2B; XL 4B optional on 24 GB), pinned to a known commit with checkpoint SHA-256 pins.
- **Backends:** NVIDIA CUDA, AMD ROCm, and a CPU fallback. Stages run sequentially on memory-constrained devices, unloading one model before loading the next.
- **Stem separation:** BS-RoFormer, Mel-RoFormer, or MDX through `audio-separator`.
- **Optional local services:** a local REST server with an async queue for parallel workers; an optional local DAW pass for stem mixing, recorded in provenance.
- **Zero mandatory cloud APIs.** After bootstrap, runs work offline (`HF_HUB_OFFLINE=1`).

### 3.1 Hardware profiles

| Profile | Hardware | Behaviour |
|---|---|---|
| Constrained APU | About 16 GB unified memory, ROCm or Vulkan, CPU fallback | Sequential stages, turbo model only, one model loaded at a time, quantized critic only after other stages are unloaded. |
| Workstation | 24 GB discrete GPU, CUDA | Fast renders, parallel seeds and variants, optional XL model, LoRA training, local multimodal critic. |
| CPU only | Reference or CI machine | Works, slower. Budget stem-separation time, or run stem-dependent checks only on the final master. The critic uses the metric fallback. |

### 3.2 Bootstrap and doctor (planned)

- `melos bootstrap --cuda | --rocm | --cpu` installs pinned engines and models idempotently, verifies checkpoint hashes, pre-fetches QA models for offline use, and never writes hostnames, usernames, or home paths into a repository.
- `melos doctor` is a read-only preflight of Python, `ffmpeg`, engine checkout and pins, torch backend, memory, disk, VRAM, QA dependencies, and offline flags, with a JSON mode for automation.

## 4. Automated QA and critic gate

### 4.1 Tier 1: hard deterministic gates (fail closed)

All thresholds are configurable per job or profile.

| Gate | Rule |
|---|---|
| Lyric and enunciation verification | Whisper word-level alignment of the rendered vocal to the lyric draft. Every section must be covered, with no stutter or repeated lines. Target words can be checked individually, so a misheard word (for example a slurred consonant) is reported with its timestamp. Skipped for `instrumental`. |
| Voice profile | Acoustic voice-profile check driven by `qa.vocal_profile`: `single_female` and `single_male` require no voiced windows of the other profile; `duet` requires both; `any` reports only; `instrumental` skips. Needs a real separated vocal stem; an unverified stem fails. |
| Register | Share of voiced frames above a configurable pitch, compared with the north star within a tolerance. Skipped without a north star. |
| Backing texture | Backing-stem 2 to 6 kHz share, spectral flatness, and mid-bass compared with the north star within a relative tolerance. Reported only when stems come from a fallback separator. |
| Key / mode | Expected key and mode as configured; with a north star, judged relative to the north star's own key profile. |
| Loudness and clipping | `target_lufs` within tolerance, true peak at or below -1.0 dBTP, no clipping, linear master. |
| Style and north-star tone | `north_star_similarity` gates on similarity to the north star plus tone checks (centroid, flatness, onset rate, sub share). For spliced masters, kept spans must still be the source's own audio. `off` reports style checks only. |
| Edit integrity | For surgical repaint and timeline edits, audio outside the edited window must match the source within tolerance. |

**Model policy.** Local models only, with no Meta/Facebook or Google models or derivatives. The default voice-profile classifier is a deterministic acoustic model built from librosa, numpy, and scipy features on the separated vocal stem (pitch, low-band energy, spectral centroid, formants, MFCCs), with no neural weights and no downloads. Model overrides that name Meta, Facebook, wav2vec, HuBERT, Google, or WavLM models are refused.

### 4.2 Tier 2: optional local multimodal critic

A local audio-capable model, such as Qwen2.5-Omni or Qwen3-Omni, listens to the north star and the candidate side by side against the project's tone anchor. It advises and never overrides a Tier 1 failure. It writes `critic.json` with texture, vocal delivery, style drift, tone-anchor match, notes, and positive-only caption suggestions. With no critic available, a fallback built from Tier 1 metrics is written so every run has a comparison artifact.

## 5. Verifiable provenance manifests

Every passing render keeps a manifest recording:

- the job hash and the exact job, including variant overrides;
- engine name, commit, and checkpoint hashes, plus any LoRA adapter hash;
- seeds and render parameters;
- prompt (caption) and lyrics hashes;
- QA metrics and pass/fail results, and critic status;
- output file SHA-256 values (master, review encode, stems);
- generic hardware and backend information, with no hostnames, usernames, or local paths.

A verify command recomputes hashes and reports mismatches. Later layers may add content credentials (C2PA), signatures, or timestamping.

Alongside the manifest, a render can produce video-ready sidecars: separated stems and Whisper line and word timestamps (`lines.json`, `lines.srt`, `lines.words.json`) for lyric videos.

## 6. Execution modes

Jobs can arrive from a batch inbox or from conversational listening feedback. **Adaptive Orchestrator and Kanban Fan-Out (Mode C)** is the default way jobs are executed.

### 6.1 Mode C: Adaptive Orchestrator and Kanban Fan-Out

Every host that runs Melos can run the whole pipeline by itself. By default it also acts as an orchestrator: before a multi-variant sweep, LoRA training, or critic pass, it checks whether peer workers are free, fans heavy work out through Hermes Kanban cards when one is, and otherwise falls back to running locally. Local execution is always valid; fan-out is an optional speed-up.

**Local worker roster: `~/.hermes/melos-workers.json`.** A local file in the Hermes home directory, git-ignored and never committed, because it names hosts and addresses. If it is missing, the host has no peers and everything runs locally.

```json
{
  "schema": "melos-workers/1",
  "orchestrator": {"id": "orchestrator-local", "backend": "cpu", "local_fallback": true},
  "workers": [
    {
      "id": "gpu-worker-1",
      "role": "gpu-worker",
      "backend": "cuda",
      "vram_gb": 24,
      "ollama_url": "http://<gpu-worker-host>:11434",
      "produce_host": "<gpu-worker-host>",
      "repo_path": "<checkout-on-worker>",
      "kanban_assignee": "gpu-worker-1",
      "audio_critic_model": "qwen2.5-omni",
      "priority": 10,
      "busy_check": {"type": "ollama_ps"}
    }
  ]
}
```

| Field | Meaning |
|---|---|
| `id` | Generic worker label. Never a personal hostname. |
| `backend` | `cuda`, `rocm`, `xpu`, or `cpu`. |
| `vram_gb` | Usable GPU memory; decides eligibility for large models, LoRA, and the critic. |
| `kanban_assignee` | Assignee name used on Kanban cards for this worker. |
| `busy_check` | Optional availability probe (`command`, `http`, or `ollama_ps`). Unreachable or busy workers are skipped without error. |

**Routing policy.**

1. Run locally right away for a single quick edit, when offline, or when no roster exists.
2. For a sweep of two or more variants, LoRA training, or a critic pass, probe workers in priority order (CUDA with 24 GB or more, then ROCm, then other accelerators, then local CPU, or explicit `priority`).
3. When a suitable worker is free, share the job and open one Kanban card per variant, naming the job path, variant id, output directory, and checks to report.
4. When no worker is reachable, all are busy, or a card stalls, fall back silently to local execution for the unfinished variants. Finished remote variants are kept.
5. Collect each variant's QA, critic output, and audio, update the comparison, and present the top candidates with metric deltas and honest caveats.

Future peer discovery from Project Pithos may become a drop-in source for the roster. Until then, the roster is maintained locally.

### 6.2 Conversational iteration

Listening feedback is recorded verbatim in the next job's `feedback` field, with `parent_version` set. Each note maps to positive-only changes in caption wording, cover strength, reference slice, seeds, repaint windows, or splice spans. The vocabulary comes from the project's own profile, not from Melos.

## 7. Native Hermes Plugin and Desktop UI Frontend

When Melos is used from Hermes, it presents itself as a native Hermes plugin with a Hermes Desktop UI. The engine, QA, and provenance stay as described above.

### 7.1 Self-contained

- The plugin ships inside this repository (planned location `hermes/plugins/melos/`) with **zero third-party plugin runtime dependencies**, so offline and air-gapped installs stay self-contained.
- It is implemented against Hermes's public plugin contracts: `plugin.yaml` (`provides_tools`, `config_schema`, `requires_env`), `MEDIA: <path>` lines in tool results, and the Hermes Desktop `tool-media` renderer contract.
- It is strictly general-purpose. Vocal constraints, personas, genre presets, key, tempo, and north-star references live only in per-project profiles and `job.json` files.

**Reference license notes.** These projects are studied for patterns and public contracts only:

| Reference repository | Pattern studied | License |
|---|---|---|
| `NousResearch/hermes-official-plugins` (plugin `elevenlabs-music`) | Hermes Desktop inline music card and music library tab | MIT, Copyright (c) 2026 Nous Research |
| `Keys-Wasserman/hermes-imagination-studio` | Non-blocking job queue (`wait_seconds`, `job`/`jobs`/`cancel`) and LAN GPU bridge | Apache-2.0 |
| `RegeneratusLabs/hermes-band` | Plugin packaging (`plugin.yaml`, bundled skill, `.skillignore`) | MIT, Copyright (c) 2026 Regeneratus Labs |

If any code is ever copied or adapted rather than reimplemented, it keeps its upstream license text, copyright notice, and (for Apache-2.0) any `NOTICE` file, and the adaptation is recorded in `THIRD_PARTY_NOTICES.md`.

### 7.2 Hermes Desktop Music Card and Library tab

- A `tool-media` renderer turns audio returned as `MEDIA: <path>` into an interactive **Music Card**. Older Desktop builds, the terminal, and messaging surfaces fall back to the built-in audio player or the plain path.
- The card shows title, version, engine, seed, and a Tier 1 QA summary; a clickable waveform seek bar, Play/Pause, and Loop; synced lyrics driven by Whisper timestamps, with a Lyrics toggle (hidden for instrumental tracks); format export to MP3, WAV, OGG, or FLAC with local `ffmpeg`; and reveal in the file manager.
- A persistent **Music Library tab** indexes local renders with their QA metadata and provenance status. It is read-only over local files.

### 7.3 Non-blocking async job queue and optional worker bridge

- `music_render` queues a render and takes `wait_seconds` (default 120, range 0 to 600). If the render finishes in time it returns the result with `MEDIA:` lines; otherwise it returns a `job_id` immediately.
- `music_job`, `music_jobs`, and `music_cancel` inspect or cancel jobs. `music_status` reports local and configured remote worker memory, temperature, backend, and queue depth.
- An optional thin HTTP worker bridge (`worker_url` plus a secret key read only from Hermes's secret store) lets a lightweight host dispatch renders to a local GPU worker. It is used only on private, LAN, or tailnet addresses unless the URL is HTTPS. It complements Mode C and does not replace it.

### 7.4 Packaging and validation

- Layout: `plugin.yaml`; tools `music_render`, `music_validate`, `music_doctor`, `music_library`, `music_status`, `music_job`, `music_jobs`, `music_cancel`; a bundled `SKILL.md`; `.skillignore` excluding fixtures, caches, and render outputs; and the Desktop UI.
- `music_validate` validates and dry-runs a job; `music_doctor` runs the preflight; `music_library` lists local renders and QA metadata.
- The plugin must pass `hermes plugins validate` and `hermes plugins doctor --ci` with zero security-scan warnings.
- Installation never modifies the Hermes Agent source checkout (`~/.hermes/hermes-agent`).

## 8. Standing rules

- Captions are positive-only.
- Vocal and style constraints come from the project profile or job, never from Melos defaults.
- Never commit copyrighted reference audio or model weights.
- Commit and push as `BuboTheWise <bubo.the.wise@gmail.com>`, and OPSEC-scrub every file and commit message.
- Never modify `~/.hermes/hermes-agent`.


## 9. Vocal-only stem splicing

A full-mix splice can leave an audible continuity break at the edit edge, even when the repaired phrase itself is correct. For a word or phrase repair, Melos therefore edits only the vocal stem and leaves the source instrumental untouched.

1. Separate the source mix into a vocal stem and an accompaniment. Prefer a real separator. When only a fallback stem is available, still form the accompaniment by subtraction so the recombination is exact.
2. Build the exact instrumental as `inst_exact = src_mix - src_vocal`. Outside the patched vocal span, `inst_exact + src_vocal` reconstructs the source mix.
3. Take the repaired phrase from a patch vocal stem. Match it to the source vocal with a linear RMS gain only. Do not apply filtering or dynamics that can add edge transients.
4. Place the splice on natural breath boundaries around the target phrase, not on an arbitrary sample near the phrase. Use raised-cosine (equal-sum) crossfades at those boundaries.
5. Recombine `out_mix = inst_exact + spliced_vocal`. Audio outside the vocal patch, including the surrounding instrumental, stays the source's own audio.

`melos fix-word` is the deterministic verb for this edit. It may optionally generate the patch with a short `repaint` or local cover, but the master is assembled by the vocal-only splice.

## 10. Whispered and unvoiced voice-profile QA

Pitch-based voice checks miss whispered or unvoiced singing, because those spans have weak or absent F0. A second voice can therefore pass a voiced-window gender check with a near-zero second-voice score.

For every whispered or otherwise unvoiced span, the voice-profile gate also checks the separated vocal stem with spectral and formant evidence:

- spectral centroid;
- low-band energy share, especially below about 300 Hz;
- LPC formants, especially F1 and F2;
- comparison of those features with the north star's own whispered spans, or with the project's configured vocal profile.

A whispered span fails closed when its low-band share and formants match the opposite voice profile, even if F0 is missing. An unverified fallback stem is reported and cannot prove the profile. `qa.vocal_profile` remains a per-project setting and defaults to `any`.

## 11. Hybrid cover, surgical vocal-stem repair, and register-anchored reference

Full-track recreation and surgical repair are combined when a cover improves intelligibility but inherits a slur, lifts the register, or changes a whispered passage.

1. Run a full-track `cover` (or a multi-part cover) against the north star, optionally as `melos cover-sweep`.
2. Condition the cover with a register-matched `reference_audio` slice of about 30 seconds, taken from the north star's own target register or whispered section. This anchors median F0 and grit and resists a brighter, higher, or smoother drift.
3. Keep declared bookends from the north star with `splice_bookends` when those spans should stay untouched.
4. If a target word is still wrong, repair only that word with the vocal-only stem splice in section 9, using a patch whose word-level transcription matches the intended lyric.
5. If a whispered section has the wrong voice profile, replace only that section's vocal stem with a verified stem of the intended profile, level-matched, with breath-boundary crossfades, while keeping the candidate instrumental. The replacement span must start before the first whispered word, including its onset, so the opening words are not clipped.
6. Re-run word-level lyric checks on the final mix, and run the whispered voice-profile checks in section 10 on the bridge or whisper span.

## 12. Small-model and constrained-hardware first

Melos is designed so a standalone box with about 16 GB of unified memory, driven by a small local model of about 9B parameters, can complete the studio workflow. Larger machines use the same verbs and may run stages in parallel.

- **Deterministic studio verbs.** A small model calls high-level commands instead of writing ad-hoc DSP or `ffmpeg` graphs: `melos analyze`, `melos fix-word`, `melos tighten-gap`, `melos cover-sweep`, and `melos qa`. Every verb supports `--json`.
- **Prescriptive QA output.** `melos qa --json` includes plain-English `hints[]` that name the next verb and the span or metric to fix.
- **Automatic VRAM handoff.** Before ACE-Step, stem separation, or Whisper on a memory-constrained host, Melos unloads local LLM servers such as Ollama with `keep_alive: 0`. On workstations with 24 GB or more of GPU memory, stages may run in parallel and the LLM can stay loaded.
- **Tight Hermes skill.** The bundled skill maps listening feedback to one verb, so a small model does not invent a processing chain.

## 13. Pre-calculated north-star analysis cache

When a track is promoted or registered as the north star, `melos analyze` precomputes a compact `analysis.json` and caches the separated stems. The cache includes:

- Whisper word and line timestamps;
- the beat grid;
- section boundaries;
- the silent-gap map, with beat-aligned cut suggestions;
- per-section vocal F0, formant, grit, and loudness baselines.

Later `fix-word`, `tighten-gap`, `cover-sweep`, and `qa` runs reuse this cache, keyed by the source audio hash, instead of separating and transcribing the north star again. Paths stored in the cache are relative filenames.

## 14. Shareable Sonic Profiles

Sharing a sound is a core Melos philosophy. A sonic profile is portable project data, not a copy of a copyrighted recording.

A profile contains:

- `profile.json` (`melos-sonic-profile/1`);
- anonymized target acoustic baselines derived from the north-star `analysis.json` (register, formants, grit, loudness, and related section baselines);
- a positive-only caption recipe;
- optionally a CC0 or self-owned reference slice of about 30 seconds, or a LoRA adapter.

It must contain zero copyrighted third-party audio and zero personal metadata. A bundle (`.melos-profile.zip`) adds a SHA-256 manifest and is scanned for OPSEC and model-policy violations before import. Anyone, including a user on a standalone 16 GB box, can import a shared sound and build original music with it.

## 15. Lyric Intent and Liner Notes

Lyric generation and track documentation include a structured per-section **Intent / Philosophy & Meaning** breakdown, stored beside the lyrics as `lyrics/intent.md`.

The document records:

- the overall thesis of the song;
- what each verse, chorus, bridge, and outro means;
- the references, images, and themes each section anchors;
- listener-facing liner notes.

Two goals follow from keeping this beside the lyrics:

1. Small local models (about 9B) stay locked onto the songwriter's actual message during lyric drafting and surgical word revisions, instead of drifting into generic rhymes.
2. Melos can emit clean liner notes and song documentation for listeners from the same structured source.

`melos intent init` writes the template. `melos intent validate` checks that the required sections are present: Core Thesis, Stanza-by-Stanza Breakdown, and Liner Notes. A sonic-profile bundle may carry an intent template, but the track's own intent text stays in the song project.

## 16. Closed-loop QA, vocal naturalness, and the DSP pitch-shift guardrail

`melos produce` (alias `melos qa-loop`) wraps rendering in a deterministic QA loop so a small local model needs one verb: VRAM handoff, seeded render, full Tier 1 QA, scoring, and a manifest record per attempt. A passing take is mastered and exported with tags stripped. A failing take triggers the remediation for its highest-priority failure code, in this order: `VOCAL_FORMANT_MISMATCH`, `PIERCING_HIGH_OCTAVE`, `MISSING_REQUIRED_ANCHOR`, `LYRIC_RECALL_LOW`, `LYRIC_QA_UNAVAILABLE`, `BRIDGE_GENDER_MISMATCH`, `VOCAL_TOO_CONTINUOUS`, `PHRASE_TOO_LONG`, `MELODY_TOO_BOUNCY`, `BACKING_NOT_PERCUSSIVE`, `CLIPPING_OR_SEAM`, `TRAILING_SILENCE_LONG`. When all attempts fail, no release is exported unless best-effort shipping is explicitly requested, and the exit code is non-zero with prescriptive `next_actions`.

The vocal naturalness gate (`vocal_naturalness` in `melos qa`) looks at low-register voiced windows (median F0 at or below 260 Hz) of the vocal stem. Formant features are measured after resampling to 16 kHz so LPC estimates stay stable at 44.1 and 48 kHz. Classic indicators of a vocal tract from a higher voice are: LPC F2 at or above 2100 Hz, a high F2-to-F0 ratio, a high spectral-envelope centroid relative to F0, a large share of envelope energy above 2.5 kHz, or periodic amplitude-modulation roughness near the pitch rate. A window is flagged only when at least one classic indicator fires and the window's upper-mid energy (about 700-1600 Hz) is louder than its low-band energy (about 180-500 Hz) minus 3 dB. That band-ratio check separates formant-frozen downward shifts, which keep the upper-mid energy of the original higher note, from naturally sung low notes, which keep most energy in the low band and can otherwise trip the classic indicators through breath and consonants. The gate fails when more than 20% of low-register windows are flagged (`qa.natural_max_mismatch_share`, `qa.natural_min_upper_mid_low_db`). Thresholds are `qa.natural_*` settings, and `qa.require_natural_vocals: false` makes the gate report only.

DSP pitch shifts are limited to +/-2.0 semitones by default (`qa.max_dsp_pitch_shift_semitones`). Larger shifts are refused by `melos pitch-shift`, by mastering, and by splice guard checks unless an explicit unsafe override is given, and even then the naturalness gate still applies.

## 17. Phrasing and percussive-punch QA

The `phrasing_punch` gate is optional and profile-driven. It is skipped unless the job `qa` section (or a style profile copied into the job) sets at least one of `qa.max_voiced_duty`, `qa.max_median_phrase_s`, `qa.max_within_phrase_semitones`, or `qa.min_backing_percussive_ratio`.

- Voiced duty: voiced frames divided by frames between the first and last active vocal frame. Above `qa.max_voiced_duty` fails with `VOCAL_TOO_CONTINUOUS`.
- Median phrase length: a phrase is a run of voiced frames, bridging unvoiced gaps up to 0.15 s and ignoring runs under 0.2 s. Above `qa.max_median_phrase_s` fails with `PHRASE_TOO_LONG`.
- Within-phrase pitch span: median over phrases of p90 minus p10 of pitch, in semitones relative to the phrase median. Above `qa.max_within_phrase_semitones` fails with `MELODY_TOO_BOUNCY`.
- Backing percussive-to-harmonic ratio: energy ratio after median-filter harmonic/percussive separation of the backing stem (or mix minus vocal, or the mix). Below `qa.min_backing_percussive_ratio` fails with `BACKING_NOT_PERCUSSIVE`.

`melos produce` maps these codes to caption remediations: `shorten_lyric_lines_and_add_rests`, `flatten_delivery_caption`, and `punch_backing_caption`, each followed by the next seed. Hints tell the agent to shorten lyric lines to 4-7 words, add instrumental rests, and tighten the caption toward dry staccato drums and flat deadpan delivery.

The `electro-industrial-sharp` starter style (120 BPM, E minor) sets `max_voiced_duty` 0.72, `max_median_phrase_s` 2.2, `max_within_phrase_semitones` 2.5, and `min_backing_percussive_ratio` 0.28. Its baselines also target short clipped phrases of about 1.0-2.2 s, about 3 words per bar (4-7 words per line), and a backing sub-bass share below 100 Hz under 0.50.

## 18. Terminal UI

The planned `melos tui` is specified in [tui-spec.md](tui-spec.md). It uses the shared `ui-state/1` and `ui-event/1` contracts, also used by Opsis, on top of the existing CLI verbs and manifests. Textual is an optional `tui` extra. Future web or desktop UIs use the same read/write boundary.
