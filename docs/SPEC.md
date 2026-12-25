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
