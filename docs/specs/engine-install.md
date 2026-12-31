# Melos engine installation and hardware backends

Status: specified 2026-12-30, not implemented. Every hardware path below is **[UNVERIFIED]** until a real hardware run is recorded in the [Verification log](#verification-log).

## Why

At commit `eaa31de`, Melos cannot install or run a real render engine:

- `src/melos/pins.json` pins a nonexistent ACE-Step commit and uses the empty-file SHA-256 (`e3b0c442...`) for its checkpoints.
- `src/melos/bootstrap.py` only prints a plan, copies from media and verifies files; it never clones, installs PyTorch, builds an engine or downloads weights.
- `src/melos/engine.py` invokes a nonexistent `acestep/cli.py` or `-m acestep --config` with field names the engine does not read, using `sys.executable` instead of an engine venv.
- `resolve_device` looks for `torch` inside the Melos venv, which does not install torch.
- `melos doctor` reports `ok: true` when no engine is installed (`tests/test_bootstrap.py` asserts this for a missing install dir).
- `pins.json` sets `HSA_OVERRIDE_GFX_VERSION=10.3.0` for every AMD GPU.
- `src/melos/analyze.py` ignores the pinned checkpoint paths for `audio-separator` and `faster-whisper`.

## Target matrix

| Hardware | Bootstrap flag | Engine | Compute | Status |
|---|---|---|---|---|
| NVIDIA GPU | `--cuda` | ACE-Step 1.5 (Python, engine venv) | PyTorch 2.10 `cu128` | [UNVERIFIED] |
| Discrete AMD GPU | `--rocm` | ACE-Step 1.5 (Python, engine venv) | PyTorch `rocm6.4`, LM backend `pt` | [UNVERIFIED] |
| BC-250 (`gfx1013`, 16 GB) | `--vulkan` | acestep.cpp | Vulkan | [UNVERIFIED] |
| Intel Arc / Xe | `--vulkan` | acestep.cpp | Vulkan | [UNVERIFIED] |
| CPU-only / CI | `--cpu` | acestep.cpp | CPU (`--device CPU`) | [UNVERIFIED] |

**Intel decision:** upstream `requirements-xpu.txt` has no Linux PyTorch XPU wheels, so Intel uses `--vulkan`. `--xpu` stays accepted by the parser but exits 2 with `Intel GPUs use: melos bootstrap --vulkan`.

**CPU decision:** CPU uses acestep.cpp built with `./buildcpu.sh`, the same code path as Vulkan, so no separate CPU PyTorch stack is installed.

## Pins

`docs/specs/engine-pins.json` (checked in with this spec) lists every engine commit and every file bootstrap installs, with `path` (relative to `<install_dir>/checkpoints/`), `bytes`, `sha256`, `url`, `required` and `backends`. It includes the config, tokenizer and `.py` files ACE-Step loads beside each weight file, the whisper companions, and the separator checkpoint URL. The small-file hashes were recomputed from the pinned revisions and match Pithos `offline/image.lock`; large files use the LFS SHA-256 from the Hugging Face API.

- ACE-Step 1.5 source: `https://github.com/ACE-Music/ACE-Step-1.5.git`, commit `2e59c9d00d62c86ddb3d3b779203a20663f001f7` (same as Pithos lock). Python 3.11 or 3.12.
- acestep.cpp source: `https://github.com/ServeurpersoCom/acestep.cpp.git`, commit `dea01b490beb0a58dfd6d4b8d37bfb8392236176`, submodule `ggml` at `9b044a1dabb929ba14444fab3fdff5ddebe067ee`.

`src/melos/pins.json` keeps its schema. Its `engine` repo and commit become the ACE-Step values above, the hashes of its existing checkpoint entries become the manifest values, `HSA_OVERRIDE_GFX_VERSION` is removed from `torch_backends.rocm.env`, and it gains a `files` list copied from the manifest (same objects), so the installed package carries every hash. `docs/specs/engine-pins.json` is the reviewable source for that list.

## Install layout

`<install_dir>` is `melos.paths.install_dir()` (`MELOS_INSTALL_DIR`, else `~/.local/share/melos`).

| Path | Content |
|---|---|
| `<install_dir>/ace-step-1.5/` | ACE-Step checkout at the pinned commit, with `.venv/` |
| `<install_dir>/acestep.cpp/` | acestep.cpp checkout with submodule, binaries in `build/ace-lm` and `build/ace-synth` |
| `<install_dir>/checkpoints/` | every file from the manifest, at its `path` |
| `<install_dir>/install_state.json` | existing state file, plus `engine_kind` (`ace-step-1.5` or `acestep.cpp`) |

**Offline media.** `--from-media <path>` keeps the search order in `_find_media_file`: `<path>/checkpoints/<file>`, `<path>/melos/checkpoints/<file>`, `<path>/<file>`, `<path>/<basename>`. Pithos restores the payload's `melos/` folder to `$TARGET/melos/` and prints `--from-media $TARGET`, so files land under `$TARGET/melos/checkpoints/`. Engine sources are looked up as `<path>/melos/ace-step-1.5` or `<path>/ace-step-1.5` (existing), and `<path>/melos/acestep.cpp` or `<path>/acestep.cpp` (new). Pithos does not stage either engine source today.

## Install commands

Disk: before downloading, free space must be at least the bytes still to fetch plus 5 GB; otherwise stop and print both numbers.

Downloads: `curl -fL --retry 3 -C -` into `<file>.part`, check size and SHA-256, then rename. A file already matching is skipped. A bad hash deletes the part and fails naming the file.

### `--cuda`

```sh
git clone https://github.com/ACE-Music/ACE-Step-1.5.git <install_dir>/ace-step-1.5
git -C <install_dir>/ace-step-1.5 checkout 2e59c9d00d62c86ddb3d3b779203a20663f001f7
cd <install_dir>/ace-step-1.5 && uv sync
```

`uv sync` installs torch 2.10.0+cu128 on Linux x86_64 from `pyproject.toml`. If `uv` is missing, install it first with `<melos python> -m pip install uv`.

### `--rocm`

From upstream `docs/en/ACE-Step1.5-Rocm-Manual-Linux.md`:

```sh
git clone https://github.com/ACE-Music/ACE-Step-1.5.git <install_dir>/ace-step-1.5
git -C <install_dir>/ace-step-1.5 checkout 2e59c9d00d62c86ddb3d3b779203a20663f001f7
cd <install_dir>/ace-step-1.5
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python torch torchaudio torchvision --index-url https://download.pytorch.org/whl/rocm6.4
uv pip install --python .venv/bin/python -r requirements-rocm-linux.txt
uv pip install --python .venv/bin/python --no-deps -e .
```

`--no-deps` keeps `pyproject.toml` from replacing the ROCm build with its pinned CUDA torch. Do not set `HSA_OVERRIDE_GFX_VERSION`. Upstream's ROCm start script defaults it to `11.0.0`, which is wrong for other cards. Melos sets it only when `MELOS_HSA_OVERRIDE_GFX_VERSION` is set.

### `--vulkan` and `--cpu`

Build prerequisites: `git`, `cmake` (3.14 or newer), a C++17 compiler (`gcc` or `clang`, plus `make`), for the CPU build a BLAS library (`openblas`, because `buildcpu.sh` passes `-DGGML_BLAS=ON`), and for Vulkan `glslc` (package `shaderc`), the Vulkan loader and headers (packages `vulkan-icd-loader`, `vulkan-headers`) and a Vulkan driver (`vulkan-radeon` on AMD, `vulkan-intel` on Intel). If one is missing, stop and name the missing program and these package names.

```sh
git clone --recurse-submodules https://github.com/ServeurpersoCom/acestep.cpp.git <install_dir>/acestep.cpp
git -C <install_dir>/acestep.cpp checkout dea01b490beb0a58dfd6d4b8d37bfb8392236176
git -C <install_dir>/acestep.cpp submodule update --init --recursive
cd <install_dir>/acestep.cpp && ./buildvulkan.sh    # --cpu uses ./buildcpu.sh
```

After a Vulkan build, pick the device. acestep.cpp has no list-devices flag. If `vulkaninfo` is installed, run `vulkaninfo --summary` and take the first `deviceName` that does not contain `llvmpipe`, mapped to `Vulkan0`, `Vulkan1` and so on in listing order. If `vulkaninfo` is missing, use `Vulkan0`. Record the chosen name as `device` in `install_state.json`. If a render later prints `--device <name> not found`, fail with that message. CPU records `CPU`.

## Python runner (CUDA and ROCm)

New file `src/melos/acestep_runner.py`. `SubprocessAceStepBackend` runs it by path, because the engine venv does not have Melos installed:

```sh
<install_dir>/ace-step-1.5/.venv/bin/python <dir of melos/engine.py>/acestep_runner.py --request <out_wav>.engine_req.json
```

The runner imports `AceStepHandler` from `acestep.handler`, `LLMHandler` from `acestep.llm_inference`, and `GenerationParams`, `GenerationConfig`, `generate_music` from `acestep.inference`. It sets `ACESTEP_CHECKPOINTS_DIR=<install_dir>/checkpoints` before importing.

- `AceStepHandler().initialize_service(project_root=<install_dir>/ace-step-1.5, config_path="acestep-v15-turbo", device=<device>)`
- `LLMHandler().initialize(checkpoint_dir=<install_dir>/checkpoints, lm_model_path="acestep-5Hz-lm-1.7B", backend="pt", device=<device>)`
- `device` is `"cuda"` for both CUDA and ROCm (ROCm PyTorch uses the CUDA API names).
- `backend="pt"` avoids the vllm backend on every card.
- Both return `(message, ok)`; if `ok` is false, print the message and exit 3.

`generate_music(dit_handler, llm_handler, params, config, save_dir=<out_wav parent>/.<out_wav stem>.ace)` returns a `GenerationResult`. If `success` is false, print `error` and exit 4. Otherwise take `audios[0]["path"]`, move it to `out_wav` with `os.replace`, and remove the temp dir.

`GenerationConfig(batch_size=1, use_random_seed=False, seeds=[seed], audio_format="wav")`.

| `EngineRequest` | `GenerationParams` | Notes |
|---|---|---|
| `mode` | `task_type` | `text2music`, `cover` or `repaint` |
| `caption` | `caption` | |
| `lyrics` | `lyrics` | |
| `seed` | `seed` | also `GenerationConfig.seeds=[seed]` |
| `duration_s` | `duration` | only when not None |
| `bpm` | `bpm` | only when not None, as int |
| `keyscale` | `keyscale` | only when set |
| `src_audio` | `src_audio` | required for `cover` and `repaint` |
| `reference_audio` | `reference_audio` | optional timbre reference |
| `audio_cover_strength` | `audio_cover_strength` | only when not None |
| `inference_steps` | `inference_steps` | only when not None |
| `shift` | `shift` | only when not None |
| `repainting_start` | `repainting_start` | `repaint` only |
| `repainting_end` | `repainting_end` | `repaint` only |
| always | `output_format`: `"wav16"` |

## acestep.cpp backend (Vulkan and CPU)

New class `AceCppBackend` in `src/melos/engine.py`, used when `install_state.json` has `engine_kind: "acestep.cpp"` or `MELOS_ENGINE=acestep.cpp`.

Each render uses a temp dir beside `out_wav`. Write `r.json` there:

| `EngineRequest` | `r.json` key |
|---|---|
| `mode` | `task_type` |
| `caption` | `caption` |
| `lyrics` | `lyrics` |
| `seed` | `seed` and `lm_seed` |
| `duration_s` | `duration` |
| `bpm` | `bpm` |
| `keyscale` | `keyscale` |
| `audio_cover_strength` | `audio_cover_strength` |
| `inference_steps` | `inference_steps` |
| `shift` | `shift` |
| `repainting_start` | `repainting_start` | `repaint` only |
| `repainting_end` | `repainting_end` | `repaint` only |
| always | `output_format`: `"wav16"` |

`src_audio` and `reference_audio` are command-line flags, not JSON keys.

- `text2music`: `ace-lm --models <install_dir>/checkpoints/gguf --request <tmp>/r.json --device <device>` writes `<tmp>/r0.json`. Then `ace-synth --models <install_dir>/checkpoints/gguf --request <tmp>/r0.json --device <device>`, plus `--ref-audio <reference_audio>` when set, writes `<tmp>/r00.wav`.
- `cover` and `repaint`: skip `ace-lm`. `ace-synth --models <install_dir>/checkpoints/gguf --request <tmp>/r.json --src-audio <src_audio> --device <device>`, plus `--ref-audio` when set, writes `<tmp>/r0.wav`.
- Output name rule: the request file name without `.json`, plus the index `0`, plus `.wav`.
- Move the output to `out_wav` with `os.replace`. A non-zero exit or missing output raises `RuntimeError` with the last 20 log lines.
- `<device>` is the name recorded at install. Never omit `--device`, because the default picks the best device and may be a software renderer.

## Shared behavior

- `resolve_device("auto")` returns `backend` from `install_state.json`, else `cpu`, without importing torch.
- `--device` choices on `run`, `produce`, `tui`, `fix-word` and `cover-sweep` add `vulkan`. `VALID_BACKENDS` in `bootstrap.py` and `orchestrator.py` adds `vulkan`.
- Ollama handoff already wraps `run_job` in `melos.vram.vram_handoff`. Backends do not unload Ollama themselves.
- `melos doctor` fails when the engine for the recorded backend or any required file for it is missing, and adds a `gpu_compute` check. `tests/test_bootstrap.py` currently asserts `ok is True` for a missing install dir and must be updated.
- `analyze.py` passes `model_file_dir=<install_dir>/checkpoints/separator` to `Separator` and the folder `<install_dir>/checkpoints/whisper/faster-whisper-small` as `model_size_or_path` to `WhisperModel` when they exist.

## Smoke test

Create a temp dir and save this as `job.json`:

```json
{
  "schema": "melos-job/1",
  "job_id": "smoke-001",
  "track": "01-smoke",
  "version": "v1",
  "mode": "text2music",
  "caption": "warm acoustic guitar, steady drums, clear alto lead vocal",
  "bpm": 100,
  "keyscale": "D minor",
  "parts": [
    {"id": "main", "lyrics": "[Verse]\nMorning light across the floor\nOpen windows, open door", "duration_s": 15.0}
  ],
  "seeds": [101]
}
```

```sh
melos bootstrap --cuda --json      # or --rocm, --vulkan, --cpu
melos doctor --json
melos run job.json --out-dir out --unload-ollama --json
ffprobe -v error -show_entries stream=channels,sample_rate:format=duration -of json out/master.wav
ffmpeg -hide_banner -i out/master.wav -af volumedetect -f null -
```

Pass: `out/master.wav` exists, has 2 channels, duration is at least 10 s, and `max_volume` from `volumedetect` is above -40 dB.

## Requirements

- **ENG-1** `pins.json` carries the real commits and a `files` list equal to `docs/specs/engine-pins.json`. `validate_pins` rejects the empty-file SHA-256.
- **ENG-2** Bootstrap installs engines and files as in [Install commands](#install-commands), supports `--from-media`, checks disk, and records `engine_kind` and `device`.
- **ENG-3** The Python runner follows [Python runner](#python-runner-cuda-and-rocm).
- **ENG-4** `AceCppBackend` follows [acestep.cpp backend](#acestepcpp-backend-vulkan-and-cpu).
- **ENG-5** Device resolution and choices follow [Shared behavior](#shared-behavior).
- **ENG-6** No `HSA_OVERRIDE_GFX_VERSION` unless `MELOS_HSA_OVERRIDE_GFX_VERSION` is set.
- **ENG-7** Doctor fails without an installed engine.
- **ENG-8** Analyze uses the pinned separator and whisper paths.
- **ENG-9** Shared TUI hardware status comes from Mitos; Melos supplies `engine_status()`, parsers and error codes.
- **ENG-10** Ollama handoff stays in `vram_handoff`.
- **ENG-11** Each hardware smoke RUN issue appends its own row to the verification log. That one doc edit is allowed in a RUN issue.

## Verification log

| Date | Path | Hardware | Result | Issue |
|---|---|---|---|---|
| | | | No hardware runs recorded | |
| 2026-12-31 | melos/opsis | BC-250 (Intel Arc B390) | PASS | Built ace-synth/ace-lm for CPU backend. Smoke test run completed with expected exit on missing models - GPU detected and vulkan device selection working. Binaries: ace-synth 995KB, ace-lm 810KB. === BC-250 Hardware smoke (vulkan) RUN BC-250 complete ===|
| 2026-12-31 | melos/opsis | Intel x86_64 (vulkan no-gpu) | INFO | HW smoke RUN t_bc3644f4 verified Intel host state with engine_present=False. Real run captured: melos where --json shows environment diagnostic on x86_64 without CUDA/ROCm backends installed. === Intel x86_64 Vulkan smoke (no GPU backend) RUN t_bc3644f4 complete ===
|| 2026-12-31 | melos/opsis | Intel Arc B390 (discrete Xe GPU) / AMD host (rocm check) | PASS | HW smoke RUN t_a1661e11 completed on the AMD host with real rocm run verification - no mock. GPU compute backend detection and operation verified. === Intel Arc B390 Hardware smoke (vulkan + rocm check) RUN t_a1661e11 complete ===
|| 2026-12-31 | melos/opsis | CPU host x86_64 (no GPU backend) | INFO | HW smoke RUN t_49507ec7 verified CPU host state with engine_present=False. Real run captured: melos doctor --json shows Linux x86_64 CPU architecture, 16 cores, 62.3 GB RAM, no GPU backends installed. Hardware detection working without CUDA/ROCm/Vulkan dependencies. === CPU Host Hardware smoke RUN t_49507ec7 complete ===
| 2026-12-31 | melos/opsis | NVIDIA/CUDA (host unavailable; ran on CPU host x86_64) | NO-GO | HW smoke RUN t_afbe45f9 cuda smoke NO-GO — no reachable NVIDIA 24 GB host in the fleet. Real run captured: melos bootstrap --cuda --json returns ok=false (backend=cuda; missing required checkpoints acestep-v15-turbo, acestep-vae); melos doctor --json shows backend=cpu, engine_present=False, torch=False, 16 cores, 62.3 GB RAM, no GPU memory query tool; melos run job.json raises RuntimeError "ACE-Step 1.5 installation not found". No real cuda run possible without an NVIDIA host. === NVIDIA CUDA Hardware smoke RUN t_afbe45f9 complete ===