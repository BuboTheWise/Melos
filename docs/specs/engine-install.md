# Melos engine installation and hardware backends

Status: specified 2026-12-30, not implemented. Every hardware path below is **[UNVERIFIED]** until a real hardware run is recorded in the [Verification log](#verification-log).

## Why

At commit `eaa31de`, Melos cannot install or run a real render engine:

- `src/melos/pins.json` pins a nonexistent `ace-step/ACE-Step-1.5` commit and uses the empty-file SHA-256 (`e3b0c442...`) for all four checkpoints.
- `src/melos/bootstrap.py` only prints a plan and verifies files; it never clones, installs PyTorch, or downloads weights.
- `src/melos/engine.py` invokes a nonexistent `acestep/cli.py` or `-m acestep --config` with wrong JSON field names and `sys.executable` instead of an engine venv.
- `resolve_device` requires `torch` inside the Melos venv, and `melos doctor` reports `ok: true` when no engine is installed.
- `pins.json` sets `HSA_OVERRIDE_GFX_VERSION=10.3.0` for every AMD GPU, and `docs/RUNBOOK.md` points BC-250 hosts at `--rocm` even though stock ROCm PyTorch has no `gfx1013` kernels.
- `src/melos/analyze.py` ignores pinned checkpoint paths for `audio-separator` and `faster-whisper`.

## Target matrix

| Hardware | Flag | Engine | Compute | Status |
|---|---|---|---|---|
| NVIDIA GPU | `--cuda` | ACE-Step 1.5 (Python venv) | PyTorch 2.10 `cu128` | [UNVERIFIED] |
| Discrete AMD GPU | `--rocm` | ACE-Step 1.5 (Python venv) | PyTorch `rocm6.4` (`pt` LM backend) | [UNVERIFIED] |
| BC-250 (`gfx1013`, 16 GB) | `--vulkan` | `acestep.cpp` (MIT, GGUF) | Vulkan (`--device Vulkan0`) | [UNVERIFIED] |
| Intel Arc / Xe | `--vulkan` | `acestep.cpp` (MIT, GGUF) | Vulkan (`--device Vulkan0`) | [UNVERIFIED] |
| CPU-only / CI | `--cpu` | ACE-Step 1.5 (Python venv) | PyTorch CPU | [UNVERIFIED] |

**Intel decision:** Upstream `ACE-Step-1.5` `requirements-xpu.txt` does not ship Linux PyTorch XPU wheels. Intel Arc and Xe hosts use `--vulkan` via `acestep.cpp`, which runs natively on Vulkan with MIT GGUF weights and no PyTorch XPU dependency. Passing `--xpu` fails fast with a message pointing to `--vulkan` or `--cpu` unless `MELOS_XPU_TORCH_INDEX` is explicitly set.

## Pinned engines and weights

All engines and weights are MIT-licensed and free of Meta/Facebook and Google models (LIC-2).

### Python engine: ACE-Step 1.5 (`--cuda`, `--rocm`, `--cpu`)

- Repo: `https://github.com/ACE-Music/ACE-Step-1.5.git` (MIT), commit `2e59c9d00d62c86ddb3d3b779203a20663f001f7` (matches Pithos `offline/image.lock`).
- Python: 3.11 or 3.12 in an isolated engine venv `<install_dir>/ace-step-1.5/.venv`.
- Weights from `ACE-Music/Ace-Step1.5` at revision `19671f406d603126926c1b7e2adc169acbcade22` (MIT). All four components are required:

| Component | Path under `<install_dir>/checkpoints/` | Bytes | SHA-256 |
|---|---|---|---|
| DiT turbo | `acestep-v15-turbo/model.safetensors` | 4787825604 | `3f6e0797fad420a39bd33979eb6e840e30989e34a3794e843d23b60ec6e422d7` |
| Silence latent | `acestep-v15-turbo/silence_latent.pt` | 3841215 | `a778e9dd942f5e8b2c09c55370782d318834432b03dabbcdf70e6ed49ad6358b` |
| VAE | `vae/diffusion_pytorch_model.safetensors` | 337431388 | `da17edb604c40deaf09e9b24974e590d1ca83a374070e5d0884cfa4bed9a99b0` |
| 5Hz LM 1.7B | `acestep-5Hz-lm-1.7B/model.safetensors` | 3708521528 | `f161689da73e5ecefa28ff780d51c2d92a00f056d021d7933c779ed5c6cd7db8` |
| Text encoder | `Qwen3-Embedding-0.6B/model.safetensors` | 1191586416 | `0437e45c94563b09e13cb7a64478fc406947a93cb34a7e05870fc8dcd48e23fd` |

Supporting config and tokenizer JSON/py files in those four folders are fetched alongside them and verified against Pithos `offline/image.lock` when present.

### Vulkan engine: acestep.cpp (`--vulkan`)

- Repo: `https://github.com/ServeurpersoCom/acestep.cpp.git` (MIT), commit `dea01b490beb0a58dfd6d4b8d37bfb8392236176`, cloned with `--recurse-submodules` and built with `./buildvulkan.sh` (CMake `-DGGML_VULKAN=ON`).
- Binaries installed to `<install_dir>/acestep.cpp/build/ace-lm` and `<install_dir>/acestep.cpp/build/ace-synth`.
- Weights from `Serveurperso/ACE-Step-1.5-GGUF` at revision `666ac70204440867d8c01ba4b119cc79c95b370a` (MIT), stored under `<install_dir>/checkpoints/gguf/`:

| Role | Filename | Bytes | SHA-256 |
|---|---|---|---|
| DiT turbo | `acestep-v15-turbo-Q8_0.gguf` | 2549528000 | `288f708a61cfc241013a98a62f98ba331f83fe34d0d3559acdd9b0f6a2f7cd6b` |
| VAE | `vae-BF16.gguf` | 337420928 | `0599862ac5d15cd308e1d2e368373aea6c02e25ebd1737ad4a4562a0901b0ef8` |
| 5Hz LM 1.7B | `acestep-5Hz-lm-1.7B-Q8_0.gguf` | 1975837568 | `726f99a82f050b32ebc5c5e36acaa9d7acd06bfe5e579a62b00e0d0d6d0b7ec6` |
| Text encoder | `Qwen3-Embedding-0.6B-Q8_0.gguf` | 784144960 | `972f23255e46adfe744a0eb9a0039f3c63988f65753b0968d776e8b27168c321` |

Total Vulkan GGUF set is about 5.6 GB on disk, leaving headroom inside the 16 GB BC-250 unified memory budget once Ollama is unloaded.

### Optional QA weights

- Stem separator: `separator/model_bs_roformer_ep_317_sdr_12.9755.ckpt` (MIT), SHA-256 `5b84f37e8d444c8cb30c79d77f613a41c05868ff9c9ac6c7049c00aefae115aa`.
- Whisper lyric QA: `Systran/faster-whisper-small` rev `536b0662742c02347bc0e980a01041f333bce120` (MIT), `whisper/faster-whisper-small/model.bin` (483546902 bytes), SHA-256 `3e305921506d8872816023e4c273e75d2419fb89b24da97b4fe7bce14170d671`.

## Requirements

- **ENG-1 (Real pins)** `src/melos/pins.json` records the real commits, Hugging Face revisions, byte sizes, and SHA-256 hashes above for both `ace-step-1.5` and `acestep.cpp`. `validate_pins` rejects the empty-file SHA-256 (`e3b0c442...`).
- **ENG-2 (Real bootstrap)** `melos bootstrap --cuda|--rocm|--vulkan|--cpu` checks free disk (`bytes_to_fetch + 5 GB`), installs the engine, downloads missing checkpoints to `<file>.part` with `curl -fL --retry 3 -C -`, verifies SHA-256, and atomically renames them. `--from-media <path>` copies and verifies with zero network. On `cuda`/`rocm`/`cpu`, bootstrap clones `ACE-Step-1.5` at its pinned commit, creates `<install_dir>/ace-step-1.5/.venv` on Python 3.11-3.12 (via `uv`), and installs dependencies (`uv sync` with `cu128` for CUDA; `requirements-rocm-linux.txt` with `rocm6.4` for ROCm; CPU torch for CPU). On `vulkan`, bootstrap clones `acestep.cpp` with submodules and runs `./buildvulkan.sh`. Bootstrap writes `<install_dir>/config.json` (`backend`, `engine_kind`, `engine_dir`, `checkpoints_dir`) and ends with a real GPU/Vulkan smoke check.
- **ENG-3 (Python API runner)** Add `src/melos/acestep_runner.py`, invoked by `SubprocessAceStepBackend` using `<install_dir>/ace-step-1.5/.venv/bin/python` with `ACESTEP_CHECKPOINTS_DIR=<install_dir>/checkpoints`. It loads `AceStepHandler.initialize_service(project_root, config_path, device)` and `LLMHandler.initialize(checkpoint_dir, lm_model_path, backend, device)` (`backend="pt"` on ROCm), builds `GenerationParams` and `GenerationConfig(batch_size=1, use_random_seed=False, seeds=[seed], audio_format="wav")`, calls `generate_music(..., save_dir)`, and atomically renames the WAV to `out_wav`. Supports `text2music`, `cover`, and `repaint`.
- **ENG-4 (Vulkan backend)** Add `AceCppBackend` in `src/melos/engine.py`, selected when `config.json` records `engine_kind: "acestep.cpp"` (or `MELOS_ENGINE=acestep.cpp`). Writes `r.json` with `output_format: "wav16"`. For `text2music`, runs `ace-lm --models <gguf_dir> --request r.json` (writes `r0.json`), then `ace-synth --models <gguf_dir> --request r0.json [--ref-audio <path>] [--device Vulkan0]` (writes `<base>0.wav`). For `cover` and `repaint`, skips `ace-lm` and passes `--src-audio <path>` directly to `ace-synth`. Atomically renames `<base>0.wav` to `out_wav`. Never falls back silently to CPU or `llvmpipe`.
- **ENG-5 (Device resolution)** `resolve_device("auto")` reads `<install_dir>/config.json` first, then probes the engine venv or Vulkan device, without requiring `torch` in the Melos venv.
- **ENG-6 (No global HSA override)** Remove `HSA_OVERRIDE_GFX_VERSION=10.3.0` from `pins.json`. Only set `HSA_OVERRIDE_GFX_VERSION` when the user explicitly provides `MELOS_HSA_OVERRIDE_GFX_VERSION`.
- **ENG-7 (Honest doctor)** `melos doctor` sets `ok: false` when the configured engine binary/venv or required checkpoints are missing, includes a `gpu_compute` check, and prints the exact `melos bootstrap` command in its hint.
- **ENG-8 (Offline QA paths)** `src/melos/analyze.py` passes `<install_dir>/checkpoints/separator` as `model_file_dir` to `audio-separator` and `<install_dir>/checkpoints/whisper/faster-whisper-small` to `faster-whisper` when present, so offline QA never attempts a network download.
- **ENG-9 (Shared Mitos TUI)** Shared GPU vitals, engine line, remedies, and log parsers live in [Mitos](https://github.com/BuboTheWise/Mitos/blob/main/docs/DESIGN.md#hardware-status). Melos deletes `src/melos/ui_gpu.py`, implements `engine_status()`, returns `AceCppLogParser` for `vulkan` and `TqdmLogParser` for `ace-step-1.5` from `log_parsers()`, and classifies engine errors with `mitos.remedies.classify_engine_error`.
- **ENG-10 (VRAM handoff)** Unload Ollama models before every real render pass (both `SubprocessAceStepBackend` and `AceCppBackend`), restoring afterward unless disabled.
- **ENG-11 (Verification log)** Every hardware smoke run appends one row below.

## Verification log

| Date | Path | Hardware | Result | Issue |
|---|---|---|---|---|
| | | | No hardware runs recorded | |
