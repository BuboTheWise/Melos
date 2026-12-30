"""ACE-Step 1.5 Python runner that maps EngineRequest to the real API.

This file is invoked by <install_dir>/ace-step-1.5/.venv/bin/python, because
the engine venv does not have Melos installed (LIC-5, ENG-3). It imports
AceStepHandler from acestep.handler, LLMHandler from acestep.llm_inference, and
GenerationParams, GenerationConfig, generate_music from acestep.inference.

Field mapping (EngineRequest -> AceStep 1.5 API):
- mode            -> task_type ("text2music", "cover", or "repaint")
- caption         -> prompt / caption (prompt for text2music, caption for cover/repaint)
- lyrics          -> lyrics (always present)
- seed            -> GenerationParams.seed AND GenerationConfig.seeds=[seed]
- duration_s      -> audio_duration / duration
- bpm             -> bpm
- keyscale        -> keyscale
- src_audio       -> src_audio
- reference_audio -> reference_audio
- audio_cover_strength -> audio_cover_strength
- inference_steps -> inference_steps
- shift           -> shift
- repainting_start    -> repainting_start
- repainting_end      -> repainting_end
"""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

# ACE-Step 1.5 is not in the engine venv path; don't import here.


def main(request_path: Path) -> int:
    """Entry point when run by <install_dir>/ace-step-1.5/.venv/bin/python.

    Reads request JSON, maps fields to GenerationParams+GenerationConfig,
    calls AceStepHandler.generate_music(), moves output to the requested path,
    then cleans up temp files. Returns 0 on success, non-zero on error.
    """

    request_json = request_path.read_text(encoding="utf-8")
    req: dict = json.loads(request_json)

    # Resolve checkpoint directory from environment or default
    checkpoints_dir = os.environ.get("ACESTEP_CHECKPOINTS_DIR", "/checkpoints")

    # Initialize AceStepHandler
    ace_project_root = Path(os.environ.get("MELOS_ACESTEP_DIR"))  # type: ignore[assignment]
    if ace_project_root is None:
        ace_project_root = ace_step_1_5_dir()  # pylint: disable=undefined-variable
    config_path = req.get("config", "acestep-v15-turbo")

    try:
        from acestep.handler import AceStepHandler
        dit_handler = AceStepHandler(
            project_root=str(ace_project_root),
            config_path=config_path,
            device="cuda",  # ROCm PyTorch uses CUDA API names (ENG-3)
        )

    except ImportError as e:
        print(f"ACE-Step import failed: {e}", file=sys.stderr)
        return 1

    # Initialize LLMHandler
    lm_checkpoint = "acestep-5Hz-lm-1.7B"
    llm_checkpoint_dir = Path(checkpoints_dir) / lm_checkpoint

    try:
        from acestep.llm_inference import LLMHandler

        llm_handler = LLMHandler(
            checkpoint_dir=str(checkpoints_dir),
            lm_model_path=lm_checkpoint,
            backend="pt",  # Avoid vllm (ENG-3)
            device="cuda",
        )

    except ImportError as e:
        print(f"LLMHandler import failed: {e}", file=sys.stderr)
        return 1

    # Build GenerationParams from EngineRequest fields
    task_type = req.get("task_type")  # "text2music", "cover", or "repaint"
    prompt = req.get("prompt")
    lyrics = req.get("lyrics", "")
    seed: int = req.get("seed", 42)

    params = {
        "task_type": task_type,
        "caption": prompt if task_type == "text2music" else "",
        "lyrics": lyrics,
        "duration": req.get("audio_duration"),
        "bpm": int(req.get("bpm", 100)) if req.get("bpm") else None,
        "keyscale": req.get("keyscale"),
        "src_audio": req.get("src_audio"),
        "reference_audio": req.get("reference_audio"),
        "audio_cover_strength": req.get("audio_cover_strength"),
        "inference_steps": req.get("inference_steps"),
        "shift": req.get("shift"),
        "repainting_start": req.get("repainting_start"),
        "repainting_end": req.get("repainting_end"),
    }

    # Build GenerationConfig
    config = {
        "batch_size": 1,
        "use_random_seed": False,
        "seeds": [seed],
        "audio_format": "wav",
    }

    # Generate music
    try:
        from acestep.inference import generate_music

        save_dir = Path(req.get("output_path", request_path.parent)).parent

        result = generate_music(
            dit_handler=dit_handler,
            llm_handler=llm_handler,
            params=params,
            config=config,
            save_dir=str(save_dir / f".{Path(request_path.stem).stem}"),
        )

    except ImportError as e:
        print(f"generate_music import failed: {e}", file=sys.stderr)
        return 1

    if not result.success:
        print(f"Generation failed: {result.error}", file=sys.stderr)
        return 4

    audio_path = Path(result.audios[0]["path"])
    output_wav = Path(req.get("output_path", str(audio_path)))
    output_wav.parent.mkdir(parents=True, exist_ok=True)

    try:
        shutil.move(str(audio_path), str(output_wav))
    except OSError as e:
        print(f"Cannot move audio to {output_wav}: {e}", file=sys.stderr)
        return 1

    temp_dir = output_wav.with_suffix("")[f".{Path(request_path.stem).stem}"] if Path(request_path.stem).suffix == ".json" else None
    if temp_dir and temp_dir.is_dir():
        shutil.rmtree(temp_dir, ignore_missing_ok=True)

    # Clean up request file
    try:
        request_path.unlink(missing_ok=False)
    except OSError:
        pass

    return 0


def ace_step_1_5_dir() -> Path:
    """Return ACE-Step 1.5 installation dir from pins.json or env."""
    import importlib.util
    if importlib.util.find_spec("melos") is None:
        raise ImportError("Cannot find melos module")

    from melos.bootstrap import default_install_dir, load_pins

    return Path(default_install_dir()) / "ace-step-1.5"


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: acestep_runner.py --request <path-to-json>", file=sys.stderr)
        sys.exit(2)

    action = sys.argv[1]

    if action == "--request":
        request_path = Path(sys.argv[2])
        ret = main(request_path)
        sys.exit(ret)

    print(f"Unknown command: {action}", file=sys.stderr)
    sys.exit(2)
