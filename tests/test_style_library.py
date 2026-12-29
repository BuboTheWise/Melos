"""Starter Style Library, melos profile list, and melos style-sweep."""

from __future__ import annotations

import json
import re
import zipfile
from pathlib import Path

import numpy as np

from melos.cli import main
from melos.engine import EngineRequest, EngineResult
from melos.audio_io import write_wav
from melos.profiles import _scan_text_opsec_and_policy
from melos.schema import check_positive_caption, validate_job, validate_sonic_profile
from melos.style_library import BUILTIN_STYLES_DIR, load_style_library, style_sweep, validate_style

EXPECTED_IDS = {
    "dark-techno-electroclash",
    "electro-industrial-grit",
    "electro-industrial-sharp",
    "darkwave-post-punk",
    "trip-hop-noir",
    "cyberpunk-neurofunk-dnb",
    "dark-americana-outlaw",
    "acoustic-folk-campfire",
    "lofi-boom-bap",
    "synthwave-nightdrive",
    "dark-cinematic-hybrid",
    "crossover-punk-thrash",
    "ambient-modular-drone",
}

ARTIST_OR_TITLE_PATTERNS = [
    re.compile(p, re.IGNORECASE)
    for p in (
        r"pithos",
        r"\bfeat\.?\b",
        r"\bin the style of\b",
        r"\bsounds like\b",
    )
]


class MockBackend:
    def __init__(self) -> None:
        self.calls: list[EngineRequest] = []

    def render(self, request: EngineRequest) -> EngineResult:
        self.calls.append(request)
        sr = 16000
        t = np.arange(int(sr * 2.0)) / sr
        sig = (0.2 * np.sin(2 * np.pi * 220.0 * t)).astype(np.float32)
        write_wav(request.out_wav, sig, sr)
        return EngineResult(
            out_wav=request.out_wav,
            engine_name="ace-step-1.5",
            engine_commit="6c4f9b2a1e8d7f3049c5b2a18e4d7f3049c5b2a1",
            device=request.device,
        )


def test_builtin_library_has_13_valid_unique_clean_styles() -> None:
    files = sorted(BUILTIN_STYLES_DIR.glob("*.json"))
    assert len(files) == 13
    styles = load_style_library()
    ids = [s["id"] for s in styles]
    assert len(ids) == len(set(ids)) == 13
    assert set(ids) == EXPECTED_IDS
    for s in styles:
        portable = {k: v for k, v in s.items() if not str(k).startswith("_")}
        assert validate_sonic_profile(portable) == [], s["id"]
        assert validate_style(s) == [], s["id"]
        assert check_positive_caption(s["caption"]) == [], s["id"]
        assert s["caption"] == s["caption_recipe"]
        for key in ("id", "name", "genre", "mood", "bpm", "keyscale", "target_lufs", "caption", "vocal_profile", "tags", "description", "target_baselines"):
            assert key in s, (s["id"], key)
        if s["id"] == "ambient-modular-drone":
            assert s["vocal_profile"] == "instrumental"
            assert s["qa"]["vocal_profile"] == "instrumental"
        else:
            assert s["vocal_profile"] == "any"
            assert s["qa"]["vocal_profile"] == "any"
        text = json.dumps(s)
        assert _scan_text_opsec_and_policy(text, s["id"]) == []
        for pat in ARTIST_OR_TITLE_PATTERNS:
            assert not pat.search(text), (s["id"], pat.pattern)


def test_profile_list_json_and_tag_filter(capsys) -> None:
    assert main(["profile", "list", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["ok"] is True
    assert data["count"] == 13
    row = data["styles"][0]
    for key in ("id", "genre", "bpm", "keyscale", "mood", "tags", "description"):
        assert key in row

    assert main(["profile", "list", "--tag", "cyberpunk", "--json"]) == 0
    tagged = json.loads(capsys.readouterr().out)
    assert tagged["count"] >= 2
    assert all("cyberpunk" in s["tags"] for s in tagged["styles"])
    assert {s["id"] for s in tagged["styles"]} == {"dark-techno-electroclash", "cyberpunk-neurofunk-dnb"}


def test_style_sweep_dry_run_json_and_vocal_override(tmp_path: Path, capsys) -> None:
    lyrics = tmp_path / "lyrics.txt"
    lyrics.write_text("[Verse]\nHold the light inside the jar\n", encoding="utf-8")
    out = tmp_path / "sweep"
    rc = main([
        "style-sweep",
        "--lyrics", str(lyrics),
        "--profiles", "all",
        "--vocal-profile", "single_female",
        "--seeds", "101,102",
        "--out-dir", str(out),
        "--dry-run",
        "--json",
    ])
    assert rc == 0
    report = json.loads(capsys.readouterr().out)
    assert report["dry_run"] is True
    assert report["task_count"] == 26
    assert len(report["styles"]) == 13
    assert "routing_plan" in report
    assert report["routing_plan"]["task_count"] == 26
    for task in report["tasks"]:
        assert task["vocal_profile"] == "single_female"
        job = json.loads((out / task["job_file"]).read_text(encoding="utf-8"))
        assert validate_job(job) == []
        assert job["qa"]["vocal_profile"] == "single_female"
        assert check_positive_caption(job["caption"]) == []


def test_style_sweep_default_keeps_neutral_and_instrumental(tmp_path: Path) -> None:
    lyrics = tmp_path / "lyrics.txt"
    lyrics.write_text("A quiet line\n", encoding="utf-8")
    report = style_sweep(lyrics_path=lyrics, out_dir=tmp_path / "out", dry_run=True)
    by_style = {t["style_id"]: t["vocal_profile"] for t in report["tasks"]}
    assert by_style["ambient-modular-drone"] == "instrumental"
    assert all(v == "any" for k, v in by_style.items() if k != "ambient-modular-drone")


def test_style_sweep_mock_backend_writes_ranked_comparison(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr("melos.vram.unload_ollama_models", lambda base_url=None: {"reachable": False, "unloaded": [], "failed": []})
    lyrics = tmp_path / "lyrics.txt"
    lyrics.write_text("[Verse]\nHold the light inside the jar\n", encoding="utf-8")
    out = tmp_path / "live"
    backend = MockBackend()
    report = style_sweep(
        lyrics_path=lyrics,
        profiles="dark-techno-electroclash,trip-hop-noir,ambient-modular-drone",
        vocal_profile="single_female",
        seeds="101",
        out_dir=out,
        backend=backend,
        device="cpu",
    )
    assert report["ok"] is True
    assert (out / "style-sweep-comparison.json").is_file()
    assert (out / "style-sweep-comparison.md").is_file()
    comp = json.loads((out / "style-sweep-comparison.json").read_text(encoding="utf-8"))
    assert comp["count"] == 3
    assert [r["rank"] for r in comp["ranked"]] == [1, 2, 3]
    assert {r["style_id"] for r in comp["ranked"]} == {"dark-techno-electroclash", "trip-hop-noir", "ambient-modular-drone"}
    assert all(r["vocal_profile"] == "single_female" for r in comp["ranked"])
    assert len(backend.calls) == 3
    md = (out / "style-sweep-comparison.md").read_text(encoding="utf-8")
    assert "Style Sweep Comparison" in md
    assert "dark-techno-electroclash" in md


def test_custom_styles_dir_merges(tmp_path: Path, capsys) -> None:
    custom = tmp_path / "custom"
    custom.mkdir()
    base = json.loads((BUILTIN_STYLES_DIR / "trip-hop-noir.json").read_text(encoding="utf-8"))
    base["id"] = "custom-night-pulse"
    base["name"] = "Custom Night Pulse"
    base["tags"] = ["custom", "night"]
    (custom / "custom-night-pulse.json").write_text(json.dumps(base), encoding="utf-8")
    assert main(["profile", "list", "--dir", str(custom), "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["count"] == 14
    assert any(s["id"] == "custom-night-pulse" and s["source"] == "custom" for s in data["styles"])


def test_wheel_includes_style_library(tmp_path: Path) -> None:
    import shutil
    import subprocess
    import sys

    repo = Path(__file__).resolve().parent.parent
    wheel_dir = tmp_path / "wheels"
    uv = shutil.which("uv")
    if uv:
        cmd = [uv, "build", "--wheel", "--out-dir", str(wheel_dir), str(repo)]
    else:
        cmd = [sys.executable, "-m", "pip", "wheel", str(repo), "--no-deps", "-w", str(wheel_dir)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr[-500:]
    wheels = list(wheel_dir.glob("melos-*.whl"))
    assert wheels
    with zipfile.ZipFile(wheels[0]) as zf:
        names = [n for n in zf.namelist() if n.startswith("melos/data/styles/") and n.endswith(".json")]
    assert len(names) == 13


def test_style_sweep_quick_builtin_test_lyrics(tmp_path, capsys):
    import json
    from melos.cli import main

    rc = main([
        "style-sweep",
        "--quick",
        "--profiles", "dark-techno-electroclash,electro-industrial-grit",
        "--out-dir", str(tmp_path / "quick-sweep"),
        "--dry-run",
        "--json",
    ])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["task_count"] == 2
    job_file = tmp_path / "quick-sweep" / "jobs" / "dark-techno-electroclash-s101.job.json"
    if not job_file.exists():
        job_file = next((tmp_path / "quick-sweep" / "jobs").glob("dark-techno-electroclash*.json"))
    job = json.loads(job_file.read_text(encoding="utf-8"))
    assert "How now, brown cow? Unique New York!" in job["parts"][0]["lyrics"]
    assert job["parts"][0]["duration_s"] == 30.0
