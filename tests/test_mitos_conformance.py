import json
from pathlib import Path

from mitos.testing import check_app

from melos.cli import main
from melos.mitos_guide import MelosGuide
from tests.test_qa_loop import _job


def test_melos_guide_conforms(tmp_path: Path) -> None:
    job = tmp_path / "job.json"
    job.write_text(json.dumps(_job()), encoding="utf-8")
    app = MelosGuide({"input": str(job), "out_dir": str(tmp_path / "out")})
    report = check_app(app)
    assert report["ok"] is True
    assert report["tool"] == "melos"


def test_melos_next_json(tmp_path: Path, capsys) -> None:
    job = tmp_path / "job.json"
    job.write_text(json.dumps(_job()), encoding="utf-8")
    code = main(["next", str(job), "--out-dir", str(tmp_path / "out"), "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert code == 0
    assert payload["schema"] == "mitos-next/1"
    assert payload["tool"] == "melos"
