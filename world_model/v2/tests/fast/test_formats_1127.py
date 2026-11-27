"""result-folder helper (README + verifying MANIFEST) and the task in the run3_geo / screen titles."""
import json
import re
from pathlib import Path

from world_model.v2.core import results as RS
from world_model.v2.runs.carry import run3_geo as R3

ROOT = Path(__file__).resolve().parents[2]


def test_finish_run_dir_readme_and_manifest(tmp_path):
    (tmp_path / "worlds").mkdir()
    (tmp_path / "CONFIG.json").write_text(json.dumps(dict(task="box_bookcase", spec="mock:geo:ok", argv=["x", "--worlds", "0-1"])))
    (tmp_path / "worlds" / "w00.json").write_text("{}")
    RS.finish_run_dir(tmp_path, cause="unit test", rulings=["USER 11-27 test"], commit="abc123")
    rd = (tmp_path / "README.md").read_text()
    assert "abc123" in rd and "unit test" in rd and "USER 11-27 test" in rd and "box_bookcase" in rd
    lines = (tmp_path / "MANIFEST.sha256").read_text().splitlines()
    rels = [ln.split("  ", 1)[1] for ln in lines]
    assert rels == sorted(rels) and "worlds/w00.json" in rels and "README.md" in rels and "MANIFEST.sha256" not in rels
    assert RS.verify_manifest(tmp_path) == []
    (tmp_path / "worlds" / "w00.json").write_text("{ }")
    assert RS.verify_manifest(tmp_path) == ["worlds/w00.json"]


def test_titles_and_cli_carry_task():
    s3 = (ROOT / "runs/carry/run3_geo.py").read_text()
    sc = (ROOT / "runs/carry/screen_worlds.py").read_text()
    assert re.search(r"# Run 3 geometry loop, task \{cfg", s3) and "--cause" in s3 and "finish_run_dir(out" in s3
    assert "Run 3 world screen, task {a.task}" in sc and "--cause" in sc and "finish_run_dir(out" in sc and "--no-finish" in sc
    assert R3.write_config  # CONFIG.json is written with task=a.task (run3_geo.write_config)
