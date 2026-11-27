"""box_bookcase_v2 is keyed by TASK, not by world index, in every data path it shared with box_bookcase (USER 11-26 "seperate box_bookcase properly").
Prior: an independent dict with equal values; mock geometry fixtures: its own folder, FileNotFoundError naming the task (never v1's files); oracle pre-move and grasp classes: none for v2.
No sim, no network."""
import pytest

from world_model.v2.nero.base import geom_prior as GP
from world_model.v2.proposer import mock as MK
from world_model.v2.runs.carry import geo_box_fixtures as GF
from world_model.v2.runs.carry import run3_geo as R3


def test_prior_independent_copy_scaled_start_y():
    """v2's prior is its own dict; it equals box_bookcase's except obj_dy = +-0.04 (USER 11-26 "Scale by counter width"), same key order, so the same random numbers:
    v2's obj_dy draw = 0.8 x box_bookcase's, every other field equal."""
    a, b = GP.GEOM_PRIOR["box_bookcase"], GP.GEOM_PRIOR["box_bookcase_v2"]
    assert a is not b and list(a) == list(b) and b["obj_dy"] == (-0.04, 0.04)
    assert {k: v for k, v in a.items() if k != "obj_dy"} == {k: v for k, v in b.items() if k != "obj_dy"}
    for i in range(50):
        d1, d2 = GP.draw("box_bookcase", i), GP.draw("box_bookcase_v2", i)
        assert d2["obj_dy"] == pytest.approx(0.8 * d1["obj_dy"], abs=1e-12)
        assert {k: v for k, v in d1.items() if k != "obj_dy"} == {k: v for k, v in d2.items() if k != "obj_dy"}


def test_fixture_folders_by_task():
    assert MK.fixture_dir("box_bookcase") == MK.FIXTURE_DIR
    d = MK.fixture_dir("box_bookcase_v2")
    assert d != MK.FIXTURE_DIR and d.name == "geo_boxes_box_bookcase_v2" and d.parent == MK.TASK_FIXTURE_ROOT
    assert GF.out_dir_of("box_bookcase_v2") == d and GF.out_dir_of("box_bookcase") == GF.OUT_DIR
    assert MK.load_geo_fixture("box_bookcase", 4)


def test_v2_fixture_absent_raises_naming_task_never_v1(tmp_path, monkeypatch):
    monkeypatch.setattr(MK, "TASK_FIXTURE_ROOT", tmp_path)            # an empty fixture root: no v2 file, and v1's files are never read instead
    for wi in (4, MK.HAND_WORLD):
        with pytest.raises(FileNotFoundError, match="box_bookcase_v2"):
            MK.load_geo_fixture("box_bookcase_v2", wi)


def test_v2_fixture_read_from_its_own_folder(tmp_path, monkeypatch):
    import json
    src = MK.FIXTURE_DIR / "w04.json"
    d = tmp_path / "geo_boxes_box_bookcase_v2"
    d.mkdir()
    (d / "w04.json").write_text(src.read_text())
    monkeypatch.setattr(MK, "TASK_FIXTURE_ROOT", tmp_path)
    assert MK.load_geo_fixture("box_bookcase_v2", 4) == MK._norm_fixture(json.loads(src.read_text()))
    with pytest.raises(FileNotFoundError, match="box_bookcase_v2"):
        MK.load_geo_fixture("box_bookcase_v2", 5)


def test_v2_world16_has_no_fixture():
    """v2 world 16: the generated boxes do not bind (11-26 run; open), so it has no file and a mock run of it raises naming the task."""
    assert (MK.fixture_dir("box_bookcase_v2") / "w00.json").exists()
    with pytest.raises(FileNotFoundError, match="box_bookcase_v2"):
        MK.load_geo_fixture("box_bookcase_v2", 16)


def test_oracle_tables_by_task():
    assert MK.oracle_premove("box_bookcase") is MK.ORACLE_PREMOVE and MK.ORACLE_PREMOVE
    assert MK.oracle_premove("box_bookcase_v2") == {}
    assert R3.feasibility_class(2) == "default_ok" and R3.feasibility_class(5, "box_bookcase") == "base_move"
    assert all(R3.feasibility_class(i, "box_bookcase_v2") == "none" for i in range(50))


def test_run3_geo_allows_bookcase_tasks_only():
    assert set(R3.BOOKCASE_TASKS) == {"box_bookcase", "box_bookcase_v2"}
    with pytest.raises(SystemExit, match="built for box_bookcase only"):
        R3.main(["--task", "tray6_behind", "--worlds", "0", "--spec", "mock:geo:oracle", "--out", "/nonexistent_x"])
