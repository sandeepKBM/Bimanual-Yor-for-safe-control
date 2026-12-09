"""run3_geo takes any registered carry task from its YAML (step 3.6): --task is required, truth classes and the mock's fixture folder / pre-move table are task data.
No sim, no network."""
import pytest

from world_model.v2.core import tasks as TK
from world_model.v2.core import task_load as TL
from world_model.v2.proposer import mock as MK
from world_model.v2.runs.carry import run3_geo as R3

# the sets run3_geo.DEFAULT_OK / BASE_MOVE held before step 3.6 (MEASURED 2026-11-20 grasp alternatives, worlds 0..49)
OLD_DEFAULT_OK = frozenset({1, 2, 3, 9, 14, 16, 19, 20, 23, 25, 33, 35, 37, 38, 49})
OLD_BASE_MOVE = frozenset({5, 6, 10, 13, 18, 22, 24, 26, 27, 29, 31, 41, 45, 47, 48})
OLD_PREMOVE = {5: (0.0, 0.0, -5.0), 6: (0.0, -0.05, 0.0), 10: (0.0, 0.0, 10.0), 13: (0.0, -0.1, 0.0), 18: (0.0, -0.05, 0.0), 22: (0.0, -0.05, 0.0), 24: (0.0, 0.0, 15.0),
               26: (0.0, 0.05, -10.0), 27: (0.0, 0.0, 5.0), 29: (0.0, 0.05, 0.0), 31: (0.0, 0.0, 5.0), 41: (0.0, 0.0, 5.0), 45: (0.0, -0.05, 10.0), 47: (0.0, -0.05, 5.0),
               48: (0.0, -0.05, 0.0)}
NINE = ("box", "box_behind", "box_bookcase", "box_bookcase_v2", "pot", "tray2", "tray4", "tray6", "tray6_behind")


def test_task_is_required(tmp_path):
    with pytest.raises(SystemExit, match="--task is required"):
        R3.main(["--worlds", "0", "--spec", "mock:geo:oracle", "--out", str(tmp_path / "o")])


def test_unregistered_task_refused(tmp_path):
    with pytest.raises(SystemExit, match="unknown task 'nope'"):
        R3.main(["--task", "nope", "--worlds", "0", "--spec", "mock:geo:oracle", "--out", str(tmp_path / "o")])


def test_every_registered_carry_task_accepted():
    assert set(NINE) <= set(R3.carry_tasks())


def test_truth_classes_equal_the_old_sets():
    ok, mv = TK.task("box_bookcase").truth_class_sets()
    assert ok == OLD_DEFAULT_OK and mv == OLD_BASE_MOVE
    d = dict(TK.task("box_bookcase").truth_classes)
    assert d["tag"] == "MEASURED" and "2026-11-20_grasp_alternatives/01_table.md" in d["src"]
    for i in range(50):
        assert R3.feasibility_class(i, "box_bookcase") == ("default_ok" if i in OLD_DEFAULT_OK else "base_move" if i in OLD_BASE_MOVE else "none")


def test_only_box_bookcase_has_classes_and_the_rest_score_unscored():
    for t in NINE:
        has = TK.task(t).truth_class_sets() is not None
        assert has == (t == "box_bookcase"), t
        if not has:
            assert all(R3.feasibility_class(i, t) == "unscored" for i in range(50)), t


def test_mock_fixture_dir_and_premove_come_from_yaml():
    assert TK.task("box_bookcase").mock_fixture_dir() == "stack/proposer/fixtures/geo_boxes"
    assert MK.fixture_dir("box_bookcase").parts[-4:] == ("stack", "proposer", "fixtures", "geo_boxes")
    assert MK.oracle_premove("box_bookcase") == OLD_PREMOVE
    assert TK.task("box_bookcase_v2").mock_fixture_dir() is None and MK.oracle_premove("box_bookcase_v2") == {}
    for t in NINE:
        if t != "box_bookcase":
            assert MK.fixture_dir(t) == MK.TASK_FIXTURE_ROOT / f"geo_boxes_{t}", t
            assert MK.oracle_premove(t) == {}, t


def test_fixtures_exist_for_worlds_0_to_9_of_every_task():
    for t in NINE:
        if t == "box_bookcase_v2":
            continue                                                              # v2 world 16 has none (the boxes do not bind); worlds 0..9 are checked in test_bookcase_v2_separate
        for i in range(10):
            assert (MK.fixture_dir(t) / f"w{i:02d}.json").exists(), (t, i)


def test_motion_follows_the_task_fields():
    steps, rec = MK._motion("box_bookcase")
    assert [s["skill"] for s in steps] == ["grasp", "lift", "base_move", "move", "place", "release"]
    assert steps[3]["args"]["dx"] == -0.05 and steps[4]["args"]["support"] == "bookcase_l1"
    assert steps[2]["args"]["route"] == [dict(line=-0.5), dict(turn=180.0), dict(line=1.0), dict(line=0.25)]
    s2, _ = MK._motion("box_bookcase_v2")                                          # insert_m = 0: no move step
    assert [s["skill"] for s in s2] == ["grasp", "lift", "base_move", "place", "release"]
    s3, _ = MK._motion("tray6_behind")
    assert s3[1]["args"]["route"] == [dict(line=-0.5), dict(turn=180.0), dict(line=0.5)] and s3[2]["args"]["support"] == "counter2"
    assert MK._motion("box")[0][-2]["args"]["support"] == "shelf" and MK._motion("pot")[0][-2]["args"]["support"] == "counter"


def test_loader_rules_for_the_new_keys(tmp_path):
    def load(extra):
        (tmp_path / "t").mkdir(exist_ok=True)
        (tmp_path / "t" / "task.yaml").write_text('kind: "box"\nbackend: "carry"\n' + extra)
        return TL.load_tasks(tmp_path)
    ok = 'truth_classes:\n  default_ok: [1]\n  base_move: [2]\n  tag: "MEASURED"\n  src: "x"\n'
    assert load(ok)["t"].truth_class_sets() == (frozenset({1}), frozenset({2}))
    assert load("truth_classes: null\n")["t"].truth_class_sets() is None
    with pytest.raises(ValueError, match="truth_classes"):
        load(ok.replace('  src: "x"\n', ""))                                       # src missing
    with pytest.raises(ValueError, match="truth_classes"):
        load(ok + "  extra: 1\n")                                                  # unknown key
    with pytest.raises(ValueError, match="both"):
        load(ok.replace("base_move: [2]", "base_move: [1]"))
    pm = 'mock:\n  oracle_premove:\n    tag: "ASSUMED"\n    src: "x"\n    table:\n      3: [0.0, 0.05, 5.0]\n'
    assert load(pm)["t"].oracle_premove() == {3: (0.0, 0.05, 5.0)}
    with pytest.raises(ValueError, match="mock.oracle_premove"):
        load(pm.replace('    src: "x"\n', ""))
    with pytest.raises(ValueError, match="mock"):
        load("mock:\n  nope: 1\n")
