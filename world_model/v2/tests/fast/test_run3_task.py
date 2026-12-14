"""run3_geo takes any registered carry task from its YAML (step 3.6): --task is required, truth classes and the mock's fixture folder / pre-move table are task data.
No sim, no network."""
import pytest

from world_model.v2.core import tasks as TK
from world_model.v2.core import task_load as TL
from world_model.v2.proposer import mock as MK
from world_model.v2.runs.carry import run3_geo as R3

NINE = ("box", "box_behind", "box_stand", "pot", "tray2", "tray4", "tray6", "tray6_behind")


def test_task_is_required(tmp_path):
    with pytest.raises(SystemExit, match="--task is required"):
        R3.main(["--worlds", "0", "--spec", "mock:geo:oracle", "--out", str(tmp_path / "o")])


def test_unregistered_task_refused(tmp_path):
    with pytest.raises(SystemExit, match="unknown task 'nope'"):
        R3.main(["--task", "nope", "--worlds", "0", "--spec", "mock:geo:oracle", "--out", str(tmp_path / "o")])


def test_every_registered_carry_task_accepted():
    assert set(NINE) <= set(R3.carry_tasks())


def test_no_task_has_truth_classes_so_every_world_is_unscored():
    for t in NINE:
        assert TK.task(t).truth_class_sets() is None and all(R3.feasibility_class(i, t) == "unscored" for i in range(50)), t


def test_mock_fixture_dir_and_premove_defaults():
    for t in NINE:
        assert MK.fixture_dir(t) == MK.TASK_FIXTURE_ROOT / f"geo_boxes_{t}", t
        assert MK.oracle_premove(t) == {}, t


def test_fixtures_exist_for_worlds_0_to_9_of_every_task():
    for t in NINE:
        for i in range(10):
            assert (MK.fixture_dir(t) / f"w{i:02d}.json").exists(), (t, i)


def test_motion_follows_the_task_fields():
    steps, rec = MK._motion("box_stand")
    assert [s["skill"] for s in steps] == ["grasp", "lift", "base_move", "place", "release"] and set(rec) == {"0", "1", "2", "3"}
    assert steps[2]["args"]["route"] == [dict(line=-0.5), dict(turn=180.0), dict(line=0.5)] and steps[3]["args"]["support"] == "counter2"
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
