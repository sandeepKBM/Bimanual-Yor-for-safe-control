"""tests/fast/test_scene_data.py -- step 3.3: the environment of a task is YAML data (`scene:`): supports, draws (the geom prior), groups.  No sim."""
import numpy as np
import pytest

from world_model.v2.core import tasks as TK
from world_model.v2.core.task_load import load_tasks
from world_model.v2.core.worlds import base_scene as CB
from world_model.v2.nero.base import geom_prior as GP

NINE = ("box", "box_behind", "box_bookcase", "box_bookcase_v2", "pot", "tray2", "tray4", "tray6", "tray6_behind")
FIXED = ("box", "tray2", "tray4", "tray6", "pot")
COMMON = ("obj_dx", "obj_dy", "obj_yaw_deg", "counter_dz")
BOX = ("box_x", "box_y", "box_z")


@pytest.mark.parametrize("name", NINE)
def test_goal_support_is_a_flagged_support(name):
    sc = CB.scene_of(name)
    goal = [s["name"] for s in sc["supports"] if s.get("goal")]
    assert goal == [TK.TASKS[name].goal_support]
    assert all(s["geom"] == CB.GOAL_GEOMS[s["name"]] for s in sc["supports"] if s.get("goal"))


def test_derived_constants():
    assert CB.GOAL_GEOMS["counter2"] == "counter2" and CB.GOAL_GEOMS["bookcase_l1"] == "bookcase_l1_floor"
    assert (CB.RETREAT_M, CB.ADVANCE_M) == (0.5, 0.5)
    assert (CB.BC_INNER_W, CB.BC_INNER_H, CB.BC_FLOOR_W, CB.BC_PLINTH_H, CB.BC_DEPTH, CB.BC_T, CB.BC_GAP_M) == (1.1, 0.35, 0.3, 0.15, 0.45, 0.02, -0.25)


def test_draw_key_order():
    for t in FIXED:
        assert tuple(GP.GEOM_PRIOR[t]) == COMMON + (BOX if t == "box" else ())
    assert tuple(GP.GEOM_PRIOR["box_behind"]) == COMMON + BOX + ("c2_dx", "c2_dy")
    assert tuple(GP.GEOM_PRIOR["tray6_behind"]) == COMMON + ("c2_dx", "c2_dy")
    assert tuple(GP.GEOM_PRIOR["box_bookcase"]) == COMMON + BOX + ("bc_dx", "bc_dy", "bc_yaw_deg", "bc_l1_dh")


@pytest.mark.parametrize("name", FIXED)
def test_fixed_base_draws_new_user_2026_12_06(name):
    want = dict(obj_dx=(-0.05, 0.05), obj_dy=(-0.05, 0.05), obj_yaw_deg=(-10.0, 10.0), counter_dz=(-0.03, 0.03),
                box_x=(0.18, 0.26), box_y=(0.26, 0.34), box_z=(0.12, 0.18))
    for k, b in GP.BOUNDS[name].items():
        assert (b.lo, b.hi) == want[k] and b.tag == "USER 2026-12-06" and "approved for those assumed numbers update their headings" in b.src
    assert set(GP.BOUNDS[name]) == set(COMMON + (BOX if name == "box" else ()))
    for i in range(50):
        d = GP.draw(name, i)
        assert list(d) == list(GP.GEOM_PRIOR[name]) and all(lo <= d[k] <= hi for k, (lo, hi) in GP.GEOM_PRIOR[name].items())


def test_existing_tags_unchanged():
    for t in ("box_behind", "tray6_behind", "box_bookcase", "box_bookcase_v2"):
        assert all(b.tag == "ASSUMED" for b in GP.BOUNDS[t].values()), t
    assert "USER 11-26" in GP.BOUNDS["box_bookcase_v2"]["obj_dy"].src


def test_box_draw_prefix_equals_box_behind():
    """box and box_behind share the seed (fixed task box) and the first 7 keys: the same random numbers."""
    for i in range(10):
        a, b = GP.draw("box", i), GP.draw("box_behind", i)
        assert all(a[k] == b[k] for k in a)


def test_draw_without_draws_raises():
    with pytest.raises(ValueError, match="no scene.draws"):
        GP.draw("no_such_task", 0)


def test_groups():
    assert GP.GROUPS["size"] == BOX and GP.GROUPS["bookcase"] == ("bc_dx", "bc_dy", "bc_yaw_deg", "bc_l1_dh")


def _write(tmp_path, scene_yaml):
    d = tmp_path / "t"
    d.mkdir()
    (d / "task.yaml").write_text('kind: "box"\nbackend: "carry"\n' + scene_yaml)
    return tmp_path


def test_loader_rejects_bad_scene(tmp_path):
    with pytest.raises(ValueError, match="unknown type"):
        load_tasks(_write(tmp_path, 'scene:\n  supports:\n    - {name: a, type: nonsense, geom: g}\n'))


def test_loader_rejects_untagged_parameter(tmp_path):
    with pytest.raises(ValueError, match="tag and src"):
        load_tasks(_write(tmp_path, 'scene:\n  supports:\n    - {name: a, type: shelf_unit, geom: g, inner_w: {v: 1.0}}\n'))


def test_loader_rejects_untagged_draw(tmp_path):
    with pytest.raises(ValueError, match="tag"):
        load_tasks(_write(tmp_path, 'scene:\n  draws:\n    - obj_dx: {lo: -1, hi: 1}\n'))


def test_loader_keeps_draw_order(tmp_path):
    t = load_tasks(_write(tmp_path, 'scene:\n  draws:\n    - zz: {lo: 0, hi: 1, tag: ASSUMED, src: s}\n    - aa: {lo: 0, hi: 1, tag: ASSUMED, src: s}\n'))["t"]
    assert [k for k, _ in dict(t.scene)["draws"]] == ["zz", "aa"]
