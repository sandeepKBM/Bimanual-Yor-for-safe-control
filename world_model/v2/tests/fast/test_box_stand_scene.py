"""The box_stand scene: the numbers of envs/box_stand/task.yaml are those of the MolmoSpaces asset files, the stands stand on the floor, the box rests closed on the first stand with its
hidden block inside, and a low-tab scene is not changed by the new fields.  SIMULATION ONLY."""
import mujoco
import numpy as np
import pytest

from world_model.v2.backends.scenes import base_scene as BS
from world_model.v2.backends.scenes import contents as SC
from world_model.v2.backends.scenes import molmo_asset as MA
from world_model.v2.core import tasks as TK
from world_model.v2.core.worlds import base_scene as CBS
from world_model.v2.envs.table_behind.worlds import behind_world

STAND, BOX = "TV_Stand_223_1", "Box_28"


def _compiled(w):
    m = BS.build_spec(w, **{k: v for k, v in BS.build_kw("box_stand").items()}).compile()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    return m, d


def test_the_yaml_sizes_are_the_asset_sizes():
    kw = dict(TK.task("box_stand").world_kw)
    assert np.allclose(kw["counter_half"], MA.furniture(STAND)[0][1], atol=1e-4)
    assert np.allclose(kw["box_outer"], MA.closed_box(BOX), atol=1e-3)
    assert all(s["asset"] == kw["support_asset"] == STAND for s in CBS.scene_of("box_stand")["supports"])


@pytest.mark.parametrize("wi", [None, 0, 7])
def test_both_stands_stand_on_the_floor_and_there_is_no_pan_table(wi):
    w = behind_world("box_stand", 0 if wi is None else wi, nominal=wi is None)[1]
    m, d = _compiled(w)
    fz = float(m.geom("floor").pos[2])
    names = [m.geom(g).name or "" for g in range(m.ngeom)]
    assert not any("table" in n for n in names)
    for s in ("counter", "counter2"):
        gs = [g for g, n in enumerate(names) if n == s or n.startswith(s + "_part")]
        assert len(gs) == len(MA.furniture(STAND))
        lo = min(d.geom_xpos[g][2] - m.geom_size[g][2] for g in gs)
        top = d.geom_xpos[m.geom(s).id][2] + m.geom(s).size[2]
        assert lo == pytest.approx(fz, abs=1e-4) and top == pytest.approx(w.counter_top, abs=1e-9)


def test_a_resized_stand_is_refused_and_a_missing_asset_stops():
    w = behind_world("box_stand", 0, nominal=True)[1]
    import dataclasses
    with pytest.raises(ValueError, match="top half sizes"):
        BS.build_spec(dataclasses.replace(w, counter_half=(0.2, 0.5, 0.0478)))
    with pytest.raises(FileNotFoundError, match="no stand-in shape"):
        MA._xml_text("No Such Category", "No_Such_Model", MA.CARRY_ROOT)


def test_the_goal_stand_follows_its_drawn_yaw():
    import dataclasses
    w = dataclasses.replace(behind_world("box_stand", 0, nominal=True)[1], c2_yaw=0.08, c2_dxy=(0.05, -0.03))
    m, d = _compiled(w)
    R = d.geom_xmat[m.geom("counter2").id].reshape(3, 3)
    assert np.arctan2(R[1, 0], R[0, 0]) % np.pi == pytest.approx(0.08, abs=1e-9)
    t = BS.support_tops_behind(w)["counter2"]
    assert t["yaw"] == pytest.approx(0.08) and np.allclose(t["centre"], d.geom_xpos[m.geom("counter2").id][:2], atol=1e-9)


@pytest.mark.parametrize("wi", range(12))
def test_the_hidden_block_starts_inside_the_box(wi):
    w = behind_world("box_stand", wi)[1]
    for k in (0, 1):
        assert abs(w.contents_xy[k]) + w.contents_half[k] <= w.box_outer[k] / 2 - w.wall_t + 1e-9


def test_the_box_rests_on_the_stand_with_tabs_at_grasp_z():
    w = behind_world("box_stand", 0, nominal=True)[1]
    m, d = _compiled(w)
    z0 = float(d.body("obj").xpos[2])
    assert float(d.site("obj_grasp_left").xpos[2]) - z0 == pytest.approx(0.10) and float(d.geom("tab_left").xpos[2]) - z0 == pytest.approx(0.10)
    for _ in range(200):
        mujoco.mj_step(m, d)
    assert float(d.body("obj").xpos[2]) == pytest.approx(w.counter_top, abs=2e-3)
    assert np.allclose(d.body("obj").xpos[:2], w.obj_xy, atol=2e-3)


def test_the_low_tab_scenes_keep_their_tabs():
    for w in (SC.BoxWorld(), SC.TrayWorld()):
        assert w.grasp_z == SC.GRASP_Z == 0.0355 and w.support_asset == ""
