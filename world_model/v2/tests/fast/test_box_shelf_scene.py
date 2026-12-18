"""The box_shelf scene: the numbers of envs/box_shelf/task.yaml are those of the MolmoSpaces shelf asset file, board 2 is the support (counter and counter 2) with the other boxes of the shelf placed
relative to it, both shelves stand on the floor, the box rests on board 2, and the box_stand scene is the one it was before the support selector existed.  SIMULATION ONLY."""
import dataclasses

import mujoco
import numpy as np
import pytest

from world_model.v2.backends import base_sweep as BSW
from world_model.v2.backends.scenes import base_scene as BS
from world_model.v2.backends.scenes import molmo_asset as MA
from world_model.v2.core import tasks as TK
from world_model.v2.core.worlds import base_scene as CBS
from world_model.v2.envs.table_behind.worlds import behind_world

SHELF, BOX, STAND = "Shelving_Unit_215_1", "Box_28", "TV_Stand_223_1"
FLOOR_Z = 0.007152878373434972          # MODEL: base_geometry (the swerve base's lowest wheel point)


def _compiled(w, task="box_shelf"):
    m = BS.build_spec(w, **BS.build_kw(task)).compile()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    return m, d


def _kw():
    return dict(TK.task("box_shelf").world_kw)


def _geoms(m, s):
    return [g for g in range(m.ngeom) if (m.geom(g).name or "") == s or (m.geom(g).name or "").startswith(s + "_part")]


def test_the_yaml_sizes_are_the_asset_sizes():
    kw = _kw()
    top = MA.furniture(SHELF, kw["support_top"])[0]
    assert np.allclose(kw["counter_half"], top[1], atol=1e-4)
    assert kw["counter_centre"][2] == pytest.approx(FLOOR_Z + MA.furniture_height(SHELF, kw["support_top"]) - top[1][2], abs=1e-5)
    assert kw["support_top"] == pytest.approx(0.4578, abs=1e-3) and top[1][2] * 2 == pytest.approx(0.0369, abs=1e-3)       # board 2: top 0.458 m, 0.037 m thick
    assert 2 * top[1][0] == pytest.approx(0.273, abs=1e-3) and 2 * top[1][1] == pytest.approx(1.62, abs=1e-2)               # 0.27 m deep, 1.62 m wide
    assert np.allclose(kw["box_outer"], MA.closed_box(BOX), atol=1e-3)
    assert all(s["asset"] == kw["support_asset"] == SHELF for s in CBS.scene_of("box_shelf")["supports"])
    assert len(MA.furniture(SHELF, kw["support_top"])) == len(MA.furniture(SHELF)) == 9            # the same nine collision boxes whichever one is the support


def test_the_selector_picks_board_2_and_refuses_what_is_not_a_board():
    parts = MA.furniture(SHELF, _kw()["support_top"])
    z = {n: o[2] for n, _, o in parts}
    half = {n: h for n, h, _ in parts}
    # relative to board 2: board 3 is 0.428 m above its centre (0.39 m free above its top face), the bottom board 0.2947 m below
    assert sorted(round(z[n], 3) for n in z if half[n][0] == pytest.approx(0.1365) and n != "top") == [0.428]
    assert min(z.values()) == pytest.approx(-0.2947, abs=1e-3)
    assert 0.428 - half["part3"][2] - half["top"][2] == pytest.approx(0.3911, abs=1e-3)
    with pytest.raises(ValueError, match="boxes have their top face"):
        MA.furniture(SHELF, 0.60)
    with pytest.raises(ValueError, match="boxes have their top face"):
        MA.furniture(SHELF, 1.286)                # two top boxes at the same height (the end posts): not a unique support
    assert MA.furniture(STAND, 0.0) == MA.furniture(STAND)
    assert MA.furniture(SHELF)[0][1][2] > 0.6      # support 0.0 = the highest box, here an end post (never the board)


@pytest.mark.parametrize("wi", [None, 0, 7])
def test_both_shelves_stand_on_the_floor_with_board_2_as_the_support(wi):
    w = behind_world("box_shelf", 0 if wi is None else wi, nominal=wi is None)[1]
    m, d = _compiled(w)
    fz = float(m.geom("floor").pos[2])
    assert fz == pytest.approx(FLOOR_Z, abs=1e-9)
    names = [m.geom(g).name or "" for g in range(m.ngeom)]
    assert not any("table" in n for n in names)
    for s in ("counter", "counter2"):
        gs = _geoms(m, s)
        assert len(gs) == 9
        lo = min(d.geom_xpos[g][2] - m.geom_size[g][2] for g in gs)
        g2 = m.geom(s)
        assert lo == pytest.approx(fz, abs=1e-4)                                              # the posts' feet are on the floor
        assert d.geom_xpos[g2.id][2] + g2.size[2] == pytest.approx(w.counter_top, abs=1e-9)    # the support top = board 2's top
        assert np.allclose(g2.size, w.counter_half, atol=1e-9)
        above = [g for g in gs if g != g2.id and d.geom_xpos[g][2] - m.geom_size[g][2] > w.counter_top - 1e-9]
        assert above and min(d.geom_xpos[g][2] - m.geom_size[g][2] for g in above) - w.counter_top == pytest.approx(0.39, abs=2e-3)   # the next board is 0.39 m above
        # the other wide boards share board 2's xy centre (MODEL); the posts stand at its ends
        assert abs(np.mean([d.geom_xpos[g][1] for g in gs if m.geom_size[g][1] > 0.5]) - d.geom_xpos[g2.id][1]) < 1e-9
    c1, c2 = d.geom_xpos[m.geom("counter").id][:2], d.geom_xpos[m.geom("counter2").id][:2]
    assert np.allclose(c1, w.counter_centre[:2], atol=1e-9)
    assert np.allclose(c2, BS.mirror(w.counter_centre[:2], BS.mirror_centre()) + np.asarray(w.c2_dxy), atol=1e-9)


def _post_faces(m, d, s, axis_sign):
    """x of the face of the end posts of shelf `s` that is nearest to (axis_sign -1: smallest x) / farthest: (front face, back face)."""
    xs = [(d.geom_xpos[g][0], m.geom_size[g][0]) for g in _geoms(m, s) if m.geom_size[g][0] < 0.05 and m.geom_size[g][2] > 0.6]
    assert len(xs) == 4
    lo, hi = min(x - h for x, h in xs), max(x + h for x, h in xs)
    return (lo, hi) if axis_sign < 0 else (hi, lo)


def test_the_shelf_opens_toward_the_robot_and_the_goal_shelf_faces_it():
    w = behind_world("box_shelf", 0, nominal=True)[1]
    m, d = _compiled(w)
    f1, b1 = _post_faces(m, d, "counter", -1)          # shelf 1: the front is its smallest x (the robot is at x ~ 0)
    f2, b2 = _post_faces(m, d, "counter2", +1)         # shelf 2 is turned 180 deg: its front is its largest x (the robot ends at x = -1)
    assert f1 == pytest.approx(0.19875, abs=1e-3) and f1 - 0.165 == pytest.approx(0.034, abs=1e-3)       # MODEL: posts' front face; the base front is at x = 0.165
    assert b1 - f1 == pytest.approx(0.341 + 0.0875, abs=2e-3) and f2 - b2 == pytest.approx(b1 - f1, abs=1e-9)
    assert BS.place_pose_xy(w) == pytest.approx(np.array(w.obj_xy) + np.array(TK.task("box_shelf").goal_dxy), abs=1e-6)


def test_the_goal_shelf_follows_its_drawn_yaw():
    w = dataclasses.replace(behind_world("box_shelf", 0, nominal=True)[1], c2_yaw=0.08, c2_dxy=(0.05, -0.03))
    m, d = _compiled(w)
    R = d.geom_xmat[m.geom("counter2").id].reshape(3, 3)
    assert np.arctan2(R[1, 0], R[0, 0]) % np.pi == pytest.approx(0.08, abs=1e-9)
    t = BS.support_tops_behind(w)["counter2"]
    assert t["yaw"] == pytest.approx(0.08) and np.allclose(t["centre"], d.geom_xpos[m.geom("counter2").id][:2], atol=1e-9)
    assert t["top"] == pytest.approx(w.counter_top)


def test_a_resized_board_is_refused():
    w = behind_world("box_shelf", 0, nominal=True)[1]
    with pytest.raises(ValueError, match="top half sizes"):
        BS.build_spec(dataclasses.replace(w, counter_half=(0.2, 0.8, 0.0184)), **BS.build_kw("box_shelf"))


def test_the_box_rests_on_board_2_with_tabs_at_grasp_z():
    w = behind_world("box_shelf", 0, nominal=True)[1]
    m, d = _compiled(w)
    z0 = float(d.body("obj").xpos[2])
    assert float(d.site("obj_grasp_left").xpos[2]) - z0 == pytest.approx(0.10)
    assert np.allclose(w.obj_xy, w.counter_centre[:2])                                                   # the box starts at the middle of board 2's depth
    board3 = m.geom("counter_part3")
    assert w.counter_top + w.box_outer[2] + 0.1 < d.geom_xpos[board3.id][2] - board3.size[2]              # 0.172 m of free space above the box
    obj = m.body("obj").id
    worst = 0.0
    for _ in range(500):
        mujoco.mj_step(m, d)
        for i in range(d.ncon):
            c = d.contact[i]
            if obj in (m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]):
                worst = min(worst, float(c.dist))
    assert float(d.body("obj").xpos[2]) == pytest.approx(w.counter_top, abs=2e-3)
    assert np.allclose(d.body("obj").xpos[:2], w.obj_xy, atol=2e-3)
    assert worst > -1e-3                                                                                 # no penetration deeper than 1 mm while it settles and rests
    cs = {m.geom(g).name for i in range(d.ncon) for g in (d.contact[i].geom1, d.contact[i].geom2) if m.geom_bodyid[g] != obj and obj in (m.geom_bodyid[d.contact[i].geom1], m.geom_bodyid[d.contact[i].geom2])}
    assert cs - {"contents_geom"} == {"counter"}                                                         # it touches board 2 only (the hidden block inside is part of the scene)


@pytest.mark.parametrize("wi", range(12))
def test_the_drawn_box_start_stays_on_board_2_and_clear_of_the_board_above(wi):
    w = behind_world("box_shelf", wi)[1]
    c = np.asarray(_kw()["counter_centre"][:2])
    dx, dy = np.asarray(w.obj_xy) - c
    assert abs(dx) <= 0.02 + 1e-9 and abs(dy) <= 0.05 + 1e-9 and abs(w.obj_yaw) <= np.deg2rad(10) + 1e-9
    ex = abs(np.cos(w.obj_yaw)) * w.box_outer[0] / 2 + abs(np.sin(w.obj_yaw)) * w.box_outer[1] / 2          # the box footprint's half extent along x
    assert abs(dx) + ex <= w.counter_half[0] + 1e-9                                                          # the footprint stays on the board
    assert abs(w.c2_dxy[0]) <= 0.1 + 1e-9 and abs(w.c2_dxy[1]) <= 0.1 + 1e-9 and abs(w.c2_yaw) <= np.deg2rad(5) + 1e-9
    for k in (0, 1):
        assert abs(w.contents_xy[k]) + w.contents_half[k] <= w.box_outer[k] / 2 - w.wall_t + 1e-9


def test_box_shelf_has_its_own_seed_and_no_borrowed_calibration():
    ids = TK.seed_ids()
    assert ids["box_shelf"] == 11 and len(set(ids.values())) == len(ids)
    from world_model.v2.backends.carry import probe as PR
    import json
    cal = json.loads(open(PR.default_calib("claw_guard")).read())
    assert "box_shelf" not in json.dumps(cal)                                      # the calibration is keyed by task; box_shelf is not mapped onto box_stand


GOLDEN_STAND = {
    "0n": [
        ["counter", 0.1757467, 0.508151, 0.0477844, 0.4, -0.22, 0.672888, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        ["counter_part0", 0.010450123, 0.020717273, 0.355992407, 0.565000007, -0.703634412, 0.363145281, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        ["counter_part1", 0.010450123, 0.020717273, 0.355992407, 0.234999993, -0.703634293, 0.363145281, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        ["counter_part2", 0.010450123, 0.020717273, 0.355992407, 0.235000038, 0.264365612, 0.363145281, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        ["counter_part3", 0.010450123, 0.020717273, 0.355992407, 0.564000005, 0.264365642, 0.363145281, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        ["counter_part4", 0.175746664, 0.508150995, 0.027611922, 0.4, -0.22, 0.213288028, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        ["counter2", 0.1757467, 0.508151, 0.0477844, -1.4, -0.1991, 0.672888, -1.0, -0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0],
        ["counter2_part0", 0.010450123, 0.020717273, 0.355992407, -1.565000007, 0.284534412, 0.363145281, -1.0, -0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0],
        ["counter2_part1", 0.010450123, 0.020717273, 0.355992407, -1.234999993, 0.284534293, 0.363145281, -1.0, -0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0],
        ["counter2_part2", 0.010450123, 0.020717273, 0.355992407, -1.235000038, -0.683465612, 0.363145281, -1.0, -0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0],
        ["counter2_part3", 0.010450123, 0.020717273, 0.355992407, -1.564000005, -0.683465642, 0.363145281, -1.0, -0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0],
        ["counter2_part4", 0.175746664, 0.508150995, 0.027611922, -1.4, -0.1991, 0.213288028, -1.0, -0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0],
    ],
    "7d": [
        ["counter", 0.1757467, 0.508151, 0.0477844, 0.4, -0.22, 0.672888, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        ["counter_part0", 0.010450123, 0.020717273, 0.355992407, 0.565000007, -0.703634412, 0.363145281, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        ["counter_part1", 0.010450123, 0.020717273, 0.355992407, 0.234999993, -0.703634293, 0.363145281, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        ["counter_part2", 0.010450123, 0.020717273, 0.355992407, 0.235000038, 0.264365612, 0.363145281, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        ["counter_part3", 0.010450123, 0.020717273, 0.355992407, 0.564000005, 0.264365642, 0.363145281, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        ["counter_part4", 0.175746664, 0.508150995, 0.027611922, 0.4, -0.22, 0.213288028, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        ["counter2", 0.1757467, 0.508151, 0.0477844, -1.481196327, -0.110618849, 0.672888, -0.999854309, -0.017069314, 0.0, 0.017069314, -0.999854309, 0.0, 0.0, 0.0, 1.0],
        ["counter2_part0", 0.010450123, 0.020717273, 0.355992407, -1.637916987, 0.375761539, 0.363145281, -0.999854309, -0.017069314, 0.0, 0.017069314, -0.999854309, 0.0, 0.0, 0.0, 1.0],
        ["counter2_part1", 0.010450123, 0.020717273, 0.355992407, -1.307965054, 0.370128546, 0.363145281, -0.999854309, -0.017069314, 0.0, 0.017069314, -0.999854309, 0.0, 0.0, 0.0, 1.0],
        ["counter2_part2", 0.010450123, 0.020717273, 0.355992407, -1.324488193, -0.59773033, 0.363145281, -0.999854309, -0.017069314, 0.0, 0.017069314, -0.999854309, 0.0, 0.0, 0.0, 1.0],
        ["counter2_part3", 0.010450123, 0.020717273, 0.355992407, -1.653440228, -0.592114556, 0.363145281, -0.999854309, -0.017069314, 0.0, 0.017069314, -0.999854309, 0.0, 0.0, 0.0, 1.0],
        ["counter2_part4", 0.175746664, 0.508150995, 0.027611922, -1.481196327, -0.110618849, 0.213288028, -0.999854309, -0.017069314, 0.0, 0.017069314, -0.999854309, 0.0, 0.0, 0.0, 1.0],
    ],
}


def test_the_box_stand_scene_is_unchanged_by_the_support_selector():
    """geom names, sizes, positions and orientations of the counter / counter2 geoms of box_stand's compiled scene, nominal world 0 and drawn world 7, as built by the code
    before the selector existed (commit 0f6dcf13)."""
    for key, (wi, nom) in {"0n": (0, True), "7d": (7, False)}.items():
        w = behind_world("box_stand", wi, nominal=nom)[1]
        m = BS.build_spec(w, **BS.build_kw("box_stand")).compile()
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        rows = [[m.geom(g).name] + [round(float(v), 9) for v in list(m.geom_size[g]) + list(d.geom_xpos[g]) + list(d.geom_xmat[g])] for g in range(m.ngeom) if (m.geom(g).name or "").startswith("counter")]
        assert len(rows) == len(GOLDEN_STAND[key]) == 12
        for r, g in zip(rows, GOLDEN_STAND[key]):
            assert r[0] == g[0] and np.allclose(r[1:], g[1:], atol=1e-8), (key, r[0])
