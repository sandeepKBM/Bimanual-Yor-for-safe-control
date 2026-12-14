"""tests/fast/test_hpp_scene_kinds.py -- the HPP scene / problem export of every carried-object kind (box, tray with mugs, pot) and of fixed-base tasks.  No HPP env, no server.

  shapes    hpp_scene.geom_bbox: box, sphere, cylinder (bounding square), capsule, ellipsoid, mesh (vertex box) in the geom frame; a type it cannot bound raises by name
  env       every collidable static geom of the task scenes (box, tray2, pot; the swerve tasks' scenes) is an obstacle link of env.urdf (none dropped); a synthetic scene with a
            cylinder, a sphere and a mesh holds one box link each that contains the shape
  carried   hpp_scene.carried_parts: box = its boxes (no contents); tray = its boxes + one rigid box per mug at its start pose; pot = one bounding-square box + the two
            handles + the lid box (they contain every geom they stand for); the tab / handle geoms are named per side
  problem   build_problem of the fixed-base tasks (box, tray2, pot; truth backend, grasp mode): fixed_base, base locked at the start pose in the goal and the grasp block, no
            base region / guesses, the goal pose = start + goal_dxy on the goal support, the handles, the carried object's collision, one contact surface per support, a
            margin of the MEASURED arm-track card; a swerve tray task (tray6_behind, card margin patched to a test value) keeps the base solve
"""
import json
import pathlib
import re

import mujoco
import numpy as np
import pytest

from world_model.v2.backends import base_route as BR
from world_model.v2.backends import base_sweep as BSW
from world_model.v2.backends import hpp_export as HE
from world_model.v2.backends import hpp_problem as HPR
from world_model.v2.backends import hpp_scene as HS
from world_model.v2.core import tasks as TK
from world_model.v2.envs.table_behind.worlds import behind_world
from world_model.v2.robots.nero_arm import travel_pose as AP

FIXED = ("box", "tray2", "pot")
TOL = 1e-9


# ---------------------------------------------------------------------------------------------------------------------------- shapes
def _shape_model():
    """a model with one static geom of each type (and a mesh of a tilted tetrahedron-like point cloud)."""
    spec = mujoco.MjSpec()
    W = spec.worldbody
    W.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05])
    W.add_geom(name="s_box", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.1, 0.2, 0.3], pos=[1, 0, 0.3])
    W.add_geom(name="s_cyl", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.1, 0.25, 0], pos=[0, 1, 0.3], euler=[0, 0, 30])
    W.add_geom(name="s_sph", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.15, 0, 0], pos=[0, -1, 0.3])
    W.add_geom(name="s_cap", type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[0.05, 0.2, 0], pos=[-1, 0, 0.3])
    W.add_geom(name="s_ell", type=mujoco.mjtGeom.mjGEOM_ELLIPSOID, size=[0.1, 0.2, 0.3], pos=[2, 0, 0.3])
    V = np.array([[0, 0, 0], [0.3, 0, 0], [0, 0.2, 0], [0, 0, 0.1], [0.1, 0.1, 0.1]], float)
    spec.add_mesh(name="m", uservert=V.flatten().tolist())
    W.add_geom(name="s_mesh", type=mujoco.mjtGeom.mjGEOM_MESH, meshname="m", pos=[0, 2, 0.3])
    return spec.compile(), V


def test_geom_bbox_types():
    m, V = _shape_model()
    g = lambda n: m.geom(n).id
    c, h = HS.geom_bbox(m, g("s_box"))
    assert np.allclose(h, [0.1, 0.2, 0.3]) and not c.any()
    c, h = HS.geom_bbox(m, g("s_cyl"))
    assert np.allclose(h, [0.1, 0.1, 0.25])                                   # the bounding square (USER 2026-12-06)
    assert np.allclose(HS.geom_bbox(m, g("s_sph"))[1], 0.15)
    assert np.allclose(HS.geom_bbox(m, g("s_cap"))[1], [0.05, 0.05, 0.25])
    assert np.allclose(HS.geom_bbox(m, g("s_ell"))[1], [0.1, 0.2, 0.3])
    c, h = HS.geom_bbox(m, g("s_mesh"))
    lo, hi = c - h, c + h
    mv = m.mesh_vert[m.mesh_vertadr[0]:m.mesh_vertadr[0] + m.mesh_vertnum[0]]
    assert np.all(mv >= lo - TOL) and np.all(mv <= hi + TOL) and np.allclose(lo, mv.min(0)) and np.allclose(hi, mv.max(0))


def test_geom_bbox_unbounded_type_raises_by_name():
    m, _ = _shape_model()
    m.geom_type[m.geom("s_box").id] = mujoco.mjtGeom.mjGEOM_HFIELD
    with pytest.raises(NotImplementedError, match="s_box"):
        HS.geom_bbox(m, m.geom("s_box").id)
    with pytest.raises(NotImplementedError, match="s_box"):
        HS.env_boxes(m, 0.0)


@pytest.mark.parametrize("mode", ["exact", "swept", "inflate"])
def test_env_boxes_hold_every_static_shape(tmp_path, mode):
    m, _ = _shape_model()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    bx = HS.env_boxes(m, 0.0)
    names = [b["name"] for b in bx]
    assert names == ["floor", "s_box", "s_cyl", "s_sph", "s_cap", "s_ell", "s_mesh"]
    for b in bx[1:]:
        g = m.geom(b["name"]).id
        # every corner of the geom's own bounding box lies inside the exported box
        c, h = HS.geom_bbox(m, g)
        Tg = HE._T(d.geom_xpos[g], d.geom_xmat[g].reshape(3, 3))
        Ti = HE._Tinv(b["T"])
        for s in np.ndindex(2, 2, 2):
            p = Ti[:3, :3] @ (Tg[:3, :3] @ (c + h * (2 * np.array(s) - 1)) + Tg[:3, 3]) + Ti[:3, 3]
            assert np.all(np.abs(p) <= b["real_half"] + 1e-9)
    # a cylinder rotated by 30 deg: the box keeps the geom orientation (half = r, r, half length)
    cyl = next(b for b in bx if b["name"] == "s_cyl")
    assert np.allclose(cyl["real_half"], [0.1, 0.1, 0.25])
    u = HS.export_env(tmp_path, m, 0.01, contact_geoms=["s_box"], grow_mode=mode)
    txt = pathlib.Path(u).read_text()
    for n in names:
        assert f'<link name="{n}">' in txt, (mode, n)


# ---------------------------------------------------------------------------------------------------------------------------- task scenes
def _world(task):
    return behind_world(task, 0)[1]


def _static_names(m):
    return [HS._geom_name(m, g) for g in range(m.ngeom) if m.body_rootid[m.geom_bodyid[g]] == 0 and (m.geom_contype[g] or m.geom_conaffinity[g])]


@pytest.mark.parametrize("task", ["box", "tray2", "pot", "tray6_behind"])
def test_every_static_geom_is_an_obstacle(tmp_path, task):
    w = _world(task)
    m = HS.fixed_scene(w, task) if not TK.task(task).base else BSW._episode(w).m
    u = HS.export_env(tmp_path, m, 0.005, grow_mode="swept", task=task)
    txt = pathlib.Path(u).read_text()
    names = _static_names(m)
    assert {"floor", "counter", "pan_table_top"} <= set(names)
    for n in names:
        assert f'<link name="{n}">' in txt, n


def test_fixed_scene_has_no_second_table():
    w = _world("tray2")
    assert "counter2" not in _static_names(HS.fixed_scene(w, "tray2"))
    assert "counter2" in _static_names(BSW._episode(_world("tray6_behind")).m)
    assert "shelf" in _static_names(HS.fixed_scene(_world("box"), "box"))


# ---------------------------------------------------------------------------------------------------------------------------- carried object
def _parts(task):
    m = HS.fixed_scene(_world(task), task)
    return m, HS.carried_parts(m)


def test_box_parts_are_the_crate_boxes_without_contents():
    m, parts = _parts("box")
    assert [p["name"] for p in parts] == ["box_floor", "box_lid", "box_wall_e", "box_wall_w", "box_wall_n", "box_wall_s", "tab_left", "tab_right"]
    assert [p["role"] for p in parts].count("tab") == 2 and parts[0]["role"] == "floor"
    assert HS.has_tabs(m)


def test_tray_parts_hold_the_mugs_rigidly():
    m, parts = _parts("tray2")
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    T_obj = HS.obj_pose(m)
    mugs = [p for p in parts if p["role"] == "mug"]
    assert [p["name"] for p in mugs] == ["cup0_col", "cup1_col"]
    assert [p["name"] for p in parts][:2] == ["tray_base", "tray_rim_n"] and sum(p["role"] == "tab" for p in parts) == 2
    for p in mugs:
        g = m.geom(p["name"]).id
        r, hh = m.geom_size[g][:2]
        assert np.allclose(p["half"], [r, r, hh], atol=1e-9)                                  # the bounding box of the cylinder (its own axes)
        world_c = T_obj[:3, :3] @ p["T"][:3, 3] + T_obj[:3, 3]
        assert np.allclose(world_c, d.geom_xpos[g], atol=1e-9)                                # at the mug's start pose, rigid on the tray
    assert next(p for p in parts if p["role"] == "floor")["name"] == "tray_base"


def test_pot_parts_are_the_bounding_square_handles_and_lid():
    m, parts = _parts("pot")
    assert [p["name"] for p in parts] == ["pot_box", "pan_handle", "pan_handle2", "lid_box"]
    assert [p["role"] for p in parts] == ["floor", "tab", "tab", "lid"]
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    T_obj = HS.obj_pose(m)
    Ti = HE._Tinv(T_obj)
    box, lid = parts[0], parts[3]
    assert abs(box["half"][0] - box["half"][1]) < 1e-9                                      # a square footprint
    assert np.allclose(box["T"][:3, :3], np.eye(3))
    for gname, bp in (("pan", box), ("lid", lid)):
        for g in range(m.ngeom):
            n = HS._geom_name(m, g)
            if not (HS._collidable(m, g) and n and (n.startswith("pan_") and not n.startswith("pan_handle") if gname == "pan" else n.startswith("lid_"))):
                continue
            if n == "pan_table_top":
                continue
            c, h = HS.geom_bbox(m, g)
            Tg = Ti @ HE._T(d.geom_xpos[g], d.geom_xmat[g].reshape(3, 3))
            for s in np.ndindex(2, 2, 2):
                p = Tg[:3, :3] @ (c + h * (2 * np.array(s) - 1)) + Tg[:3, 3] - bp["T"][:3, 3]
                assert np.all(np.abs(p) <= bp["half"] + 1e-9), (n, gname)
    assert not HS.has_tabs(m)
    assert box["T"][2, 3] - box["half"][2] == pytest.approx(0.0, abs=1e-9)                  # the pot box stands on the support (bottom at the obj origin)


@pytest.mark.parametrize("task", FIXED)
def test_export_crate_names_the_two_grasp_geoms(tmp_path, task):
    m = HS.fixed_scene(_world(task), task)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    handles = HS.tab_handles(m) if HS.has_tabs(m) else {f"tab_{s}": np.eye(4) for s in HE.SIDES}
    cr = HS.export_crate(tmp_path, m, d, None, handles=handles)
    names = cr["geoms"]
    left, right = cr["tab_geoms"]["left"], cr["tab_geoms"]["right"]
    assert left in names and right in names and left != right
    assert HS.carried_parts(m)[names.index(left)]["T"][1, 3] > 0 > HS.carried_parts(m)[names.index(right)]["T"][1, 3]       # left = the +y side
    urdf = (tmp_path / "crate.urdf").read_text()
    assert urdf.count("<collision>") == len(names)
    srdf = (tmp_path / "crate.srdf").read_text()
    assert 'handle name="tab_left"' in srdf and 'handle name="tab_right"' in srdf and srdf.count("<contact ") == 1


# ---------------------------------------------------------------------------------------------------------------------------- the problem
@pytest.fixture(scope="module")
def built(tmp_path_factory):
    out = {}
    for t in FIXED:
        w = _world(t)
        pj = HPR.build_problem(tmp_path_factory.mktemp(t), w, BSW, cmd=None, grasp=True, start_arms=AP.TUCKED_Q, task=t)
        out[t] = (w, json.loads(pathlib.Path(pj).read_text()), pathlib.Path(pj).parent)
    return out


@pytest.mark.parametrize("task", FIXED)
def test_fixed_problem_locks_the_base(built, task):
    _, P, _ = built[task]
    assert P["fixed_base"] is True and P["base_solve"] == "locked" and P["base_cmd"] is None and P["box"] is None
    sb = P["start_base_pose"]
    assert P["goal"]["base_pose"] == sb and P["goal"]["base_region"] is None
    assert abs(P["goal"]["heading"] - sb[2]) < TOL
    assert "base_guesses" not in P["goal"] and "base_guesses" not in P["grasp"] and P["grasp"]["base_region"] is None and P["grasp"]["hold_seeds"] == []
    assert P["q_robot"][:4] == pytest.approx([sb[0], sb[1], np.cos(sb[2]), np.sin(sb[2])])
    assert P["mode"] == "grasp" and P["lift_idx"] == [P["mapping"]["lift"], P["mapping"]["lift_2"]]
    assert "fixed_base" in P["assumptions"] and "m_move_fixed" in P["assumptions"]


@pytest.mark.parametrize("task", FIXED)
def test_fixed_problem_margin_is_the_arm_track_card(built, task):
    from world_model.v2.robots.nero_arm import arm_track_card as ATC
    _, P, _ = built[task]
    card, why = ATC.load()
    assert card is not None, why
    m = ATC.margins(card)["travel"]
    assert P["margins"]["still"] == pytest.approx(0.005)
    assert P["margins"]["move"] == pytest.approx(0.005 + m)
    assert P["margins"]["tags"]["card_margin_m"] == pytest.approx(m) and "arm-track" in P["margins"]["tags"]["m_move"]


@pytest.mark.parametrize("task", FIXED)
def test_fixed_problem_goal_is_start_plus_goal_dxy(built, task):
    w, P, _ = built[task]
    td = TK.task(task)
    cp, gp = P["crate_pose"], P["goal_crate_pose"]
    assert gp[0] - cp[0] == pytest.approx(td.goal_dxy[0], abs=1e-9) and gp[1] - cp[1] == pytest.approx(td.goal_dxy[1], abs=1e-9)
    assert gp[3:] == pytest.approx(cp[3:])                                                  # the start orientation
    dz = gp[2] - cp[2]
    if td.goal_support == td.start_support:
        assert abs(dz) < 1e-9
    else:
        assert dz > 0.05                                                                    # the wall shelf is above the counter
    assert P["goal"]["goal_xy"] == pytest.approx(gp[:2])


@pytest.mark.parametrize("task", FIXED)
def test_fixed_problem_files(built, task):
    w, P, d = built[task]
    n_geom = len(P["pairs"]["crate_geoms"])
    assert n_geom == {"box": 8, "tray2": 7 + 2, "pot": 4}[task]                             # tray: base plate, 4 rims, 2 tabs + 2 mugs; pot: box, 2 handles, lid
    crate = pathlib.Path(P["files"]["crate_urdf"]).read_text()
    assert crate.count("<collision>") == n_geom
    assert set(P["grasp"]["tabs"]) == {"left", "right"} and set(P["grasp"]["tabs"].values()) <= set(P["pairs"]["crate_geoms"])
    srdf = pathlib.Path(P["files"]["crate_srdf"]).read_text()
    assert re.findall(r'handle name="(\w+)"', srdf) == ["tab_left", "tab_right"]
    env = pathlib.Path(P["files"]["env_still_urdf"]).read_text()
    for n in _static_names(HS.fixed_scene(w, task)):
        assert f'<link name="{n}"' in env, n
    cont = pathlib.Path(P["files"]["env_still_srdf"]).read_text().count("<contact ")
    assert cont == (2 if task == "box" else 1)                                               # tray / pot: the counter is start and goal support
    sup = P["envs"]["still"]["supports"]
    assert (sup["start"]["geom"], sup["goal"]["geom"]) == (("counter", "shelf") if task == "box" else ("counter", "counter"))


@pytest.mark.parametrize("task", FIXED)
def test_welded_problem_of_the_nominal_world(tmp_path, task):
    """the tasks that start welded (TaskDef.grasp False): no grasp block, the robot starts at the sim's hold pose, the handles are the claw frames at it, the base is locked."""
    w = behind_world(task, 0, nominal=True)[1]
    pj = HPR.build_problem(tmp_path, w, BSW, cmd=None, task=task)
    P = json.loads(pathlib.Path(pj).read_text())
    assert "mode" not in P and "grasp" not in P and P["fixed_base"] is True and P["base_solve"] == "locked"
    assert P["goal"]["base_pose"] == P["start_base_pose"] and P["goal"]["base_region"] is None
    hq = BSW.hold_q(w)
    for s in HE.SIDES:
        assert [P["q_robot"][i] for i in P["mapping"][s]] == pytest.approx(list(hq[s]))
    srdf = pathlib.Path(P["files"]["crate_srdf"]).read_text()
    assert re.findall(r'handle name="(\w+)"', srdf) == ["tab_left", "tab_right"]


def test_swerve_tray_keeps_the_base_solve(tmp_path, monkeypatch):
    """a table-behind tray (swerve base): not fixed, the base guesses stay, the mugs are in the carried collision.  The card margin is patched to a TEST value (the real card has no
    loaded:tray6_behind entry, the build refuses missing_card)."""
    monkeypatch.setattr(BR, "carry_tracking_margin", lambda cmd, task, route, card_path=None: (0.02, "TEST margin (no card)", "test"))
    w = behind_world("tray6_behind", 0)[1]
    pj = HPR.build_problem(tmp_path, w, BSW, cmd=0.25, grasp=True, start_arms=AP.TUCKED_Q, task="tray6_behind")
    P = json.loads(pathlib.Path(pj).read_text())
    assert "fixed_base" not in P and P["base_solve"] == "free" and "base_guesses" in P["goal"] and P["goal"]["base_region"]
    assert len(P["pairs"]["crate_geoms"]) == 7 + 6                                         # tray_base, 4 rims, 2 tabs + 6 mugs
    assert P["goal"]["base_pose"] != P["start_base_pose"]


def test_missing_card_refuses_a_swerve_task_by_name(tmp_path):
    from world_model.v2.core.types import PlanRefused
    w = behind_world("box_behind", 0)[1]
    with pytest.raises(PlanRefused) as e:
        HPR.build_problem(tmp_path, w, BSW, cmd=0.25, grasp=True, start_arms=AP.TUCKED_Q, task="box_behind")
    assert e.value.info["reason"] == "missing_card"
