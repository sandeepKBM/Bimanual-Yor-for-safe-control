"""tests/fast/test_hpp_scene_kinds.py -- the HPP scene / problem export of the carried-object kinds (tray with mugs, pot) and of fixed-base tasks.  No HPP env, no server.

  shapes    hpp_scene.geom_bbox: box, sphere, cylinder (bounding square), capsule, ellipsoid, mesh (vertex box) in the geom frame; a type it cannot bound raises by name
  env       every collidable static geom of the task scenes (tray0, pot; the swerve task's scene) is an obstacle link of env.urdf (none dropped); a synthetic scene with a
            cylinder, a sphere and a mesh holds one box link each that contains the shape
  carried   hpp_scene.carried_parts: box = its boxes (no contents); tray = its boxes + one rigid box per mug at its start pose; pot = one bounding-square box + the two
            handles + the lid box (they contain every geom they stand for); the tab / handle geoms are named per side
  problem   build_problem of the fixed-base tasks (tray0, pot; truth backend, grasp mode): fixed_base, base locked at the start pose in the goal and the grasp block, no
            base region / guesses, the goal pose = start + goal_dxy on the goal support, the handles, the carried object's collision, one contact surface per support, a
            margin of the MEASURED arm-track card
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

FIXED = ("tray0", "pot")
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
    if task == "tray0":                                            # a tray world WITH mugs: the carried-parts code keeps them (task tray0 = the tray scene)
        from world_model.v2.backends.scenes import contents as SC
        return SC.TrayWorld(n_cups=2)
    return behind_world(task, 0)[1]


def _static_names(m):
    return [HS._geom_name(m, g) for g in range(m.ngeom) if m.body_rootid[m.geom_bodyid[g]] == 0 and (m.geom_contype[g] or m.geom_conaffinity[g])]


@pytest.mark.parametrize("task", ["tray0", "pot"])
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
    w = _world("tray0")
    assert "counter2" not in _static_names(HS.fixed_scene(w, "tray0"))
    assert "counter2" in _static_names(BSW._episode(_world("box_stand")).m)


# ---------------------------------------------------------------------------------------------------------------------------- carried object
def _parts(task):
    m = HS.fixed_scene(_world(task), task)
    return m, HS.carried_parts(m)


def test_tray_parts_hold_the_mugs_rigidly():
    m, parts = _parts("tray0")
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
    assert td.goal_support == td.start_support and abs(dz) < 1e-9                           # the counter is start and goal support
    assert P["goal"]["goal_xy"] == pytest.approx(gp[:2])


@pytest.mark.parametrize("task", FIXED)
def test_fixed_problem_files(built, task):
    w, P, d = built[task]
    n_geom = len(P["pairs"]["crate_geoms"])
    assert n_geom == {"tray0": 7 + 2, "pot": 4}[task]                             # tray: base plate, 4 rims, 2 tabs + 2 mugs; pot: box, 2 handles, lid
    crate = pathlib.Path(P["files"]["crate_urdf"]).read_text()
    assert crate.count("<collision>") == n_geom
    assert set(P["grasp"]["tabs"]) == {"left", "right"} and set(P["grasp"]["tabs"].values()) <= set(P["pairs"]["crate_geoms"])
    srdf = pathlib.Path(P["files"]["crate_srdf"]).read_text()
    assert re.findall(r'handle name="(\w+)"', srdf) == ["tab_left", "tab_right"]
    env = pathlib.Path(P["files"]["env_still_urdf"]).read_text()
    for n in _static_names(HS.fixed_scene(w, task)):
        assert f'<link name="{n}"' in env, n
    cont = pathlib.Path(P["files"]["env_still_srdf"]).read_text().count("<contact ")
    assert cont == 1                                                                         # tray / pot: the counter is start and goal support
    sup = P["envs"]["still"]["supports"]
    assert (sup["start"]["geom"], sup["goal"]["geom"]) == ("counter", "counter")


@pytest.mark.parametrize("task", FIXED)
def test_welded_problem_of_the_nominal_world(tmp_path, task):
    """the tasks that start welded (TaskDef.grasp False): no grasp block, the robot starts at the sim's hold pose, the handles are the claw frames at it, the base is locked."""
    w = behind_world(task, 0, nominal=True)[1] if task != "tray0" else _world(task)       # tray0 has no seed of its own (no world draws)
    pj = HPR.build_problem(tmp_path, w, BSW, cmd=None, task=task)
    P = json.loads(pathlib.Path(pj).read_text())
    assert "mode" not in P and "grasp" not in P and P["fixed_base"] is True and P["base_solve"] == "locked"
    assert P["goal"]["base_pose"] == P["start_base_pose"] and P["goal"]["base_region"] is None
    hq = BSW.hold_q(w)
    for s in HE.SIDES:
        assert [P["q_robot"][i] for i in P["mapping"][s]] == pytest.approx(list(hq[s]))
    srdf = pathlib.Path(P["files"]["crate_srdf"]).read_text()
    assert re.findall(r'handle name="(\w+)"', srdf) == ["tab_left", "tab_right"]


# ---------------------------------------------------------------------------------------------------------------------------- the drift (sideways) grow of a base-drive env (USER 2026-12-15)
def _boxes_of_urdf(path):
    """{link: (full extents, swept radius or None)} of the box links of an exported env.urdf."""
    txt = pathlib.Path(path).read_text()
    out = {}
    for blk in txt.split("<link name=")[1:]:
        nm = blk.split('"')[1]
        m_ = re.search(r'<box size="([^"]+)"', blk.split("</link>")[0])
        if m_:
            out[nm] = np.array([float(v) for v in m_.group(1).split()])
    return out


@pytest.mark.parametrize("mode", ["swept", "exact"])
def test_hgrow_grows_a_vertical_box_in_x_and_y_only_and_a_tilted_box_on_every_axis(tmp_path, mode):
    spec = mujoco.MjSpec()
    W = spec.worldbody
    W.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05])
    W.add_geom(name="up", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.1, 0.2, 0.3], pos=[1, 0, 0.3], euler=[0, 0, 40])        # turned about z only
    W.add_geom(name="tilt", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.1, 0.2, 0.3], pos=[-1, 0, 0.5], euler=[0, 25, 0])
    m = spec.compile()
    e, g = 0.05, 0.02
    hxy, hz = HS.drift_grow_extents(e, g)
    assert hxy == e and e * HS.H_FLOOR_M <= hz < 0.02                                # hz >= e h_floor, a few mm
    base = _boxes_of_urdf(HS._export_env(tmp_path / "a", m, g, contact_geoms=["up"], grow_mode=mode, hgrow_m=0.0)[0])
    hor = _boxes_of_urdf(HS._export_env(tmp_path / "b", m, g, contact_geoms=["up"], grow_mode=mode, hgrow_m=e, hgrow_mode="horizontal")[0])
    iso = _boxes_of_urdf(HS._export_env(tmp_path / "c", m, g, contact_geoms=["up"], grow_mode=mode, hgrow_m=e, hgrow_mode="isotropic")[0])
    if mode == "swept":
        assert np.allclose(hor["up"] - base["up"], [2 * hxy, 2 * hxy, 2 * hz]) and np.allclose(iso["up"] - base["up"], 2 * e)
        assert np.allclose(hor["tilt"] - base["tilt"], 2 * e)                       # a tilted box: isotropic whatever the mode
    else:
        assert all(np.allclose(hor[k] - base[k], [2 * hxy, 2 * hxy, 2 * hz]) for k in ("up", "up__sy", "up__sz"))          # every slab of the exact sum is the grown box's
    assert "up__real" in hor and np.allclose(hor["up__real"], base["up__real"])    # the real contact box is never grown
    assert "floor" in hor and np.allclose(hor["floor"], base["floor"])             # the floor is not grown by a horizontal shift
    assert HS.H_FLOOR_M == HP_H_FLOOR()


def HP_H_FLOOR():
    from world_model.v2.planners import hpp_plan as HP
    return HP.H_FLOOR


def _dist_box(p, half):
    return float(np.linalg.norm(np.maximum(np.abs(p) - half, 0.0)))


def test_the_sideways_grow_makes_the_tube_row_hold_at_every_admitted_point():
    """MODEL (hpp_scene.drift_grow_extents, docstring of _export_env): over random boxes (about z) and random points outside the grown set (+) ball(g), (a) every horizontal shift |d| <= e keeps the point >= g from the REAL box, and
    (b) the tube's row x = d - g >= e max(|n_h|, h_floor) holds with the better of the witness normal and the vertical gap (base_sweep vertical_ref).  Sampled (n stated by the loop).  The plain grow (e, e, 0) with the witness
    normal alone violates (b): shown, so the extra delta and the vertical direction are needed, not decoration."""
    rng = np.random.default_rng(5)
    e, g, H = 0.0467, 0.02045, HS.H_FLOOR_M
    hxy, hz = HS.drift_grow_extents(e, g)
    worst, n_ok, bad_plain = 1e9, 0, 0
    for _ in range(300):
        half = rng.uniform(0.05, 0.4, 3)
        yaw = rng.uniform(0, np.pi)
        c, s = np.cos(yaw), np.sin(yaw)
        R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        for _ in range(80):
            pl = rng.uniform(-1, 1, 3) * (half + 0.2)
            d = _dist_box(pl, half)
            if d < 1e-6:
                continue
            nz = (pl - np.clip(pl, -half, half)) / d
            h = float(np.linalg.norm((R @ nz)[:2]))
            gz = abs(pl[2]) - half[2]
            rw = (d - g) / max(h, H)
            if _dist_box(pl, half + np.array([e, e, 0.0])) >= g and rw < e - 1e-12 and not (gz > g and (gz - g) / H >= e):
                bad_plain += 1                                                   # the plain (e, e, 0) grow: the row fails at this admitted point
            if _dist_box(pl, half + np.array([hxy, hxy, hz])) < g:
                continue
            n_ok += 1
            for a in np.linspace(0, 2 * np.pi, 16, endpoint=False):             # (a) every horizontal shift of norm e
                sh = R.T @ (e * np.array([np.cos(a), np.sin(a), 0.0]))
                assert _dist_box(pl + sh, half) >= g - 1e-9
            r = max(rw, (gz - g) / H if gz > 0 else -1e9)                        # (b) the tube radius with both directions
            worst = min(worst, r - e)
    assert n_ok > 2000 and worst >= -1e-9 and bad_plain > 0, (n_ok, worst, bad_plain)


def test_crate_extra_links_are_the_load_margin_copies_of_every_obstacle_and_the_robot_pairs_keep_g(tmp_path):
    """round 9: crate_extra_m adds '<B>__cx' (same box, grown like B at g + lm, swept radius g + lm) for every non-floor obstacle; the plain links keep radius g; the floor gets none."""
    spec = mujoco.MjSpec()
    W = spec.worldbody
    W.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05])
    W.add_geom(name="up", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.1, 0.2, 0.3], pos=[1, 0, 0.3], euler=[0, 0, 40])
    W.add_geom(name="tilt", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.1, 0.2, 0.3], pos=[-1, 0, 0.5], euler=[0, 25, 0])
    m = spec.compile()
    e, g, lm = 0.05, 0.02, 0.009
    path, info = HS._export_env(tmp_path / "a", m, g, contact_geoms=["up"], grow_mode="swept", hgrow_m=e, hgrow_mode="horizontal", crate_extra_m=lm)
    assert sorted(info["crate_only"]) == ["tilt__cx", "up__cx"] and "floor__cx" not in _boxes_of_urdf(path)
    sw = info["swept"]
    assert sw["up"] == pytest.approx(g) and sw["up__cx"] == pytest.approx(g + lm) and sw["tilt__cx"] == pytest.approx(g + lm)
    bx = _boxes_of_urdf(path)
    hxy, hz = HS.drift_grow_extents(e, g + lm)
    hxy0, hz0 = HS.drift_grow_extents(e, g)
    real = _boxes_of_urdf(HS._export_env(tmp_path / "b", m, g, contact_geoms=["up"], grow_mode="swept", hgrow_m=0.0)[0])
    assert np.allclose(bx["up"] - real["up"], [2 * hxy0, 2 * hxy0, 2 * hz0]) and np.allclose(bx["up__cx"] - real["up"], [2 * hxy, 2 * hxy, 2 * hz])
    assert np.allclose(bx["tilt__cx"] - real["tilt"], 2 * e)
    with pytest.raises(ValueError):
        HS._export_env(tmp_path / "c", m, g, grow_mode="exact", crate_extra_m=lm)


def test_pair_class_terms_are_the_terms_the_tube_subtracts_per_class(monkeypatch):
    """one source per pair class: robot vs scene = CLEARANCE_MIN + e_arm (travel for P2, hold for G0); crate vs scene = + load_margin.  The tube's x for the same pair (hpp_plan.attach_tube with the sweep's load_margin on the crate pair)
    is d - lm - CLEARANCE_MIN - e_arm_k: at d = the HPP term the row is exactly zero for both classes."""
    from world_model.v2.backends import hpp_problem as HPR
    from world_model.v2.backends import tube_clearance as TCL
    from world_model.v2.planners import hpp_plan as HP

    class BE:
        CLEARANCE_MIN = 0.005
    monkeypatch.setattr(TCL, "arm_deviation", lambda card_path=None: (0.01545, "travel"))
    monkeypatch.setattr(TCL, "arm_hold", lambda part, card_path=None: (0.00154, "hold"))
    lm = 0.0089
    for part, e_arm in (("P2", 0.01545), ("G0", 0.00154)):
        t = HPR.pair_class_terms(BE(), part, lm)
        assert t["robot"] == pytest.approx(0.005 + e_arm) and t["crate"] == pytest.approx(0.005 + e_arm + lm)
        x_robot = HP.tube_radius(t["robot"], e_arm, 0.005) if hasattr(HP, "tube_radius") else None
        assert x_robot is None or float(np.asarray(x_robot)) == pytest.approx(0.0, abs=1e-12)
        x_crate = HP.tube_radius(t["crate"] - lm, e_arm, 0.005)                      # the sweep subtracted lm from d
        assert float(np.asarray(x_crate)) == pytest.approx(0.0, abs=1e-12)
