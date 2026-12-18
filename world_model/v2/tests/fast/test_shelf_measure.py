"""Measuring a shelf (box_shelf): the entity is BOARD 2 (C12 of backends/geom_probe_run.py), the crate's height comes from board 2's top and never from the shelf's top slab or from board 3, the error
tables of the stand are never read for a shelf, the grown scene places the shelf's other boxes from board 2 (the slot between board 2 and board 3 stays open, the posts and boards stay blocked)
and every member world's part lies in its grown box.  No study data; the scene is compiled, no cameras are rendered."""
import math

import mujoco
import numpy as np
import pytest

from world_model.v2.backends import geom_probe_run as GR
from world_model.v2.backends import geom_world as GW
from world_model.v2.backends.scenes import base_scene as BS
from world_model.v2.backends.scenes import molmo_asset as MA
from world_model.v2.core import geometry as G
from world_model.v2.core import results as R
from world_model.v2.envs.table_behind.worlds import behind_world
from world_model.v2.perception.carry import geom_probe as GP
from world_model.v2.runs.carry import geom_loop as GL

TASK = "box_shelf"
SHELF = "Shelving_Unit_215_1"
E_XY, E_TOP, E_YAW = 0.003, 0.002, 0.01              # test values: half-widths of the readings [m, m, rad]
_CACHE = {}


def _scene():
    if "s" not in _CACHE:
        w = behind_world(TASK, 0, nominal=True)[1]
        m = BS.build_spec(w, **BS.build_kw(TASK)).compile()
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        _CACHE["s"] = (w, m, d)
    return _CACHE["s"]


def _gs(shift_goal_yaw=0.05):
    """the set of the nominal scene: board 2 of both shelves (truth numbers, MODEL sizes with half-width 0, as the C12 rule gives them) and the crate."""
    _, m, d = _scene()
    g = G.GeometrySet()

    def add(e, f, v, h):
        g.add_reading(e, f, G.Reading("measure_scene", v, h, "sampled", "test", 10, fold=G.YAW_PERIOD if f == "yaw" else None))
    g.add_entity("crate", "object", ("carried",))
    for f, v in GP.true_box(m, d, "crate").items():
        add("crate", f, v, 0.002)
    for e, role in (("counter", ()), ("counter2", ("goal_support",))):
        g.add_entity(e, "support", role)
        t = GP.true_box(m, d, e)
        for f in ("cx", "cy", "yaw"):
            add(e, f, t[f] + (shift_goal_yaw if (e, f) == ("counter2", "yaw") else 0.0), {"yaw": E_YAW}.get(f, E_XY))
        add(e, "cz", t["cz"], E_TOP)
        add(e, G.TOP, t["cz"] + t["sz"] / 2, E_TOP)
        for f in ("sx", "sy", "sz"):
            add(e, f, t[f], 0.0)
    return g


def test_the_scene_kind_and_the_tables():
    assert GR.scene_kind(TASK) == "shelf" and GR.scene_kind("box_stand") == "stand"
    assert GL.err_table_path("clean", "shelf") == __import__("pathlib").Path(R.GEOM_NOISE_SHELF) / "halfwidth_clean.json"
    assert GL.err_table_path("clean", "stand") != GL.err_table_path("clean", "shelf")
    errs, ns = {"stand:counter": {"cx": 1.0}, "shelf:counter": {"cx": 2.0}}, {"stand:counter": {"cx": 5}, "shelf:counter": {"cx": 7}}
    assert GR.scene_tables(errs, ns, "shelf") == ({"counter": {"cx": 2.0}}, {"counter": {"cx": 7}})      # a stand's entry is never a shelf's


def test_the_board_supports():
    assert GR.shelf_boards("box_stand") == {} and GR.shelf_boards(None) == {} and GR.shelf_boards("tray0") == {}
    b = GR.shelf_boards(TASK)
    assert set(b) == {"counter", "counter2"} and all(v[0] == SHELF and v[1] == pytest.approx(0.4577733) for v in b.values())
    bm = GR.board_model(SHELF, 0.4577733)
    assert bm["half"] == pytest.approx(MA.furniture(SHELF, 0.4577733)[0][1]) and bm["centre_off"] == pytest.approx((0.0, 0.0), abs=1e-4)
    with pytest.raises(ValueError, match="no box|boxes have their top face"):
        GR.board_model(SHELF, 0.1234)


def test_the_truth_of_a_shelf_entity_is_board_2_and_a_stand_stays_one_block():
    w, m, d = _scene()
    t = GP.true_box(m, d, "counter")
    assert t["sz"] == pytest.approx(2 * w.counter_half[2], abs=1e-9) and t["sx"] == pytest.approx(2 * w.counter_half[0], abs=1e-9)
    assert t["cz"] + t["sz"] / 2 == pytest.approx(w.counter_top, abs=1e-9)
    ws = behind_world("box_stand", 0, nominal=True)[1]
    ms = BS.build_spec(ws, **BS.build_kw("box_stand")).compile()
    ds = mujoco.MjData(ms)
    mujoco.mj_forward(ms, ds)
    assert GP.true_box(ms, ds, "counter")["sz"] > 0.3                    # the stand: one solid block, floor to top


def _fake_measure_box(calls, shelf_top, board_top, crate_top):
    """canned fits: the whole shelf sees its top slab, board 2's own points see board 2's top, the crate sees its own top."""
    w, m, d = _scene()
    board_ids = {g for g in range(m.ngeom) if m.geom(g).name in ("counter", "counter2")}

    def f(clouds, ids, support_top_z=None, rng=None, yaw=None):
        ids = set(int(i) for i in ids)
        obs = lambda v: dict(value=v, observed=True, faces_used=["x"])           # noqa: E731
        un = dict(value=float("nan"), observed=False, faces_used=[])
        fl = {k: dict(un) for k in ("cx", "cy", "cz", "sx", "sy", "sz", "yaw", "top_z")}
        if ids & set(range(m.ngeom)) and m.body(m.geom_bodyid[next(iter(ids))]).name == "obj":
            calls.append(support_top_z)
            fl.update(top_z=obs(crate_top), cx=obs(0.4), cy=obs(-0.2), sx=obs(0.18), sy=obs(0.24), yaw=obs(0.0))
            if support_top_z is not None:
                fl.update(sz=obs(crate_top - support_top_z), cz=obs(0.5 * (crate_top + support_top_z)))
        elif ids <= board_ids:
            fl.update(top_z=obs(board_top))
        else:
            fl.update(top_z=obs(shelf_top), cx=obs(0.4125), cy=obs(-0.22), sx=obs(0.525), sy=obs(1.85), yaw=obs(0.0))
        return dict(fields=fl, faces=[], n_points=1000, n_cams=4, fit_ok=True, why="ok")
    return f


def test_the_crate_height_is_taken_from_board_2_not_from_the_shelf_top(monkeypatch):
    """the failure of the live run (w02): sz = crate top - (the shelf's top slab) = -0.61 m.  Now the support height the crate is measured against is board 2's own top."""
    w, m, d = _scene()
    calls = []
    monkeypatch.setattr(GP, "measure_box", _fake_measure_box(calls, shelf_top=1.2926, board_top=0.4649, crate_top=0.6821))
    monkeypatch.setattr(GP, "face_bottom_z", lambda *a, **k: dict(value=1.26, n_points=10))
    monkeypatch.setattr(GP, "top_footprint", lambda *a, **k: None)
    der, _ = GR.measure_scene([], m, ("crate", "counter", "counter2"), scene_entities=GR.SCENE_ENTITIES, boards=GR.shelf_boards(TASK))
    assert calls == [pytest.approx(0.4649)]
    assert der["crate"]["sz"]["value"] == pytest.approx(0.6821 - 0.4649) and der["crate"]["sz"]["value"] > 0.2
    b = der["counter"]
    assert b["top_z"]["value"] == pytest.approx(0.4649) and b["sz"]["value"] == pytest.approx(2 * 0.0184343, abs=1e-5) and b["cz"]["value"] == pytest.approx(0.4649 - 0.0184343, abs=1e-5)
    assert (b["sx"]["value"], b["sy"]["value"]) == pytest.approx((0.273, 1.62), abs=1e-3)                  # board 2's size, not the shelf's outer 0.525 x 1.85
    assert all("C12" in b[f]["how"] for f in ("sx", "sy", "sz", "cz", "top_z")) and (b["cx"]["value"], b["cy"]["value"]) == (0.4125, -0.22)
    stand = GR.measure_scene([], m, ("crate", "counter"), scene_entities=GR.SCENE_ENTITIES)[0]           # without boards: the stand rule, the crate is measured against the top slab
    assert stand["crate"]["sz"]["value"] < 0


def test_a_board_whose_top_is_not_seen_gives_no_cz_and_no_top(monkeypatch):
    w, m, d = _scene()
    f0 = _fake_measure_box([], 1.2926, 0.4649, 0.6821)
    board_ids = {g for g in range(m.ngeom) if m.geom(g).name == "counter"}

    def f(clouds, ids, **kw):
        r = f0(clouds, ids, **kw)
        if set(int(i) for i in ids) == board_ids:
            r["fields"]["top_z"] = dict(value=float("nan"), observed=False, faces_used=[])
        return r
    monkeypatch.setattr(GP, "measure_box", f)
    monkeypatch.setattr(GP, "face_bottom_z", lambda *a, **k: None)
    monkeypatch.setattr(GP, "top_footprint", lambda *a, **k: None)
    der, _ = GR.measure_scene([], m, ("crate", "counter"), scene_entities=GR.SCENE_ENTITIES, boards=GR.shelf_boards(TASK))
    assert "top_z" not in der["counter"] and "cz" not in der["counter"] and "sz" not in der["crate"]       # fail closed: the readings are missing, nothing is invented


# ------------------------------------------------------------------------------------------------------------------------------ the grown scene
def _inside(m, d, p, names=None):
    """the static box geoms of the compiled scene that contain the world point p."""
    out = []
    for g in range(m.ngeom):
        if m.geom_bodyid[g] != 0 or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_BOX or not (m.geom_contype[g] or m.geom_conaffinity[g]):
            continue
        q = d.geom_xmat[g].reshape(3, 3).T @ (np.asarray(p) - d.geom_xpos[g])
        if np.all(np.abs(q) <= m.geom_size[g] + 1e-9):
            out.append(m.geom(g).name)
    return out


def test_the_grown_shelf_is_not_one_block_and_its_slot_is_open():
    gw = GW.GeomWorld(_gs(), TASK)
    pw = GW.point_world(gw)
    assert not pw.support_block and np.allclose(pw.counter_half, MA.furniture(SHELF, pw.support_top)[0][1], atol=1e-4)
    assert GW.uncovered_geoms(gw) == []
    m = GW.compose(gw, strict=True)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    w, m0, d0 = _scene()
    names = {m.geom(g).name for g in range(m.ngeom) if (m.geom(g).name or "").startswith("counter") and not m.geom(g).name.startswith("counter2")}
    assert names == {"counter"} | {f"counter_part{i}" for i in range(8)}                      # the nine boxes of the shelf, none merged
    cx, cy = w.counter_centre[0], w.counter_centre[1]
    top = w.counter_top
    slot = (cx, cy, top + 0.15)                                                                  # above board 2, 0.24 m below board 3's underside: where the crate stands
    assert _inside(m, d, slot) == []
    assert _inside(m, d, (cx, cy, top - 0.02)) == ["counter"]                                    # board 2 itself
    assert _inside(m0, d0, (cx, cy, top + 0.15)) == []
    post = next(g for g in range(m0.ngeom) if m0.geom(g).name == "counter_part0")
    assert "counter_part0" in _inside(m, d, d0.geom_xpos[post])                                  # a post is still blocked
    board3 = next(g for g in range(m0.ngeom) if m0.geom(g).name == "counter_part3")
    assert "counter_part3" in _inside(m, d, d0.geom_xpos[board3])                                # and the board above
    slab = next(g for g in range(m0.ngeom) if m0.geom(g).name == "counter_part1")
    assert "counter_part1" in _inside(m, d, d0.geom_xpos[slab])
    stand = GW.grown_boxes(gw)["counter"]
    assert 2 * stand["half"][2] < 0.06                                                          # board 2's box, not a floor-to-top block


def _corners(centre, half, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    R2 = np.array([[c, -s], [s, c]])
    out = []
    for sx in (-1, 1):
        for sy in (-1, 1):
            for sz in (-1, 1):
                out.append([*(np.array(centre[:2]) + R2 @ (np.array(half[:2]) * (sx, sy))), centre[2] + sz * half[2]])
    return np.array(out)


@pytest.mark.parametrize("flip", [False, True])
@pytest.mark.parametrize("ent", ["counter", "counter2"])
def test_every_member_shelf_lies_in_the_grown_boxes(ent, flip):
    """draws and corners of (centre x, y, top, yaw) inside the readings: each box of the shelf placed from the asset lies in its grown box (the goal shelf is turned by pi).
    flip = the shelf stands with its front the other way (turned by pi: the cameras know the yaw only mod pi/2, the asset is not exactly pi-symmetric): still contained."""
    gw = GW.GeomWorld(_gs(), TASK)
    m = GW.compose(gw, strict=True)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    b = GW.field_bounds(gw, ent)
    rows = MA.furniture(SHELF, GW.GeomWorld(_gs(), TASK).base_world.support_top)
    ref = (0.0 if ent == "counter" else math.pi) + (math.pi if flip else 0.0)
    rng = np.random.default_rng(0)
    cap = GW.start_top_cap(gw)
    t_lo, t_hi = GW.top_range(gw, ent)
    t_hi = min(t_hi, cap)
    draws = [(x, y, t, ps) for x in b["cx"] for y in b["cy"] for t in (t_lo, t_hi) for ps in b["yaw"]]
    draws += [(rng.uniform(*b["cx"]), rng.uniform(*b["cy"]), rng.uniform(t_lo, t_hi), rng.uniform(*b["yaw"])) for _ in range(300)]
    worst = np.inf
    for x, y, t, ps in draws:
        yaw = ref + ps
        c, s = math.cos(yaw), math.sin(yaw)
        zc = t - rows[0][1][2]
        for pname, half, off in rows[1:]:
            ctr = (x + c * off[0] - s * off[1], y + s * off[0] + c * off[1], zc + off[2])
            gs_ = [m.geom(f"{ent}_{n2}") for n2, _, _ in rows[1:]] if flip else [m.geom(f"{ent}_{pname}")]       # turned by pi: a part lands in the box of its partner (the asset's mirror image)
            best = -np.inf
            for g in gs_:
                Rg = d.geom_xmat[g.id].reshape(3, 3)
                best = max(best, min(float(np.min(m.geom_size[g.id] - np.abs(Rg.T @ (p - d.geom_xpos[g.id])))) for p in _corners(ctr, half, yaw)))
            worst = min(worst, best)
    assert worst >= -1e-9, f"a member shelf sticks out of its grown box by {-worst * 1000:.3f} mm"


def test_a_shelf_with_unmeasured_height_is_refused():
    g = _gs()
    del g.entities["counter"].fields[G.TOP]
    g.entities["counter"].fields["cz"] = G.Field()                       # no cz reading
    with pytest.raises(G.GeometryMissing):
        GW.compose(GW.GeomWorld(g, TASK))


def test_the_asset_is_not_exactly_symmetric_under_pi_and_the_boxes_grow_by_that():
    from world_model.v2.backends.scenes import molmo_asset as MA
    cov = GW._pi_cover(MA.furniture(SHELF, 0.4577733))
    ex = max(max(v[:3]) for v in cov.values())
    assert 5e-4 < ex < 3e-3                                              # MODEL: the posts are off by 1-2 mm under a turn of pi
    assert all(v[0] == 0.0 and v[1] == 0.0 for k, v in cov.items() if k in ("part1", "part2", "part3", "part7"))     # the boards and slabs sit on the centre: no extra


def test_a_bad_shelf_model_and_a_shelf_without_its_task_are_named_refusals(monkeypatch):
    w, m, d = _scene()
    monkeypatch.setattr(GP, "measure_box", _fake_measure_box([], 1.2926, 0.4649, 0.6821))
    monkeypatch.setattr(GP, "face_bottom_z", lambda *a, **k: None)
    monkeypatch.setattr(GP, "top_footprint", lambda *a, **k: None)
    with pytest.raises(G.GeometryMissing, match="shelf model"):
        GR.measure_scene([], m, ("counter",), scene_entities=GR.SCENE_ENTITIES, boards={"counter": (SHELF, 0.1234)})
    assert GR.shelf_in_model(m, "counter") and GR.shelf_in_model(m, "counter2")
    gs = G.GeometrySet()
    gs.add_entity("counter", "support", ())
    with pytest.raises(G.GeometryMissing, match="board of a shelf"):
        GR.run_scene(m, d, w, gs, {"counter": {"cx": 0.01}}, clouds=object())                      # task=None: the stand rule would measure the shelf as a block
    with pytest.raises(G.GeometryMissing, match="board of a shelf"):
        GR.run_probe(dict(probe="measure_box", entity="counter", target="counter"), m, d, w, gs, {}, clouds=object())
    ms = BS.build_spec(behind_world("box_stand", 0, nominal=True)[1], **BS.build_kw("box_stand")).compile()
    assert not GR.shelf_in_model(ms, "counter") and not GR.shelf_in_model(None, "counter")


def test_another_entity_of_a_shelf_task_is_a_plain_box(monkeypatch):
    """_grow_parts runs for the shelf's board entities only: a second support (here a plain box `side_table`) is grown as one box and does not raise."""
    orig = BS.build_spec

    def with_table(world, **kw):
        spec = orig(world, **kw)
        spec.worldbody.add_geom(name="side_table", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.2, 0.2, 0.2], pos=[1.0, 1.0, 0.2], contype=1, conaffinity=1)
        return spec
    monkeypatch.setattr(GW.BS, "build_spec", with_table)
    g = _gs()
    g.add_entity("side_table", "support", ())
    for f, v in dict(cx=1.0, cy=1.0, cz=0.2, sx=0.4, sy=0.4, sz=0.4, yaw=0.0).items():
        g.add_reading("side_table", f, G.Reading("measure_scene", v, 0.002, "sampled", "test", 10, fold=G.YAW_PERIOD if f == "yaw" else None))
    gw = GW.GeomWorld(g, TASK, entity_geom={"side_table": "side_table"})
    assert GW.uncovered_geoms(gw) == []
    m = GW.compose(gw, strict=True)
    assert m.geom("side_table").size[0] == pytest.approx(0.2 + 0.002, abs=0.01) and m.geom("counter_part0").id >= 0


def test_a_lower_plane_agreed_by_two_cameras_does_not_beat_higher_tops_of_the_others():
    """box_shelf w2 zed2i_lab seed 1: cameras 1 and 3 fitted the band of two vertical walls (z 0.606 / 0.614), cameras 0 and 2 saw the lid (0.6833 / 0.6682).  Peaks are (z, n, camera, range, occluded)."""
    tops = [(0.6833, 4558, 0, 1.97, 319), (0.6059, 451, 1, 2.61, 77), (0.6682, 1493, 2, 3.37, 0), (0.6139, 505, 3, 2.58, 70)]
    best, why = GP.top_consensus(tops)
    assert best is None and "contradicted" in why
    clean = [(0.6822, 4247, 0, 1.97, 319), (0.6820, 395, 1, 2.61, 370), (0.6821, 1308, 2, 3.36, 0), (0.6819, 498, 3, 2.58, 362)]
    assert [u[2] for u in GP.top_consensus(clean)[0]] == [0, 1, 2, 3]
    low_outlier = [(0.6833, 4558, 0, 1.97, 0), (0.6850, 500, 1, 2.6, 0), (0.60, 400, 2, 3.4, 0)]            # a LOWER dissenter does not matter: the set stays
    assert {u[2] for u in GP.top_consensus(low_outlier)[0]} == {0, 1}
    assert GP.top_consensus([(0.68, 100, 0, 2.0, 0), (0.60, 100, 1, 2.0, 0)])[0] is None                    # one camera only


def test_a_sliver_peak_of_one_camera_is_no_dissent():
    """box_shelf w0 zed2i_lab seed 0, goal board: camera 2 sees 63 points of the board and its highest plane is 22 mm high; the three cameras with 13596 / 28046 / 22643 points agree (first version of the rule refused 81 of 200 records here)."""
    tops = [(0.4627, 13596, 0, 2.0, 1272), (0.4657, 28046, 1, 2.0, 1924), (0.4873, 63, 2, 3.4, 0), (0.4655, 22643, 3, 2.0, 1787)]
    best, why = GP.top_consensus(tops)
    assert why is None and [u[2] for u in best] == [0, 1, 3]
