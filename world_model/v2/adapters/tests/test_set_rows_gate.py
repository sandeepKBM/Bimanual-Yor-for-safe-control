"""Owner gate M2 + M3 (11-20): the closed-form rows (kind A) take interval bounds, the distance rows (kind B) run on the grown scene of the measured geometry set.
SIMULATION ONLY, no network.
PYTHONPATH=. python -m pytest -q -p no:cacheprovider -s world_model/v2/adapters/tests/test_set_rows_gate.py

Data: the scene-study records fill_1120b (the sets are built exactly as the M7 gate does: value +- the max-over-n half-width of its noise level, test_geom_probe_fill_gate._set_from).
Sets: worlds 0..9, noise clean seed 0 and zed2i_lab seed 0 = 20 sets (N_SETS).  A MEMBER of a set is one draw of every field uniformly inside its interval, independently
(the box; physical consistency between fields is NOT required: the rows are proofs over the whole box).  RNG: numpy default_rng(SEED_BASE + set index).

M2 (kind A, guarantee "proof under MODEL over the box"; brute force n = N_MEMBERS = 1000 members per set and per row):
  1. goal support row    margin(set row) <= margin(the legacy point row evaluated on the member's own geometry) for EVERY member; a passing set row => every member passes
  2. start support row   the same for Rule 1's set_down:start landing
  3. plan-shape goal test `compile._over_all` True => the member's end point is over the member's support rectangle (9 end points around the goal); the miss bound; the descent bound
  4. base height row     `base_route.z_under_worst` <= every member's underside gap; roof row `closed_chain.roof_room_worst` <= every member's roof gap
  5. missing field       each dropped field makes every bounds call raise GeometryMissing; an incomplete bounds dict makes the support row MISSING
  6. truth backend       degenerate bounds; every row gives exactly its point number (bitwise); start landing read through the backend = SC.support_tops
M3 (kind B):
  7. load margin         every corner of every member crate (n = N_MEMBERS per set) lies within load_margin of the GROWN crate (upper size at the midpoint pose)
  8. grown sweep         base sweep on the grown scene <= the sweep of each sampled member (N_SWEEP_WORLDS sets x N_SWEEP_MEMBERS members; poses every 5th of the route)
  9. collision rows      `d_min_table_for` adds exactly load_margin to the load-vs-world class under a set backend and nothing for the truth backend
The approach part of a plan is NOT used (box_bookcase is a grasp task; no world compiles the approach today): the rows are called directly on the point plan (default-plan numbers).
"""
import math
import types

import numpy as np
import pytest

from world_model.v2.adapters.tests import test_geom_probe_fill_gate as FG
from world_model.v2.core import geometry as G
from world_model.v2.core import tasks as TK
from world_model.v2.checks import support as SUP
from world_model.v2.backends import base_route as BR
from world_model.v2.planners import closed_chain as CCP
from world_model.v2.proposer import compile as CMP

pytestmark = pytest.mark.skipif(FG.STUDY is None, reason="scene-study runs/ not found")

GW = FG.GW
TASK, CRATE, START, GOAL, MID = FG.TASK, FG.CRATE, FG.START, FG.GOAL, "bookcase_mid"
F7 = G.FIELDS
N_SETS_PER_NOISE, N_MEMBERS, SEED_BASE = 10, 1000, 1120
N_SWEEP_WORLDS, N_SWEEP_MEMBERS = 3, 3
TD = TK.task(TASK)


class Cont:
    """contents vertices: mass m_lo / m_hi, COM offset +- off in x and y (obj frame)."""
    def __init__(self, off, m_lo=0.5, m_hi=4.0):
        self.v = [np.array([m, m * sx * off, m * sy * off, m * 0.05]) for m in (m_lo, m_hi) for sx in (-1, 1) for sy in (-1, 1)]

    def pi_vertices(self):
        return np.array(self.v)


def _sets():
    out = []
    for nz in ("clean", "zed2i_lab"):
        recs = sorted([r for r in FG.RECS if r["noise"] == nz and r["seed"] == 0 and r["world"] < N_SETS_PER_NOISE], key=lambda r: r["world"])
        out += recs
    return out


RECS = _sets()


_CACHE = {}


def _gw(rec, **kw):
    """one GeomWorld per record (its CarryEpisode, ~6 s, is built once and shared by every test)."""
    if kw:
        return GW.GeomWorld(FG._set_from(rec, **kw), TASK)
    k = (rec["world"], rec["noise"], rec["seed"])
    if k not in _CACHE:
        _CACHE[k] = GW.GeomWorld(FG._set_from(rec), TASK)
    return _CACHE[k]


def _members(gw, n, seed):
    """n members: [{entity: {field: value}}] (every field uniform in its interval, independent)."""
    rng = np.random.default_rng(seed)
    ents = {e: GW.field_bounds(gw, e) for e in gw.gs.entities}
    return [{e: {f: float(rng.uniform(*b[f])) for f in F7} for e, b in ents.items()} for _ in range(n)]


def _rot(a):
    return np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])


def _fold(a):
    return (a + math.pi / 2) % math.pi - math.pi / 2


def _member_goal_row(gw, mem, dl, cont):
    """the legacy point row (oriented planes) on the member's own geometry: support = the member's floor board, object = the member's crate placed at the point goal + R(dl) (crate xy - midpoint)."""
    cb, gb_, cr = GW.field_bounds(gw, CRATE), mem[GOAL], mem[CRATE]
    mid_xy = np.array([0.5 * sum(cb["cx"]), 0.5 * sum(cb["cy"])])
    dest = np.asarray(GW.goal(gw)["goal_xy"], float) + _rot(dl) @ (np.array([cr["cx"], cr["cy"]]) - mid_xy)
    geo = dict(sup_yaw=gb_["yaw"], sup_centre=(gb_["cx"], gb_["cy"]), sup_half=(gb_["sx"] / 2, gb_["sy"] / 2), obj_yaw=_fold(cr["yaw"] + dl),
               footprint=(cr["sx"], cr["sy"]))
    return SUP.support_row(TD, dest, (-9, 9), (-9, 9), 2.0, (0, 0, 0.075), cont, geo=geo)


def _member_start_row(gw, mem, cont):
    c, cr = mem[START], mem[CRATE]
    geo = dict(sup_yaw=c["yaw"], sup_centre=(c["cx"], c["cy"]), sup_half=(c["sx"] / 2, c["sy"] / 2), obj_yaw=cr["yaw"], footprint=(cr["sx"], cr["sy"]))
    return SUP.support_row(TD, np.array([cr["cx"], cr["cy"]]), (-9, 9), (-9, 9), 2.0, (0, 0, 0.075), cont, geo=geo)


def _goal_geo(gw):
    return dict(GW.support_geo(gw, "bookcase_l1"), bounds=GW.support_geo_bounds(gw, "bookcase_l1"))


# ------------------------------------------------------------------------------------------------------------------------------ M2
def test_support_rows_lower_bound_every_member():
    """1 + 2: the set row's margin is <= every member's legacy margin (so a pass on the set passes every member).  n = N_MEMBERS per set, per contents, per landing."""
    stats = dict(n_rows=0, n_pass=0, n_members=0, n_viol=0, min_slack=np.inf, max_remainder=0.0)
    for k, rec in enumerate(RECS):
        gw = _gw(rec)
        dl = GW._turn(gw)
        mems = _members(gw, N_MEMBERS, SEED_BASE + k)
        for off in (0.0, 0.03, 0.06, 0.15):
            cont = Cont(off)
            rows = dict(goal=SUP.support_row(TD, GW.goal(gw)["goal_xy"], (-9, 9), (-9, 9), 2.0, (0, 0, 0.075), cont, geo=_goal_geo(gw)),
                        start=SUP.support_row(TD, GW.start_dest(gw), (-9, 9), (-9, 9), 2.0, (0, 0, 0.075), cont, geo=GW.start_geo(gw)))
            for nm, row in rows.items():
                assert row.guarantee == "proof" and row.margin is not None, row
                stats["n_rows"] += 1
                stats["n_pass"] += bool(row.ok)
                for mem in mems:
                    mr = _member_goal_row(gw, mem, dl, cont) if nm == "goal" else _member_start_row(gw, mem, cont)
                    stats["n_members"] += 1
                    slack = mr.margin - row.margin
                    stats["min_slack"] = min(stats["min_slack"], slack)
                    if slack < -1e-9 or (row.ok and not mr.ok):
                        stats["n_viol"] += 1
    print(f"\nsupport rows over {len(RECS)} sets x 4 contents x 2 landings = {stats['n_rows']} set rows, {stats['n_pass']} pass; {stats['n_members']} member rows (n = {N_MEMBERS} per row, seeds "
          f"{SEED_BASE}..{SEED_BASE + len(RECS) - 1}); violations {stats['n_viol']}; min (member margin - set margin) = {stats['min_slack'] * 1e3:.3f} mm")
    assert stats["n_viol"] == 0 and stats["n_pass"] > 0 and stats["n_pass"] < stats["n_rows"]        # rows of both outcomes were exercised


def test_yaw_remainder_is_exact_and_reported():
    """the interior extremum beyond the two interval-end corners: rect_margin <= corners-only everywhere; print the largest difference over the gate sets."""
    worst = 0.0
    rng = np.random.default_rng(SEED_BASE)
    for _ in range(20000):
        d = rng.uniform(-0.15, 0.15, 2)
        e = rng.uniform(0, 0.01, 2)
        half = rng.uniform(0.05, 0.2, 2)
        yaw, hw = rng.uniform(-math.pi, math.pi), rng.uniform(0, 0.1)
        ex = SUP.rect_margin(d, e, half, yaw, hw)
        co = SUP.rect_margin_corners(d, e, half, yaw, hw)
        assert ex <= co + 1e-12
        # brute force over a fine yaw grid x the 4 corners of the centre box: never below the exact margin
        th = np.linspace(yaw - hw, yaw + hw, 41)
        for tt in th[::8]:
            for sx in (-1, 1):
                for sy in (-1, 1):
                    assert SUP.rect_margin(d + np.array([sx * e[0], sy * e[1]]), (0, 0), half, tt, 0.0) >= ex - 1e-12
        worst = max(worst, co - ex)
    gw_max = 0.0
    for rec in RECS:
        gw = _gw(rec)
        b = GW.support_geo_bounds(gw, "bookcase_l1")
        g = GW.support_geo(gw, "bookcase_l1")
        d = np.array(GW.goal(gw)["goal_xy"]) - np.array(g["sup_centre"])
        e = np.array(b["obj_pos_hw"]) + np.array(b["sup_centre_hw"])
        gw_max = max(gw_max, SUP.rect_margin_corners(d, e, b["sup_half_lo"], g["sup_yaw"], b["sup_yaw_hw"]) - SUP.rect_margin(d, e, b["sup_half_lo"], g["sup_yaw"], b["sup_yaw_hw"]))
    print(f"\nyaw interior remainder (corners-only margin - exact margin): random n=20000 max {worst * 1e3:.4f} mm; the {len(RECS)} gate goal supports max {gw_max * 1e3:.6f} mm")


def test_plan_shape_tests_bound_every_member():
    """3: compile._over_all (place over the support), the goal-miss bound and the descent bound against every member (n = N_MEMBERS per set, 9 end points)."""
    n_true = n_chk = n_viol = 0
    _r = np.random.default_rng(SEED_BASE + 99)
    shifts = [(0.0, 0.0)] + [(float(_r.uniform(-0.3, 0.3)), float(_r.uniform(-0.2, 0.2))) for _ in range(8)]      # 9 end points around the goal: some on the support, some off
    for k, rec in enumerate(RECS):
        gw = _gw(rec)
        gb = GW.geo_bounds(gw)
        sb = gb["supports"]["bookcase_l1"]
        cb = GW.field_bounds(gw, CRATE)
        mid_xy = np.array([0.5 * sum(cb["cx"]), 0.5 * sum(cb["cy"])])
        dl = GW._turn(gw)
        e_pos = CMP._abs_rot(gb["crate"]["pos_hw"], dl)
        gxy = np.asarray(GW.goal(gw)["goal_xy"], float)
        mems = _members(gw, N_MEMBERS, SEED_BASE + 100 + k)
        sup_pt = {"x": (-9, 9), "y": (-9, 9)}
        for sh in shifts:
            p = gxy + np.array(sh)
            ok = CMP._over_all(sup_pt, sb, p[0], p[1], e_pos)
            n_true += bool(ok)
            for mem in mems:
                gm, cr = mem[GOAL], mem[CRATE]
                pm = p + _rot(dl) @ (np.array([cr["cx"], cr["cy"]]) - mid_xy)
                u = _rot(-gm["yaw"]) @ (pm - np.array([gm["cx"], gm["cy"]]))
                inside = abs(u[0]) <= gm["sx"] / 2 and abs(u[1]) <= gm["sy"] / 2
                n_chk += 1
                if ok and not inside:
                    n_viol += 1
                # the miss bound
                assert np.linalg.norm(pm - gxy) <= np.linalg.norm(p - gxy) + math.hypot(*gb["crate"]["pos_hw"]) + 1e-12
        # descent: dw_worst >= every member's dw (goal top - (start top + pos z)); numbers from the point world
        top_pt = lambda e_: 0.5 * (GW.field_bounds(gw, e_)["cz"][0] + GW.field_bounds(gw, e_)["cz"][1]) + 0.25 * (GW.field_bounds(gw, e_)["sz"][0] + GW.field_bounds(gw, e_)["sz"][1])
        dw_pt = top_pt(GOAL) - (top_pt(START) + 0.1)
        dw_worst = dw_pt + (sb["top"][1] - 0.5 * sum(sb["top"])) + (0.5 * sum(gb["supports"]["counter"]["top"]) - gb["supports"]["counter"]["top"][0])
        for mem in mems:
            tg, ts = mem[GOAL]["cz"] + mem[GOAL]["sz"] / 2, mem[START]["cz"] + mem[START]["sz"] / 2
            assert tg - (ts + 0.1) <= dw_worst + 1e-12
    print(f"\nplan-shape over-support test: {n_true}/{len(RECS) * len(shifts)} (set, end point) true; {n_chk} member checks (n = {N_MEMBERS} x 9 end points x {len(RECS)} sets); violations {n_viol}")
    assert n_viol == 0 and 0 < n_true < len(RECS) * len(shifts)


def test_height_rows_bound_every_member():
    """4: base height (z_under_worst) and roof (roof_room_worst) vs every member; the default-plan lift height from default_waypoint_form's own formula."""
    n_chk = 0
    for k, rec in enumerate(RECS):
        gw = _gw(rec)
        gb = GW.geo_bounds(gw)["supports"]
        zc = max(gb["bookcase_l1"]["top"][1], gb["counter"]["top"][1]) + CCP.CLEAR_M["box"] - gb["counter"]["top"][0]
        zu = BR.z_under_worst(GW, gw, zc, "bookcase_l1")
        room = CCP.roof_room_worst(GW, gw, "bookcase_l1", zc)
        assert zu >= CCP.CLEAR_M["box"] - 1e-12                                          # the default plan's own lift is built for the worst end
        for mem in _members(gw, N_MEMBERS, SEED_BASE + 200 + k):
            top = lambda e_: mem[e_]["cz"] + mem[e_]["sz"] / 2
            assert zu <= top(START) + zc - top(GOAL) + 1e-12
            roof = mem[MID]["cz"] - mem[MID]["sz"] / 2
            assert room <= roof - (top(START) + zc + mem[CRATE]["sz"]) + 1e-12
            n_chk += 1
    print(f"\nheight rows: base height + roof checked on {n_chk} members (n = {N_MEMBERS} per set, {len(RECS)} sets), lift = worst-end CLEAR_M plan")


@pytest.mark.parametrize("ent,fld", [(CRATE, "sx"), (CRATE, "cx"), (CRATE, "cz"), (CRATE, "yaw"), (START, "cz"), (START, "sz"), (START, "yaw"), (GOAL, "cx"), (GOAL, "sy"), (GOAL, "yaw"), (MID, "cz"), (MID, "sz")])
def test_missing_field_refuses_each_bounds_call(ent, fld):
    gw = GW.GeomWorld(FG._set_from(RECS[0], drop=(ent, fld)), TASK)
    calls = dict(geo_bounds=lambda: GW.geo_bounds(gw), support_geo_bounds=lambda: GW.support_geo_bounds(gw, "bookcase_l1"), start_geo=lambda: GW.start_geo(gw),
                 load_margin=lambda: GW.load_margin(gw), z_under_worst=lambda: BR.z_under_worst(GW, gw, 0.05, "bookcase_l1"),
                 roof_room_worst=lambda: CCP.roof_room_worst(GW, gw, "bookcase_l1", 0.05), br_geo_bounds=lambda: BR.geo_bounds(GW, gw))
    for name, fn in calls.items():
        with pytest.raises(G.GeometryMissing):
            fn()


def test_incomplete_bounds_make_the_support_row_missing():
    gw = _gw(RECS[0])
    g = _goal_geo(gw)
    for k in list(g["bounds"]):
        g2 = dict(g, bounds={a: b for a, b in g["bounds"].items() if a != k})
        r = SUP.support_row(TD, GW.goal(gw)["goal_xy"], (-9, 9), (-9, 9), 2.0, (0, 0, 0.075), Cont(0.0), geo=g2)
        assert r.guarantee == "missing" and not r.ok, (k, r)


def test_truth_backend_is_degenerate_and_bitwise_unchanged():
    from world_model.v2.backends import base_sweep as BSW
    from world_model.v2.envs.table_behind import worlds as SM
    from world_model.v2.backends.scenes import contents as SC
    for w in (0, 1, 2):
        _, tw = SM.behind_world(TASK, w)
        gb = BSW.geo_bounds(tw)
        assert gb["crate"]["pos_hw"] == (0.0, 0.0) and gb["crate"]["yaw_hw"] == 0.0 and gb["crate"]["z_hw"] == 0.0 and gb["crate"]["size_lo"] == gb["crate"]["size_hi"]
        for k, v in gb["supports"].items():
            assert v["top"][0] == v["top"][1] and v["centre_hw"] == (0.0, 0.0) and v["yaw_hw"] == 0.0
        sup = BSW.supports(tw)
        # base height / roof: identical to the point arithmetic, bit for bit
        for off in (0.03, 0.05, 0.0731):
            assert BR.z_under_worst(BSW, tw, off, "bookcase_l1") == sup["counter"]["top"] + off - sup["bookcase_l1"]["top"]
            hz = float(BSW.object_box(tw)["half"][2]) * 2
            assert CCP.roof_room_worst(BSW, tw, "bookcase_l1", off) == float(sup["bookcase_l1"]["z_roof"]) - (float(sup["counter"]["top"]) + off + hz)
        assert BSW.start_support(tw) == SC.support_tops(tw)["counter"] and BSW.start_geo(tw) is None and BSW.load_margin(tw) == 0.0
        assert np.allclose(BSW.start_dest(tw), BSW.object_box(tw)["xy"], atol=1e-4)            # o_ref xy = the crate centre (MODEL used by the set backend's start_dest)
        # the support row with zero-width bounds = the legacy row, bitwise
        g = BSW.support_geo(tw, "bookcase_l1")
        gz = dict(g, bounds=dict(sup_centre_hw=(0.0, 0.0), sup_yaw_hw=0.0, sup_half_lo=(0.1, 0.1), obj_pos_hw=(0.0, 0.0), obj_yaw_hw=0.0, footprint_lo=g["footprint"]))
        dest = BSW.goal(tw)["goal_xy"]
        sx, sy = sup["bookcase_l1"]["x"], sup["bookcase_l1"]["y"]
        for off in (0.0, 0.04):
            a = SUP.support_row(TD, dest, sx, sy, 2.0, (0, 0, 0.075), Cont(off), geo=g)
            b = SUP.support_row(TD, dest, sx, sy, 2.0, (0, 0, 0.075), Cont(off), geo=gz)
            assert (a.ok, a.margin, a.worst, a.why) == (b.ok, b.margin, b.worst, b.why)
        # compile's test with no width = the legacy `_over`
        s = dict(top=sup["bookcase_l1"]["top"], x=list(sx), y=list(sy), yaw_deg=float(np.degrees(g["sup_yaw"])))
        for p in ((dest[0], dest[1]), (dest[0] + 0.3, dest[1])):
            assert CMP._over_all(s, gb["supports"]["bookcase_l1"], p[0], p[1], (0.0, 0.0)) == CMP._over(s, p[0], p[1])


# ------------------------------------------------------------------------------------------------------------------------------ M3
def test_load_margin_covers_every_member_crate():
    """7: every corner (and the z extremes) of every member crate lies within load_margin of the grown crate (upper size, midpoint pose, midpoint yaw).  n = N_MEMBERS per set."""
    n_c, worst, worst_ratio = 0, 0.0, 0.0
    for k, rec in enumerate(RECS):
        gw = _gw(rec)
        gb = GW.geo_bounds(gw)["crate"]
        lm = GW.load_margin(gw)
        b = GW.field_bounds(gw, CRATE)
        mid = {f: 0.5 * sum(b[f]) for f in F7}
        hx, hy = gb["size_hi"][0] / 2, gb["size_hi"][1] / 2
        hb = GW.grown_boxes(gw)[GW.counter_entity(gw)]                    # the grown crate rests on the grown (capped) counter top and grows upward only
        zlo = float(hb["centre"][2] + hb["half"][2])
        zhi = zlo + gb["size_hi"][2]
        R = _rot(-mid["yaw"])
        for mem in _members(gw, N_MEMBERS, SEED_BASE + 300 + k):
            m = mem[CRATE]
            for sx in (-1, 1):
                for sy in (-1, 1):
                    for sz in (-1, 1):
                        p = np.array([m["cx"], m["cy"]]) + _rot(m["yaw"]) @ np.array([sx * m["sx"] / 2, sy * m["sy"] / 2])
                        q = R @ (p - np.array([mid["cx"], mid["cy"]]))
                        z = m["cz"] + sz * m["sz"] / 2
                        dx, dy, dz = max(abs(q[0]) - hx, 0.0), max(abs(q[1]) - hy, 0.0), max(zlo - z, z - zhi, 0.0)
                        dist = math.sqrt(dx * dx + dy * dy + dz * dz)
                        n_c += 1
                        worst = max(worst, dist)
                        assert dist <= lm + 1e-12, (rec["world"], rec["noise"], dist, lm)
        worst_ratio = max(worst_ratio, worst / max(lm, 1e-12))
    print(f"\nload margin: {n_c} member-crate corners (n = {N_MEMBERS} members x 8 corners x {len(RECS)} sets): max distance to the grown crate {worst * 1e3:.2f} mm; margin range over the sets "
          f"{min(GW.load_margin(_gw(r)) for r in RECS) * 1e3:.1f}..{max(GW.load_margin(_gw(r)) for r in RECS) * 1e3:.1f} mm")


def test_collision_class_margin():
    """9: d_min_table_for adds exactly load_margin to the obj_world class under the set backend, nothing otherwise."""
    from world_model.v2.backends import collision_rows as RCOL
    gw = _gw(RECS[0])
    inp = types.SimpleNamespace(task_name=TASK, task="box", world=gw)
    base = RCOL.d_min_table()
    assert RCOL.d_min_table_for(types.SimpleNamespace(task_name=TASK, task="box", world=None)) == base          # truth backend: its load_margin is 0 and never reads the world
    from world_model.v2.backends import base_sweep as BSW
    assert BSW.load_margin(None) == 0.0
    with BR.use_backend(GW):
        t = RCOL.d_min_table_for(inp)
    assert t["obj_world"] == pytest.approx(base["obj_world"] + GW.load_margin(gw)) and t["arm_world"] == base["arm_world"] and t["arm_arm"] == base["arm_arm"]
    with pytest.raises(RuntimeError, match="set world"):                       # a set world under the truth backend has no margin: fail closed, never 0.0
        RCOL.load_margin_of(types.SimpleNamespace(task_name="box", task="box", world=gw))
    with pytest.raises(RuntimeError, match="set world"):                       # a backend without the call
        with BR.use_backend(types.SimpleNamespace()):
            RCOL.load_margin_of(types.SimpleNamespace(task_name="box", task="box", world=gw))


def _route_poses(gw):
    p0 = GW.start_pose(gw)
    pe = GW.required_end_pose(gw)
    g = GW.goal(gw)
    route = BR.route_forms(p0, pe, g["retreat_m"])[0][1]
    return BR.route_poses(p0, route)[::5]


def test_grown_sweep_lower_bounds_member_sweeps():
    """8: the base sweep on the grown scene (load margin subtracted) <= the sweep of a sampled member (its own boards, its own crate size and pose).  Same poses, same arm pose (the
    point world's hold pose), crate lifted 6 cm.  n = N_SWEEP_WORLDS sets x N_SWEEP_MEMBERS members."""
    from world_model.v2.backends.carry import nyu_hold as NH
    rows, picked = [], []
    for rec in RECS:                                  # the first 2 clean and the first 1 zed2i_lab set whose POINT world has a hold pose (some prior worlds are GraspUnreachable)
        if sum(r["noise"] == rec["noise"] for r in picked) < (2 if rec["noise"] == "clean" else 1):
            try:
                GW.hold_q(_gw(rec))
                picked.append(rec)
            except NH.GraspUnreachable:
                pass
    assert len(picked) == N_SWEEP_WORLDS
    for k, rec in enumerate(picked):
        gw = _gw(rec)
        poses = _route_poses(gw)
        qh = GW.hold_q(gw)
        rs = GW.sweep(gw, poses, q_hold=qh, obj_off=(0.0, 0.0, 0.06))
        for j, mem in enumerate(_members(gw, N_SWEEP_MEMBERS, SEED_BASE + 400 + k)):
            gs = G.GeometrySet()
            for name, e0 in gw.gs.entities.items():
                gs.add_entity(name, e0.kind, tuple(e0.roles))
                for f in F7:
                    gs.add_reading(name, f, G.Reading("gate_member", mem[name][f], 0.0, "sampled", "FIXTURE: a member of the set (test only)", None, source="MODEL"))
            rm = GW.sweep(GW.GeomWorld(gs, TASK), poses, q_hold=qh, obj_off=(0.0, 0.0, 0.06))      # a width-0 set = exactly that member's boards, crate size and pose (same builder, load_margin 0)
            rows.append((rec["world"], rec["noise"], j, rs["min_dist"], rm["min_dist"]))
            assert rs["min_dist"] <= rm["min_dist"] + 1e-6, rows[-1]
    print("\ngrown-scene sweep (min distance, mm; load margin subtracted) vs member sweeps: n = %d members, %d sets, %d poses each" % (len(rows), N_SWEEP_WORLDS, len(poses)))
    for r in rows:
        print(f"  world {r[0]} {r[1]:9s} member {r[2]}: grown {r[3] * 1e3:8.2f}  member {r[4] * 1e3:8.2f}")


def test_default_route_compiles_with_cold_cache(tmp_path):
    """M2/M3 regression gate (owner 11-20): the TRUTH backend's default route of box_behind compiles with an EMPTY hold-pose cache (fresh process, fresh BIMANUAL_PLAN_CACHE),
    as stack/tests/test_base_route.py's tray_inp fixture does (11-21: box_behind; the nominal tray's default hold refuses, claw-vs-mug 5 mm, pinned in stack/tests/test_tray_default_refuses.py).  A warm cache can hide a hold pose that no longer reproduces."""
    import json
    import os
    import subprocess
    import sys
    env = dict(os.environ, BIMANUAL_PLAN_CACHE=str(tmp_path / "cold"), BIMANUAL_NO_NETWORK="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMBA_NUM_THREADS="1")
    from world_model.v2.stack.tests.synthetic_card import synthetic_card      # SYNTHETIC TEST FIXTURE: the loaded key of box_behind is not valid in the production card (missing_card)
    card = tmp_path / "SYNTHETIC_CARD.json"
    card.write_text(json.dumps(synthetic_card()))
    code = ("from world_model.v2.planners import closed_chain as CCP\nfrom world_model.v2.backends import base_route as BR\n"
            f"BR.END_CARD = {str(card)!r}\n"
            "import dataclasses\n"                                      # step 5: the default plan carries no base command; stand-in 0.25 (test data, see stack/tests/synthetic_card.py)
            "_o = CCP.default_waypoint_form\n"
            "CCP.default_waypoint_form = lambda *a, **k: (lambda r: (r[0], dataclasses.replace(r[1], base=tuple((b[0], b[1], 0.25) for b in r[1].base))))(_o(*a, **k))\n"
            "inp = CCP._nominal_inputs('box_behind')\n"
            "print('OK', inp.task_name, BR.default_backend().__name__)\n")
    r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=900)
    assert r.returncode == 0 and "OK box_behind" in r.stdout, r.stderr[-1500:]
    assert (tmp_path / "cold" / "hold_pose").is_dir() and any((tmp_path / "cold" / "hold_pose").iterdir())     # the cache really was cold: poses were solved, not read
