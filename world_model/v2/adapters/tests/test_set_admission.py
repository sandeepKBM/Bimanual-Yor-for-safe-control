"""G2 / G2b (11-20): admission rows on the measured SET, crate-pose COM corners, the sweep load_margin fix.  SIMULATION ONLY, CPU, no network.
PYTHONPATH=. python -m pytest -q -p no:cacheprovider world_model/v2/adapters/tests/test_set_admission.py

  * set rows never pass where a sampled member fails (static_cell_set picks the worst member; VertexEnvelope = max / min over members; worst_row)
  * truth rows are untouched (a zero COM box returns the SAME spec / model objects; a sim world takes the single admission, no `set` key)
  * interval_spec raises on a set world
  * COM corners: the worst over the 8 corners is <= every corner AND <= every random point of the box (affine => proof under MODEL), for the tip row (synthetic masses) and the payload torque row
  * sweep(load_rides=False) honours load_margin for robot-vs-load pairs; load_margin = 0 is bit-identical
  * grasp_capture: worst over members; None on the truth backend; grasp_rows routes hold_report through a set backend
Data for the set-world tests: the scene-study records (test_geom_probe_fill_gate), skipped when absent.
"""
import dataclasses
import math
import types

import numpy as np
import pytest

from world_model.v2.adapters import base_sweep as BSW
from world_model.v2.adapters import contents_specs as CS
from world_model.v2.adapters import grasp_rows as GRR
from world_model.v2.adapters import static_admission as SA
from world_model.v2.nero.contents import objects as OB
from world_model.v2.nero.contents import probe as PR
from world_model.v2.stack.checks.row import Row

HW = (0.012, 0.010, 0.005)


# ------------------------------------------------------------------------------------------------------------------------------ COM corners (objects.py)
def test_com_shifts_corner_counts():
    assert [l for l, _ in OB.com_shifts((0, 0, 0))] == ["com0"]
    assert len(OB.com_shifts(HW)) == 8
    assert len(OB.com_shifts((0.01, 0.0, 0.0))) == 2                        # an axis with no extent has one value
    assert {tuple(np.sign(s)) for _, s in OB.com_shifts(HW)} == {(a, b, c) for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)}
    with pytest.raises(ValueError):
        OB.com_shifts((-0.01, 0, 0))


def test_zero_box_returns_the_same_spec():
    sp = OB.boxed(0.5, 4.0)
    assert OB.com_corner_specs(sp) == [("com0", sp)] and OB.com_corner_specs(sp)[0][1] is sp      # truth: the very same object, nothing rebuilt
    assert sp.com_offset_hw == (0.0, 0.0, 0.0)


def test_shifted_spec_moves_empty_and_contents_together():
    sp = dataclasses.replace(OB.boxed(0.5, 4.0), com_offset_hw=HW)
    cs = OB.com_corner_specs(sp)
    assert len(cs) == 8
    for (_, c), (_, sh) in zip(cs, OB.com_shifts(HW)):
        assert np.allclose(c.empty_com - sp.empty_com, sh) and np.allclose(c.contents.P - sp.contents.P, sh)
        assert c.com_offset_hw == (0.0, 0.0, 0.0) and c.empty_mass == sp.empty_mass


# ------------------------------------------------------------------------------------------------------------------------------ the tip row (synthetic masses)
def _tip_setup():
    from world_model.v2.stack.checks import base_tip as T
    m = np.array([30.0, 5.0, 5.0, 0.25])
    p = np.array([[0.0, 0.0, 0.5], [0.1, 0.2, 0.9], [0.1, -0.2, 0.9], [0.45, 0.0, 0.95]])
    mm = T.MassModel(m, p, np.eye(3), np.array([0.45, 0.0, 0.8]), {})
    cont = OB.Contents(0.5, 4.0, OB.boxed().contents.P, {})
    polys = {"line": T.Polygon(-0.3, 0.3, -0.25, 0.25), "turn": T.Polygon(-0.3, 0.3, -0.25, 0.25)}
    accs = {"line": T.Accel(a_lin=1.0, source="command"), "turn": T.Accel(alpha=2.0, w=1.0, source="command")}
    return T, mm, cont, polys, accs


def test_tip_corner_worst_is_below_every_corner_and_random_point():
    from world_model.v2.adapters import base_tip_model as BT
    T, mm, cont, polys, accs = _tip_setup()

    def margin(sh):
        c = cont if not np.any(sh) else OB.Contents(cont.m_lo, cont.m_hi, cont.P + sh, {})
        return T.tip_row(BT.shift_mass_model(mm, sh), c, polys, accs).margin

    corners = [margin(s) for _, s in OB.com_shifts(HW)]
    worst = min(corners)
    assert worst <= margin(np.zeros(3)) + 1e-12 and all(worst <= c for c in corners)
    rng = np.random.default_rng(1120)
    for _ in range(200):
        assert margin(rng.uniform(-1, 1, 3) * np.array(HW)) >= worst - 1e-9          # affine in the shift: the box minimum is at a corner (proof under MODEL)
    assert BT.shift_mass_model(mm, np.zeros(3)) is mm                                  # truth: the same model object


# ------------------------------------------------------------------------------------------------------------------------------ the payload torque row (a real envelope)
def test_torque_corner_worst_is_above_every_random_point():
    from world_model.v2.adapters import payload_envelope as PE
    from world_model.v2.nero.contents import envelope as E
    path = PE.scripted_path("box")
    keys = list(path.offs)
    base = dataclasses.replace(OB.boxed(0.5, 4.0), com_offset_hw=HW)
    be = PE.EnvelopeBackend(None)

    def u_of(sp, cont):
        return be.make_envelope(sp, path.cap, path.offs).worst(cont, keys, 1.0, "two_share")[0]

    corners = [u_of(sp, sp.contents) for _, sp in OB.com_corner_specs(base)]
    u0 = u_of(OB.boxed(0.5, 4.0), OB.boxed(0.5, 4.0).contents)
    assert max(corners) >= u0 - 1e-12
    rng = np.random.default_rng(7)
    for _ in range(12):
        sh = rng.uniform(-1, 1, 3) * np.array(HW)
        sp = OB.shifted(OB.boxed(0.5, 4.0), sh)
        assert u_of(sp, sp.contents) <= max(corners) + 1e-9                          # the worst corner bounds the whole box
    assert E.U_ADMIT > 0


# ------------------------------------------------------------------------------------------------------------------------------ VertexEnvelope / worst_row
class _FakeEnv:
    def __init__(self, u, a):
        self.u, self.a, self.arms = u, a, "ARMS"

    def worst(self, contents, keys, a, mode):
        return self.u, {"wp": "p1", "m": 1.0}

    def a_max(self, contents, keys, mode, **kw):
        return self.a


def test_vertex_envelope_is_max_u_min_a_and_fails_closed():
    cont = OB.boxed(0.5, 4.0).contents
    ve = CS.VertexEnvelope([_FakeEnv(0.4, 3.0), _FakeEnv(0.9, 2.0), _FakeEnv(0.6, 4.0)], ["a", "b", "c"], [object()] * 3)
    u, det = ve.worst(cont, ["p1"], 1.0, "two")
    assert u == 0.9 and det["size_vertex"] == "b"
    assert ve.a_max(cont, ["p1"], "two") == 2.0
    assert CS.VertexEnvelope([_FakeEnv(0.4, None), _FakeEnv(0.9, 2.0)], ["a", "b"], [object()] * 2).a_max(cont, ["p1"], "two") is None      # one member refuses -> None
    with pytest.raises(AttributeError):
        ve.u
    with pytest.raises(ValueError):
        CS.VertexEnvelope([], [], [])


def _row(m, ok=True, g="proof"):
    return Row("r", ok, margin=m, unit="", guarantee=g, worst={}, assumptions={})


def test_worst_row_never_passes_where_a_member_fails():
    rows = [_row(0.3), _row(-0.1, ok=False), _row(0.2)]
    w = CS.worst_row(rows, ["a", "b", "c"])
    assert not w.ok and w.margin == -0.1 and w.guarantee == "sampled"
    assert CS.worst_row([rows[0]], ["truth"]) is rows[0]                                # truth: the row itself
    assert CS.worst_row([_row(0.3), _row(0.2)], ["a", "b"], cap="proof").guarantee == "proof"      # an exact enumeration (COM corners) keeps the proof
    assert CS.worst_row([_row(0.3), _row(None)], ["a", "b"]).ok is False                # a missing member = missing


# ------------------------------------------------------------------------------------------------------------------------------ static_cell_set (stubbed member admissions)
def _member_dict(label, action, a_admit, ok=True, sm=0.01):
    return dict(task="box_bookcase", cell=[0.5, 4.0], contents_m=[0.5, 4.0], action=action, a_admit=a_admit, a_open=9.0, u_nom=0.5, worst_nom={}, u_one_nom=0.5, worst_one={}, T_cap=None,
                rows={"carry": {"torque_payload": dict(ok=ok, guarantee="proof under MODEL")}, "release": {"support_dest": dict(ok=True, margin_m=sm, guarantee="proof under MODEL")}})


def test_static_cell_set_takes_the_worst_member(monkeypatch):
    from world_model.v2.adapters import geom_world as GW
    from world_model.v2.stack.planners import base_route as BR
    labels = ["v0", "v1", "v2", "v3"]
    verdicts = {"v0": ("two arms", 1.0), "v1": ("two arms, slow", 0.6), "v2": ("two arms, slow", 0.4), "v3": ("two arms", 1.0)}
    monkeypatch.setattr(CS, "vertex_corner_members", lambda *a, **k: [(l, f"w_{l}", f"spec_{l}", np.zeros(3)) for l in labels])
    monkeypatch.setattr(CS, "com_offset_hw", lambda gw: HW)
    monkeypatch.setattr(CS, "size_vertices", lambda gw: [(l, None) for l in labels])
    monkeypatch.setattr(SA, "_admit_one", lambda task, cell, gw, sp, path, planner, wp=None, pw=None: _member_dict(sp, *verdicts[sp[5:]]))
    monkeypatch.setattr(BR, "default_backend", lambda: GW)
    spec = OB.boxed(0.5, 4.0)
    out = SA.static_cell_set("box_bookcase", (0.5, 4.0), object(), spec, None, "closed_chain")
    assert out["a_admit"] == 0.4 and out["set"]["worst_member"] == "v2" and out["set"]["guarantee"] == "sampled" and out["set"]["n_members"] == 4
    assert "sampled" in out["rows"]["carry"]["torque_payload"]["guarantee"] and "worst member v2" in out["rows"]["carry"]["torque_payload"]["guarantee"]
    # one member refuses -> the set refuses
    verdicts["v1"] = ("refuse", None)
    assert SA.static_cell_set("box_bookcase", (0.5, 4.0), object(), spec, None, "closed_chain")["action"] == "refuse"
    # one member's row fails while another has the lowest a_admit -> the failing member is the worst
    verdicts.update(v1=("two arms", 1.0))
    monkeypatch.setattr(SA, "_admit_one", lambda task, cell, gw, sp, path, planner, wp=None, pw=None: _member_dict(sp, *verdicts[sp[5:]], ok=(sp != "spec_v3")))
    o = SA.static_cell_set("box_bookcase", (0.5, 4.0), object(), spec, None, "closed_chain")
    assert o["set"]["worst_member"] == "v3" and o["rows"]["carry"]["torque_payload"]["ok"] is False


def test_admit_static_routes_by_world_kind(monkeypatch):
    called = []
    monkeypatch.setattr(SA, "static_cell_set", lambda *a, **k: called.append("set") or {"set": 1})
    monkeypatch.setattr(SA, "_admit_one", lambda *a, **k: called.append("one") or {"one": 1})
    monkeypatch.setattr(CS, "is_set_world", lambda w: w == "SET")
    assert SA.admit_static("t", (0, 1), "SET", None, None, "closed_chain") == {"set": 1}
    assert SA.admit_static("t", (0, 1), "TRUTH", None, None, "closed_chain") == {"one": 1} and called == ["set", "one"]


# ------------------------------------------------------------------------------------------------------------------------------ set worlds (the scene study)
try:
    from world_model.v2.adapters.tests import test_geom_probe_fill_gate as FG
    _REC = next((r for r in FG.RECS if r["noise"] == "zed2i_lab" and r["seed"] == 0 and r["world"] == 2), None) if FG.STUDY is not None else None
except Exception:      # pragma: no cover
    FG, _REC = None, None
needs_study = pytest.mark.skipif(_REC is None, reason="scene-study runs/ not found")


@pytest.fixture(scope="module")
def gw():
    return FG.GW.GeomWorld(FG._set_from(_REC), FG.TASK)


@needs_study
def test_interval_spec_raises_on_a_set_world(gw):
    with pytest.raises(ValueError, match="set world"):
        PR.interval_spec("box", 0.5, 4.0, world=gw)
    assert PR.interval_spec("box", 0.5, 4.0).empty_mass > 0                    # no world: unchanged


@needs_study
def test_com_offset_hw_and_vertex_specs_of_a_set(gw):
    c = FG.GW.geo_bounds(gw)["crate"]
    r = 0.5 * math.hypot(c["size_hi"][0], c["size_hi"][1])
    hw = CS.com_offset_hw(gw)
    assert np.allclose(hw, (c["pos_hw"][0] + r * c["yaw_hw"], c["pos_hw"][1] + r * c["yaw_hw"], c["z_hw"]))
    assert CS.com_offset_hw(None) == (0.0, 0.0, 0.0)
    vs = CS.vertex_specs("box", 0.5, 4.0, gw)
    assert len(vs) == len(CS.size_vertices(gw)) == 27
    assert all(sp.com_offset_hw == hw for _, _, sp in vs)
    # each vertex spec sits on ITS crate: the empty COM height is lz / 2 of that crate
    assert all(abs(sp.empty_com[2] - w.box_outer[2] / 2) < 1e-12 for _, w, sp in vs)
    mem = CS.vertex_corner_members("box", 0.5, 4.0, gw)
    assert len(mem) == 27 * len(OB.com_shifts(hw))
    base = {l: sp for l, _, sp in vs}
    for lab, _, sp, sh in mem:
        assert np.allclose(sp.empty_com - base[lab.split("|")[0]].empty_com, sh) and sp.com_offset_hw == (0.0, 0.0, 0.0)      # the corner is applied to the vertex spec
    up = CS.upper_spec("box", 0.5, 4.0, gw)
    assert up.com_offset_hw == hw and abs(up.empty_com[2] - FG.GW.grown_world(gw).box_outer[2] / 2) < 1e-12
    with pytest.raises(ValueError):
        CS.vertex_specs("box", 0.5, 4.0, FG.GW.point_world(gw))                # a sim world is not a set


@needs_study
def test_upper_contents_prism_contains_every_vertex_prism(gw):
    up = CS.upper_spec("box", 0.5, 4.0, gw).contents.P
    lo, hi = up.min(0), up.max(0)
    for _, w, sp in CS.vertex_specs("box", 0.5, 4.0, gw):
        assert np.all(sp.contents.P >= lo - 1e-12) and np.all(sp.contents.P <= hi + 1e-12)        # nested prisms: support rows over the upper one are a proof under MODEL


# ------------------------------------------------------------------------------------------------------------------------------ sweep load_margin (G2)
@pytest.fixture(scope="module")
def tray_world():                    # name kept; 11-21: the welded behind task is box_behind (the default hold of the nominal tray refuses, claw-vs-mug 5 mm)
    return BSW.world_default("box_behind")


def _load_pairs_only(m, g1, g2):            # keep robot-vs-crate pairs (a geom of a non-world body): the pairs load_margin must shift
    return int(m.geom_bodyid[g2]) == 0


def test_sweep_load_margin_static_load(tray_world):
    p0 = BSW.start_pose(tray_world)
    kw = dict(load_rides=False, claw_frac=1.0, skip_pair=_load_pairs_only)
    r0 = BSW.sweep(tray_world, [(0,) + tuple(p0)], **kw)
    rm = BSW.sweep(tray_world, [(0,) + tuple(p0)], load_margin=0.01, **kw)
    assert r0["n_pairs"] > 0 and rm["n_pairs"] == r0["n_pairs"]
    assert rm["min_dist"] == pytest.approx(r0["min_dist"] - 0.01, abs=1e-12)                    # every robot-vs-crate distance is reduced by exactly the margin
    r00 = BSW.sweep(tray_world, [(0,) + tuple(p0)], load_margin=0.0, **kw)
    assert r00["min_dist"] == r0["min_dist"] and r00["worst"] == r0["worst"]                    # truth (margin 0): bit-identical
    # robot-vs-world pairs are NOT shifted
    kw2 = dict(load_rides=False, skip_pair=lambda m, g1, g2: int(m.geom_bodyid[g2]) != 0)
    a = BSW.sweep(tray_world, [(0,) + tuple(p0)], **kw2)
    b = BSW.sweep(tray_world, [(0,) + tuple(p0)], load_margin=0.01, **kw2)
    assert a["min_dist"] == b["min_dist"]


# ------------------------------------------------------------------------------------------------------------------------------ grasp rows (stubbed backend)
def test_hold_report_routes_through_a_set_backend():
    calls = []
    NH = types.SimpleNamespace(hold_report=lambda w, grasp=None, base_pose=None: calls.append("NH") or dict(ok=True))
    set_be = types.SimpleNamespace(hold_report=lambda w, grasp=None, base_pose=None: calls.append("set") or dict(ok=False))
    assert GRR._hold_report(set_be, NH, "w", None, (0, 0, 0)) == dict(ok=False)
    assert GRR._hold_report(types.SimpleNamespace(), NH, "w", None, (0, 0, 0)) == dict(ok=True) and calls == ["set", "NH"]


def test_grasp_capture_is_none_on_the_truth_backend():
    assert GRR.grasp_capture(BSW, "wpl", None) is None


def test_grasp_capture_worst_member(monkeypatch):
    dists = [0.020, 0.012, 0.0031, 0.018]
    be = types.SimpleNamespace(members=lambda w: list(range(len(dists))), hold_q=lambda w, g: {"left": np.zeros(7), "right": np.zeros(7)})
    seen = []
    monkeypatch.setattr(BSW, "start_pose", lambda mw: (0.0, 0.0, 0.0))

    def fake_sweep(mw, poses, **kw):
        seen.append(kw)
        return dict(min_dist=dists[mw], worst=dict(pair=["claw", "tab"]))
    monkeypatch.setattr(BSW, "sweep", fake_sweep)
    row = GRR.grasp_capture(be, "wpl", None)
    assert row["name"] == "grasp_capture" and row["ok"] is False and row["guarantee"] == "sampled" and row["n"] == 4
    assert row["margin"] == pytest.approx(0.0031 - GRR.CAPTURE_MARGIN_M) and row["worst"]["member"] == 2
    assert all(k["load_rides"] is False and k["claw_frac"] == 1.0 and k["skip_pair"] is not None for k in seen)
    dists[:] = [0.020, 0.012, 0.0081, 0.018]
    assert GRR.grasp_capture(be, "wpl", None)["ok"] is True
