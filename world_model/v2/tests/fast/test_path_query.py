"""path_query: surface matcher (placement table words), the shield's wall-buffer rule, the route check on synthetic grids (YES / NO / the buffer case), the handler's
UNKNOWN cases and the worker plumbing.  No sim, no network.
python -m pytest -q world_model/v2/tests/fast/test_path_query.py"""
import math
import types

import mujoco
import numpy as np
import pytest
from scipy import ndimage

from world_model.v2.backends.house import nav as N
from world_model.v2.backends.house.teleop.web import path_query as PQ
from world_model.v2.backends.house.teleop.web import pick_link as PLK
from world_model.v2.core.planner_unavailable import PlannerUnavailable
from world_model.v2.core.worlds import pick_placement as PD
from world_model.v2.proposer.house.lang import pick_path as PP
from world_model.v2.runs.house.teleop.web import path_query as PRC

FP = dict(x=list(PD.CHASSIS["x"]), y=list(PD.CHASSIS["y"]))
CFG = dict(d_wall=0.10, d_wall_dock=0.01, dock_radius=0.8, loc_margin=0.0)       # the ShieldCfg values of the pick server


# ------------------------------------------------------------------------------------------------ matcher
@pytest.mark.parametrize("scene", sorted(PD.PLACEMENT))
def test_every_surface_of_the_table_matches_itself(scene):
    names = PP.surfaces_of(scene)
    assert names == [s.name for s in PD.PLACEMENT[scene]["surfaces"]]
    for n in names:
        for phrase in (n, n.replace("_", " "), f"is the path to the {n.replace('_', ' ')} clear?", f"can I drive to the {n.replace('_', ' ')} stand-off"):
            r = PP.match(phrase, scene)
            assert r["status"] == PP.MATCHED and r["surface"] == n, (scene, phrase, r)


@pytest.mark.parametrize("text,scene,want", [
    ("worktop", "h5", "worktop"), ("the counter", "h5", "worktop"), ("worktop west", "h5", "worktop_w"), ("Worktop W", "h5", "worktop_w"),
    ("dining table", "h5", "dining"), ("is the path to the dining table free?", "h5", "dining"), ("chest of drawers", "h5", "chest"),
    ("the desk", "office", "desk"), ("go to the counters", "office", "worktop"),
])
def test_matcher_cases(text, scene, want):
    r = PP.match(text, scene)
    assert r["status"] == PP.MATCHED and r["surface"] == want, r


@pytest.mark.parametrize("text,scene,status", [
    ("the sofa", "h5", PP.NO_MATCH), ("table", "office", PP.NO_MATCH), ("worktop dining", "h5", PP.NO_MATCH), ("desk", "h5", PP.NO_MATCH),
    ("", "h5", PP.EMPTY), ("is the path clear?", "h5", PP.EMPTY), ("worktop", "nowhere", PP.NO_MATCH),
])
def test_matcher_unknown_cases_give_a_reason(text, scene, status):
    r = PP.match(text, scene)
    assert r["status"] == status and r["surface"] is None and r["why"], r


def test_matcher_tie_is_ambiguous(monkeypatch):
    S = PD.Surface
    monkeypatch.setitem(PD.PLACEMENT, "t", dict(surfaces=(S("desk_a", "b", "S", 0.0), S("desk_b", "b", "S", 1.0)), props={}))
    r = PP.match("desk", "t")
    assert r["status"] == PP.AMBIGUOUS and r["candidates"] == ["desk_a", "desk_b"]
    assert PP.match("desk a", "t")["surface"] == "desk_a"


# ------------------------------------------------------------------------------------------------ the shield rule
def test_need_follows_the_shield_dock_rule():
    need = PQ.Need(0.10, 0.01, 0.8, [(5.0, 2.0)], loc_margin=0.02)
    P = np.array([[5.0, 2.0, 0], [5.79, 2.0, 0], [5.81, 2.0, 0], [1.0, 1.0, 0]])
    assert np.allclose(need.at(P), [0.03, 0.03, 0.12, 0.12])
    assert np.allclose(need.zero().at(P), 0.0)


# ------------------------------------------------------------------------------------------------ synthetic grids
RES = 0.01


def _room(gap=None, wall_x=3.0, w=6.0, h=4.0):
    occ = np.zeros((int(h / RES), int(w / RES)), bool)
    occ[:3, :] = occ[-3:, :] = occ[:, :3] = occ[:, -3:] = True
    if wall_x is not None:
        ix = int(wall_x / RES)
        occ[:, ix - 2:ix + 3] = True
        if gap is not None:
            occ[int(gap[0] / RES):int(gap[1] / RES), ix - 2:ix + 3] = False
    return occ


def _snap(occ, start=(1.0, 2.0, 0.0), goal=(5.0, 2.0, 0.0), truth=True):
    edt = ndimage.distance_transform_edt(~occ) * RES
    job = dict(req=1, text="t", surface="worktop", standoff=dict(x=goal[0], y=goal[1], yaw=goal[2], lift=0.0), fp=FP, fp_source="test", cfg=CFG, docks=[list(goal[:2])])
    return dict(job=job, pose=tuple(start), grid=N.Grid(RES, 0.0, 0.0, occ, edt), truth=occ.copy() if truth else None, m=None, d=None, with_people=True)


def test_open_room_is_yes_with_the_straight_length():
    r = PQ.check_route(_snap(_room(wall_x=None)))
    assert r["answer"] == "YES" and abs(r["length_m"] - 4.0) < 0.01 and r["margin_min_m"] >= 0.0
    assert r["required_clear_m"] == dict(wall=0.10, dock=0.01, dock_radius=0.8) and r["people"]["included"] is False and r["people"]["in_scene"] is True
    assert "static-grid check" in r["note"] and r["footprint"]["x"] == FP["x"] and r["assumptions"]["plan_pitch_cells"] == PQ.PLAN_K


def test_wide_door_yes_with_a_detour_and_clearance_at_least_the_shield_buffer():
    r = PQ.check_route(_snap(_room(gap=(1.0, 2.0))))               # 1.0 m gap, off the straight line? the line y=2.0 is on its edge: the route bends
    assert r["answer"] == "YES" and r["length_m"] > 4.0
    # far from the dock the clearance is >= d_wall; the minimum over the whole route sits at the dock (needs only d_wall_dock): margin never negative
    assert r["margin_min_m"] >= -1e-9


def test_gap_passable_without_buffer_but_not_with_it_is_no_and_says_so():
    w = FP["y"][1] - FP["y"][0]                                     # 0.592 m chassis width
    r = PQ.check_route(_snap(_room(gap=(1.65, 1.65 + w + 0.10))))   # 0.10 m of slack in total: collision-free, but < 2 x d_wall
    assert r["answer"] == "NO" and "wall buffer" in r["why"], r["why"]
    b = r["blocked_at"]
    assert 2.9 <= b["x"] <= 3.1 and b["cell"] and b["clearance_m"] < b["required_m"] and b["required_m"] == pytest.approx(0.10)
    assert "no scene model" in b["what"]                            # no MuJoCo model in this synthetic snapshot


def test_closed_wall_is_no_with_the_first_blocking_cell():
    r = PQ.check_route(_snap(_room()))
    assert r["answer"] == "NO"
    b = r["blocked_at"]
    assert 2.9 <= b["x"] <= 3.1 and 0 < b["cell"][0] < 600 and b["clearance_m"] == 0.0


def test_obstacle_on_the_standoff_pose_is_no_and_the_cell_is_the_obstacle():
    occ = _room(wall_x=None)
    occ[195:206, 480:491] = True                                    # 11 x 11 cm block inside the chassis at the goal (5.0, 2.0)
    r = PQ.check_route(_snap(occ, truth=False))
    assert r["answer"] == "NO"
    b = r["blocked_at"]
    assert 480 <= b["cell"][0] <= 490 and 195 <= b["cell"][1] <= 205, b


def test_start_pose_inside_the_wall_buffer_is_no_with_the_start_as_the_first_blocked_pose():
    r = PQ.check_route(_snap(_room(wall_x=None), start=(0.38, 2.0, 0.0)))     # chassis tail at x = 0.085: 5.5 cm from the wall face, the shield needs 0.10 m (no dock near)
    assert r["answer"] == "NO", r
    b = r["blocked_at"]
    assert b["at_pose"][:2] == pytest.approx([0.38, 2.0], abs=0.02) and b["clearance_m"] < b["required_m"] == pytest.approx(0.10)


# ------------------------------------------------------------------------------------------------ the arm pass (the shield's second pass)
ARM_HULL = np.array([[-0.20, -0.77], [0.57, -0.77], [0.57, 0.27], [-0.20, 0.27]])       # robot-frame xy hull of both arms, counter-clockwise (extends 0.18 m to the left of the chassis, 0.28 m ahead)


def _arm_snap(occ, x_cells, z_low, top=0.90, **kw):
    """_room snapshot + a wall segment along the route's left side (y = 2.25 m up, x in `x_cells`, top `top`): the chassis box (y <= 2.086 at y = 2.0) clears it by 0.16 m, the arm hull does not."""
    occ = occ.copy()
    occ[225:240, x_cells[0]:x_cells[1]] = True
    hz = np.where(occ, 2.5, -np.inf)                                # the room walls: tall
    hz[225:240, x_cells[0]:x_cells[1]] = top
    snap = _snap(occ, **kw)
    snap["arms"] = dict(parts=[dict(name="left_arm_link0", poly=ARM_HULL, z_low=z_low), dict(name="right_arm_link0", poly=ARM_HULL, z_low=z_low)], hz=hz)
    return snap


def test_chassis_clears_a_wall_the_extended_arms_do_not_is_no_and_the_arm_is_named():
    base = _room(wall_x=None)
    r0 = PQ.check_route(_arm_snap(base, (200, 600), 0.70) | dict(arms=None))                 # same grid, chassis only (the old check): YES
    assert r0["answer"] == "YES" and r0["footprint"]["arms"] is None
    r = PQ.check_route(_arm_snap(base, (200, 600), 0.70))                                     # arms below the wall top, the wall runs to the stand-off
    assert r["answer"] == "NO", r
    b = r["blocked_at"]
    assert b["at_pose"][1] == pytest.approx(2.0, abs=0.3) and 2.0 <= b["y"] <= 2.5 and b["clearance_m"] < b["required_m"], b
    assert b["part"] in ("left_arm_link0", "right_arm_link0") and "arm hull" in r["why"], r["why"]      # the chassis box is 0.16 m clear of the wall: the arm is what blocks
    assert r["footprint"]["arms"]["z_low_m"] == {"left_arm_link0": 0.7, "right_arm_link0": 0.7} and r["footprint"]["x"] == FP["x"]
    assert {p["name"] for p in r["footprint"]["arms"]["parts"]} == {"chassis", "left_arm_link0", "right_arm_link0"}


def test_arms_above_the_wall_top_reach_over_it_and_the_route_is_yes():
    r = PQ.check_route(_arm_snap(_room(wall_x=None), (200, 600), 0.95))
    assert r["answer"] == "YES" and abs(r["length_m"] - 4.0) < 0.01, r


def test_a_short_wall_beside_the_route_makes_the_arms_detour_the_chassis_would_not():
    base = _room(wall_x=None)
    straight = PQ.check_route(_arm_snap(base, (250, 350), 0.70) | dict(arms=None))
    assert straight["answer"] == "YES" and abs(straight["length_m"] - 4.0) < 0.01
    r = PQ.check_route(_arm_snap(base, (250, 350), 0.70))
    assert r["answer"] == "YES" and r["length_m"] > 4.05, r                                   # bends south around the wall segment, back on the line at the stand-off
    assert r["margin_min_m"] >= -1e-9


def test_planner_import_failure_is_unavailable(monkeypatch):
    import builtins
    real = builtins.__import__

    def bad(name, *a, **k):
        if name == "world_model.v2.backends.house" and a and a[2] and "nav" in a[2]:
            raise ImportError("no nav")
        return real(name, *a, **k)
    monkeypatch.setattr(builtins, "__import__", bad)
    with pytest.raises(PlannerUnavailable):
        PQ.check_route(_snap(_room(wall_x=None)))


# ------------------------------------------------------------------------------------------------ worker / handler plumbing
class FakeSim:
    def __init__(self, with_occ=True):
        self.m = mujoco.MjModel.from_xml_string('<mujoco><worldbody><body pos="0 0 1"><freejoint/><geom size=".05"/></body></worldbody></mujoco>')
        self.d = mujoco.MjData(self.m)
        self.with_people = False
        self._pose = np.array([1.0, 2.0, 0.0])
        occ = _room(wall_x=None)
        self.occ = types.SimpleNamespace(occ=occ)
        self.occ_ctrl = types.SimpleNamespace(res=RES, x0=0.0, y0=0.0, occ=occ.copy(), edt=ndimage.distance_transform_edt(~occ) * RES) if with_occ else None
        self.fp = dict(FP)

    def pose(self):
        return self._pose


def _job():
    return dict(req=3, text="t", surface="worktop", standoff=dict(x=5.0, y=2.0, yaw=0.0, lift=0.0), rule="words", fp=FP, fp_source="test", cfg=CFG, docks=[[5.0, 2.0]])


def _wait(pq, pose=None, t=20.0):
    import time
    t0 = time.time()
    while time.time() - t0 < t:
        out = pq.take(pose)
        if out:
            return out[0]
        time.sleep(0.01)
    raise AssertionError("no reply")


def test_submit_copies_the_grid_and_runs_off_the_calling_thread():
    import threading
    seen = {}

    def planner(snap):
        seen["thread"] = threading.current_thread().name
        seen["grid"] = snap["grid"]
        return dict(answer="YES", length_m=1.0)
    sim = FakeSim()
    before = (sim.occ_ctrl.occ.copy(), sim.occ_ctrl.edt.copy())
    pq = PQ.PathQuery(planner)
    pq.submit(sim, _job())
    r = _wait(pq)
    assert r["type"] == "path_query_result" and r["answer"] == "YES" and r["req"] == 3 and r["surface"] == "worktop" and r["stale"] is False
    assert seen["thread"].startswith("pathwork") and seen["thread"] != threading.current_thread().name
    assert not np.shares_memory(seen["grid"].occ, sim.occ_ctrl.occ) and not np.shares_memory(seen["grid"].edt, sim.occ_ctrl.edt)
    seen["grid"].occ[:] = True
    assert (sim.occ_ctrl.occ == before[0]).all() and (sim.occ_ctrl.edt == before[1]).all()
    pq.close()


def test_stale_flag_follows_the_pose_since_the_snapshot():
    pq = PQ.PathQuery(lambda snap: dict(answer="YES"))
    pq.submit(FakeSim(), _job())
    assert _wait(pq, pose=[1.0, 2.0, 0.0])["stale"] is False
    pq.submit(FakeSim(), _job())
    assert _wait(pq, pose=[1.0 + PQ.STALE_POS_M + 0.01, 2.0, 0.0])["stale"] is True
    pq.submit(FakeSim(), _job())
    assert _wait(pq, pose=[1.0, 2.0, 0.2])["stale"] is True
    pq.close()


def test_planner_unavailable_and_errors_are_unknown_never_yes():
    def unavailable(snap):
        raise PlannerUnavailable("no planner here")

    def boom(snap):
        raise RuntimeError("x")
    for pl, why in ((unavailable, "no planner here"), (boom, "planner error")):
        pq = PQ.PathQuery(pl)
        pq.submit(FakeSim(), _job())
        r = _wait(pq)
        assert r["answer"] == "UNKNOWN" and why in r["why"]
        pq.close()
    pq = PQ.PathQuery(lambda s: dict(answer="YES"))
    pq.submit(FakeSim(with_occ=False), _job())                      # nothing to check against
    r = _wait(pq)
    assert r["answer"] == "UNKNOWN" and "no shield grid" in r["why"]
    pq.close()


class Session:
    """just enough of a PickSession for PickLink.pre_tick / status."""
    def proposals_pose(self):
        return None

    def state(self):
        return dict(status="idle", proposals=[])

    def cancel(self):
        pass


class Layout:
    standoffs = {"worktop": types.SimpleNamespace(x=5.0, y=2.0, yaw=0.0, lift=0.2)}


def _worker(scene="h5", layout=Layout, path=True, shield=True, pick=True):
    sim = FakeSim()
    sim.pick_layout = layout
    link = PLK.PickLink(Session(), path=PQ.PathQuery(lambda s: dict(answer="YES")) if path else None) if pick else None
    sh = types.SimpleNamespace(cfg=types.SimpleNamespace(fp_wall=dict(x=list(FP["x"]), y=list(FP["y"])), d_wall=0.1, d_wall_dock=0.01, dock_radius=0.8, loc_margin=0.0),
                               docks=[(5.0, 2.0)]) if shield else None
    return types.SimpleNamespace(sim=sim, pick=link, shield=sh, a=types.SimpleNamespace(scene=scene))


@pytest.mark.parametrize("kw,text,why", [
    (dict(pick=False), "worktop", "not a pick task"),
    (dict(), "the sofa", "no surface matches"),
    (dict(), "", "name a surface"),
    (dict(scene="nowhere"), "worktop", "no stand-off table"),
    (dict(layout=None), "worktop", "--pick-table"),
    (dict(layout=types.SimpleNamespace(standoffs={})), "worktop", "--pick-table"),
    (dict(path=False), "worktop", "no path checker"),
    (dict(shield=False), "worktop", "no shield"),
])
def test_handler_unknown_cases(kw, text, why):
    w = _worker(**kw)
    r = PRC.handle(w, dict(type="path_query", text=text, req=9))
    assert r["type"] == "path_query_result" and r["answer"] == "UNKNOWN" and r["status"] == "DONE" and why in r["why"] and r["req"] == 9
    if w.pick is not None:
        assert w.pick.q.qsize() == 0                                  # nothing was queued


def test_handler_interim_then_queue_and_busy():
    w = _worker()
    r = PRC.handle(w, dict(type="path_query", text="is the path to the worktop clear?", req=4))
    assert r["status"] == "PLANNING" and r["answer"] is None and r["surface"] == "worktop" and r["standoff"]["x"] == 5.0 and r["req"] == 4
    kind, job = w.pick.q.get_nowait()
    assert kind == "path" and job["fp"] == FP and job["cfg"] == CFG and job["docks"] == [[5.0, 2.0]] and "fp_wall" in job["fp_source"]
    w.pick.path._pending = 1
    r = PRC.handle(w, dict(type="path_query", text="worktop", req=5))
    assert r["answer"] == "UNKNOWN" and "still running" in r["why"] and w.pick.q.qsize() == 0
    w.pick.path._pending = 0
    assert PRC.handle(w, "garbage")["answer"] == "UNKNOWN"             # a non-dict message never raises


def test_pick_link_drains_the_path_job_on_the_sim_thread_call():
    w = _worker()
    PRC.handle(w, dict(type="path_query", text="worktop", req=6))
    w.pick.pre_tick(w.sim, True)                                     # the sim thread's drain
    r = _wait(w.pick.path)
    assert r["answer"] == "YES" and r["req"] == 6
    assert PRC.final_replies(types.SimpleNamespace(pick=None)) == []
