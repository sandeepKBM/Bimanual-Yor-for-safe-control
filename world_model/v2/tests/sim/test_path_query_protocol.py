"""path_query on the real h5 pick sim (NERO, --pick-table off): the handler matches a surface of the placement table, the sim thread snapshots a COPY of the shield
grid, the worker thread checks the route, the answer comes back; the live sim is never mutated.  A temporary obstacle cell in the COPIED grid turns the answer to NO.
No server, no VLM, no render (builds TeleopSim once: ~30 s)."""
import hashlib
import threading
import time
import types

import numpy as np
import pytest
from scipy import ndimage

from world_model.v2.backends.house.teleop import shield as SH
from world_model.v2.backends.house.teleop.sim import TeleopSim
from world_model.v2.backends.house.teleop.web import path_query as PQ
from world_model.v2.backends.house.teleop.web import pick_link as PLK
from world_model.v2.core.config import override
from world_model.v2.core.worlds import pick_placement as PD
from world_model.v2.runs.house.teleop.web import path_query as PRC


class Session:
    def proposals_pose(self):
        return None

    def state(self):
        return dict(status="idle", proposals=[])

    def cancel(self):
        pass


def _digest(sim):
    h = hashlib.sha1()
    for a in (sim.occ_ctrl.occ, sim.occ_ctrl.edt, sim.occ.occ, np.asarray(sim.d.qpos), np.asarray(sim.d.mocap_pos)):
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


@pytest.fixture(scope="module")
def world():
    with override(arms="nero"):
        sim = TeleopSim("h5", task="pick", pick_table="off", seed=0)
    cfg = SH.ShieldCfg()
    cfg.fp_wall = dict(x=list(PD.CHASSIS["x"]), y=list(PD.CHASSIS["y"]))                       # as the pick server (runs/house/teleop/web/server.py)
    cfg.d_wall_dock = PD.PICK_D_WALL_DOCK
    sh = SH.Shield(cfg, occ=sim.occ_ctrl, a_hw=sim.a_hw)
    sh.docks = [(so.x, so.y) for so in sim.pick_layout.standoffs.values()]
    seen = []

    def planner(snap):
        seen.append(threading.current_thread().name)
        return PQ.check_route(snap)
    link = PLK.PickLink(Session(), path=PQ.PathQuery(planner))
    w = types.SimpleNamespace(sim=sim, pick=link, shield=sh, a=types.SimpleNamespace(scene="h5"), threads=seen)
    yield w
    link.close()


def _ask(w, text, timeout=120.0):
    r = PRC.handle(w, dict(type="path_query", text=text, req=7))
    assert r["type"] == "path_query_result" and r["req"] == 7
    if r["status"] != "PLANNING":
        return r, r
    w.pick.pre_tick(w.sim, True)                                  # the sim thread's drain: snapshots the grid, hands the copy to the worker
    t0 = time.time()
    while time.time() - t0 < timeout:
        out = PRC.final_replies(w)
        if out:
            return r, out[0]
        time.sleep(0.05)
    raise AssertionError("no final path_query_result")


@pytest.mark.parametrize("text,surface", [("is the path to the worktop clear?", "worktop"), ("dining table", "dining")])
def test_standoff_reachable_from_the_spawn_is_yes_off_the_sim_thread(world, text, surface):
    sim, before = world.sim, _digest(world.sim)
    n = len(world.threads)
    interim, r = _ask(world, text)
    assert interim["status"] == "PLANNING" and interim["answer"] is None and interim["surface"] == surface
    assert r["status"] == "DONE" and r["answer"] == "YES" and r["surface"] == surface and r["stale"] is False
    st = sim.pick_layout.standoffs[surface]
    assert r["standoff"]["x"] == pytest.approx(st.x) and r["standoff"]["y"] == pytest.approx(st.y)
    assert r["length_m"] > 1.0 and r["min_clear_m"] >= 0.0 and r["margin_min_m"] >= -1e-9
    assert r["route"][0] == pytest.approx(sim.pose()[:2].tolist(), abs=0.01) and r["route"][-1] == pytest.approx([st.x, st.y], abs=0.01)
    assert r["required_clear_m"]["wall"] == pytest.approx(0.10) and r["people"]["included"] is False and "static-grid check" in r["note"]
    assert world.threads[n:] and all(t.startswith("pathwork") for t in world.threads[n:]) and threading.current_thread().name not in world.threads[n:]
    assert _digest(sim) == before and world.pick.q.qsize() == 0 and world.pick.status == "idle"      # the live sim is untouched, nothing was selected


def test_no_match_and_unknown_surface_are_unknown(world):
    _, r = _ask(world, "the sofa")
    assert r["answer"] == "UNKNOWN" and "no surface matches" in r["why"] and r["status"] == "DONE"


def test_adjacent_standoff_is_a_short_direct_route_and_a_blocked_cell_in_the_copy_is_no(world):
    sim = world.sim
    p0 = [float(v) for v in sim.pose()[:3]]
    sim.teleport_standoff("worktop_w")
    try:
        before = _digest(sim)
        _, r = _ask(world, "worktop")
        so_w, so_t = sim.pick_layout.standoffs["worktop_w"], sim.pick_layout.standoffs["worktop"]
        d_so = float(np.hypot(so_t.x - so_w.x, so_t.y - so_w.y))               # the stand-offs are on the same counter: a straight line east along it (0.87 m with worktop_w at u 7.40; the window is the old one, -0.05 / +0.15 m)
        assert r["answer"] == "YES" and d_so - 0.05 <= r["length_m"] <= d_so + 0.15, (d_so, r)
        # a temporary obstacle in the COPY: an 11 x 11 cell block inside the chassis at the worktop stand-off (robot-frame (0.0, -0.2))
        PRC.handle(world, dict(type="path_query", text="worktop", req=8))
        _, job = world.pick.q.get_nowait()
        snap = PQ.snapshot(sim, job)
        g = snap["grid"]
        st = sim.pick_layout.standoffs["worktop"]
        c, s = np.cos(st.yaw), np.sin(st.yaw)
        bx, by = st.x + c * 0.0 - s * (-0.2), st.y + s * 0.0 + c * (-0.2)
        ix, iy = int((bx - g.x0) / g.res), int((by - g.y0) / g.res)
        assert not g.occ[iy - 5:iy + 6, ix - 5:ix + 6].any()
        g.occ[iy - 5:iy + 6, ix - 5:ix + 6] = True
        g.edt[:] = ndimage.distance_transform_edt(~g.occ) * g.res
        r = PQ.check_route(snap)
        assert r["answer"] == "NO", r
        b = r["blocked_at"]
        assert ix - 5 <= b["cell"][0] <= ix + 5 and iy - 5 <= b["cell"][1] <= iy + 5, (b, ix, iy)
        assert "map cell" in b["what"] and b["clearance_m"] < b["required_m"]
        assert _digest(sim) == before and not world.sim.occ_ctrl.occ[iy, ix]          # the live grid does not hold the temporary cell
    finally:
        sim.teleport_base(*p0)


def test_house_cell_is_named_by_its_body(world):
    sim = world.sim
    g = sim.occ_ctrl
    snap = dict(grid=g, truth=sim.occ.occ, m=sim.m, d=sim.d)
    ys, xs = np.nonzero(sim.occ.occ)
    what = {PQ.what_occupies(snap, int(x), int(y))[0] for x, y in list(zip(xs, ys))[::max(1, len(xs) // 400)]}
    assert what <= {"wall", "door", "furniture", "house grid cell (source not identified)"} and ("wall" in what or "furniture" in what), what


def test_with_the_shield_reach_over_the_route_is_swept_with_the_arms_too(world):
    """job["reach"] (the pick server's ReachOver): the reply's footprint lists the chassis and both arm hulls at the current arm pose, with their live lowest z."""
    from world_model.v2.backends.house.teleop import reach_over as RO
    sim, sh = world.sim, world.shield
    p0 = sim.pose().copy()
    sh.reach = RO.ReachOver(sim)
    try:
        for text in ("is the path to the worktop clear?", "dining table"):
            _interim, r = _ask(world, text)
            assert r["answer"] in ("YES", "NO"), r
            fa = r["footprint"]["arms"]
            assert {p["name"] for p in fa["parts"]} == {"chassis", "left_arm_link0", "right_arm_link0"}, fa
            assert all(0.6 < z < 1.2 for z in fa["z_low_m"].values()), fa["z_low_m"]
            print(text, r["answer"], r.get("length_m"), r.get("margin_min_m"), r.get("why"), flush=True)
            if r["answer"] == "YES":
                assert r["margin_min_m"] >= -1e-9
    finally:
        sh.reach = None
        sim.teleport_base(*p0)
