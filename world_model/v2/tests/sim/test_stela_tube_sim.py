"""tests/sim/test_stela_tube_sim.py -- the run-time tube (USER 2026-12-15, STELA-style) in the sim: a synthetic straight wb_track reference of box_stand's swerve base (arms hold their pose), with the tube r the
planner would hand the follower (refs["tube"]).  SIMULATION ONLY; truth pose (no odometry error, ASSUMED); smokes on one scene, not rates.
  wide      a wide tube (1 m, nothing near): no flag, no slack, the base ends at the reference (same driver as without a tube)
  push      a lateral velocity kick inside a tube wide enough for the tracker: the base stays inside the tube, or the run ends with base_tube_exit (never a silent exit)
  exit      a tube thinner than the tracker's own error: base_tube_exit fires (a U flag) and the record names the exit
  probe     a believed slab on the route (not in the MJCF): base_clearance_low fires (the believed hull clearance < C_STOP_M; truth contact is detected, not prevented)
"""
import numpy as np
import pytest

from world_model.v2.backends import contents_specs as CS
from world_model.v2.backends.carry import carry as CR
from world_model.v2.core import base_box as BX
from world_model.v2.robots.yor_base import clearance_probe as CP

DT = CR.DT


def _ep():
    w = CS.build_world("box_stand")
    e = CR.CarryEpisode(w, base="swerve", goal_support="counter2")
    e.set_belief(float(e.truth0["contents_mass"]))
    e.run_phases([("hold", 0.4), ("move", (0, 0, 0.05), 1.0), ("hold", 0.5)])      # lift the box off the counter first (as tests/sim/test_carry_base.py)
    return e


def _refs(ep, dist=-0.30, T=3.0, r=None, lateral=0.0):
    """a min-jerk straight reference of `dist` m along the robot's +x (negative = backwards), both arms holding their current joints."""
    n = int(round(T / DT))
    u = np.linspace(0.0, 1.0, n + 1)
    s = 10 * u ** 3 - 15 * u ** 4 + 6 * u ** 5
    sd = (30 * u ** 2 - 60 * u ** 3 + 30 * u ** 4) / T
    x0, y0, yaw = ep.sb.pose()
    c, sn = np.cos(yaw), np.sin(yaw)
    base = np.column_stack([x0 + c * dist * s - sn * lateral * s, y0 + sn * dist * s + c * lateral * s, np.full(n + 1, yaw)])
    base_d = np.column_stack([c * dist * sd - sn * lateral * sd, sn * dist * sd + c * lateral * sd, np.zeros(n + 1)])
    refs = dict(base=base, base_d=base_d, box=BX.as_dict(BX.box_of(0.25)))
    for side in ("left", "right"):
        q = ep.d.qpos[ep.addr[side]].copy()
        refs[side] = np.tile(q, (n + 1, 1))
        refs[side + "_d"] = np.zeros((n + 1, 7))
    if r is not None:
        refs["tube"] = dict(r=np.full(n + 1, float(r)), rho=None, part="P2")
    return refs, T


def test_wide_tube_changes_nothing_and_records():
    ep = _ep()
    refs, T = _refs(ep, r=1.0)
    ep.run_phases([("wb_track", refs, T)])
    rec = ep.base_log[-1]
    assert ep.track["viol"] is None and rec["tube"]["n_slack_steps"] == 0 and rec["tube"]["exit"] is None
    assert rec["pos_err_m"]["max"] < 0.03 and rec["tube"]["dev_over_r_max"] < 0.05 and rec["tube"]["rho_max_m"] > 0.3     # rho: the geometric lever of the robot (MODEL)
    assert np.linalg.norm(np.array(rec["end"][:2]) - refs["base"][-1, :2]) < 0.02


def test_thin_tube_below_the_tracker_error_stops_with_tube_exit():
    ep = _ep()
    refs, T = _refs(ep, r=1e-4)            # 0.1 mm: below any tracker's error (a tube the planner would refuse: tube_too_thin; here it forces the stop)
    ep.run_phases([("wb_track", refs, T)])
    rec = ep.base_log[-1]
    assert rec["tube"]["exit"] is not None and ep.track["viol"] is not None
    assert "base_tube_exit" in str(ep.track["viol"]), ep.track["viol"]


def test_lateral_kick_stays_in_tube_or_stops():
    ep = _ep()
    refs, T = _refs(ep, r=0.06)
    dof = ep.m.jnt_dofadr[ep.m.joint("floating_base").id]
    yaw = ep.sb.pose()[2]
    fired = []

    def kick(e):
        if not fired and e.k * DT > 0.8:
            fired.append(e.k)
            e.d.qvel[dof + 0] += -np.sin(yaw) * 0.25
            e.d.qvel[dof + 1] += np.cos(yaw) * 0.25                                     # 0.25 m/s sideways
    ep.step_hooks.append(kick)
    ep.run_phases([("wb_track", refs, T)])
    ep.step_hooks.remove(kick)
    rec = ep.base_log[-1]
    t = rec["tube"]
    assert fired
    inside = t["dev_over_r_max"] <= 1.0 and t["exit"] is None
    stopped = t["exit"] is not None and "base_tube_exit" in str(ep.track["viol"])
    assert inside or stopped, (t, ep.track["viol"])


def test_believed_obstacle_on_the_route_trips_clearance_low():
    ep = _ep()
    refs, T = _refs(ep, dist=-0.30, r=1.0)
    x0, y0, yaw = ep.sb.pose()
    c, s = np.cos(yaw), np.sin(yaw)
    B = CP.Believed()
    gx, gy = x0 - c * 0.30 + 0.0, y0 - s * 0.30                                          # a believed slab across the reference end (a pretend obstacle, not in the MJCF: the stop reads the BELIEVED scene, never MuJoCo truth)
    B.add_box("pretend_wall", (gx - c * 0.15, gy - s * 0.15, 0.5), (0.05, 2.0, 1.0) if abs(c) > abs(s) else (2.0, 0.05, 1.0))
    ep.set_believed_scene(B)
    ep.run_phases([("wb_track", refs, T)])
    assert "base_clearance_low" in str(ep.track["viol"]), ep.track["viol"]
    assert ep.bmon.clear_min_m < CP.C_STOP_M


def test_trace_rows_are_training_data_and_module_offsets_match_the_model():
    from world_model.v2.robots.yor_base import drive as D
    from world_model.v2.robots.yor_base import swerve as SW
    ep = _ep()
    P = np.array([ep.d.xanchor[ep.m.joint(f"{n}_steer").id][:2] for n in SW.MODULES]) - ep.sb.pose()[:2]
    yaw = ep.sb.pose()[2]
    R = np.array([[np.cos(-yaw), -np.sin(-yaw)], [np.sin(-yaw), np.cos(-yaw)]])
    assert np.allclose(P @ R.T, np.array(BX.MODULE_OFFSETS_M), atol=2e-4)                  # core/base_box.MODULE_OFFSETS_M = the MJCF's module pivots in the robot frame
    refs, T = _refs(ep, r=1.0)
    ep.run_phases([("wb_track", refs, T)])
    tr = ep.base_log[-1]["trace"]
    assert tr["cols"] == list(D.TRACE_COLS) and tr["n"] == len(tr["rows"]) > 100 and all(len(r) == len(tr["cols"]) for r in tr["rows"])
    A = np.array(tr["rows"])
    c = {k: A[:, i] for i, k in enumerate(tr["cols"])}
    assert np.all(np.diff(c["t_s"]) > 0) and np.all(np.isfinite(A[:, 1:])) and c["load_kg"].min() > 0.0 and abs(tr["dt_s"] - D.TRACE_EVERY * DT) < 1e-12
    assert np.hypot(c["ref_x"][-1] - c["x"][-1], c["ref_y"][-1] - c["y"][-1]) < 0.05 and np.abs(c["steer_rate0"]).max() > 0.0


# ---- review 2026-12-15: items 2 (the planned configuration), 3 (a stop brakes along the path), 8 (the weld places the load) -------------------------
def _clocked_refs(ep, dist=-0.30, T=3.0, r=1.0, lateral=0.0):
    """_refs + the path-clock fields of hpp_plan.wb_refs (y_d, y_dd, lim_v, lim_a, s_t): the reference decelerates to rest inside the plan's limits, so the clock can brake on it."""
    refs, T = _refs(ep, dist=dist, T=T, r=r, lateral=lateral)
    n = len(refs["base"])
    yd = np.zeros((n, 17))
    yd[:, 0:3] = refs["base_d"]
    ydd = np.gradient(yd, DT, axis=0)
    refs.update(y_d=yd, y_dd=ydd, lim_v=np.r_[np.full(2, 0.3), 0.5, np.full(14, 2.0)], lim_a=np.r_[np.full(2, 0.25), 0.5, np.full(14, 10.0)], s_t=np.linspace(0.0, 1.0, n), part="P2")
    return refs, T


def _speed(ep):
    dof = ep.m.jnt_dofadr[ep.m.joint("floating_base").id]
    return float(np.hypot(*ep.d.qvel[dof:dof + 2]))


def test_a_tube_exit_brakes_along_the_path_and_ends_the_drive():
    ep = _ep()
    refs, T = _clocked_refs(ep, dist=-0.60, T=6.0, r=1.0)
    refs["tube"]["r"][int(round(2.0 / DT)):] = 1e-4                      # the tube closes at t = 2 s, when the base moves at ~0.15 m/s: the exit fires in motion
    k0 = ep.k
    ep.run_phases([("wb_track", refs, T), ("hold", 0.5)])
    rec = ep.base_log[-1]
    assert rec["stop_req"] is not None and rec["stop_req"]["kind"] == "base_tube_exit" and "base_tube_exit" in str(ep.track["viol"])
    assert (ep.k - k0) * DT < T - 0.2, "the drive must END at the stop, not run to the end of the plan (the remaining phases are dropped)"
    assert ep._wb_rest["u_stop"] is not None and ep._wb_rest["r_end"] == 0.0                       # the path clock came to rest (r_goal = 0 until r = 0)
    assert _speed(ep) < 0.005                                                                       # the base is (nearly) at rest at the end of the piece, not still moving at the exit speed
    assert ep._wb_rest["tau_end"] < T - 0.2 and ep.stop_log[-1]["mode"] == "wb_path" and ep.stop_log[-1]["u_stop"] == "base_tube_exit"


def test_clearance_low_brakes_along_the_path_and_sets_the_period_from_the_plan():
    ep = _ep()
    refs, T = _clocked_refs(ep, dist=-0.40, T=4.0, r=1.0)
    refs["tube"]["v_point_max"] = 0.54                                                               # plan point speed -> a 1-step check period (CP.query_period)
    x0, y0, yaw = ep.sb.pose()
    c, s = np.cos(yaw), np.sin(yaw)
    B = CP.Believed()
    gx, gy = x0 - c * 0.40, y0 - s * 0.40
    B.add_box("pretend_wall", (gx - c * 0.15, gy - s * 0.15, 0.5), (0.05, 2.0, 1.0) if abs(c) > abs(s) else (2.0, 0.05, 1.0))
    ep.set_believed_scene(B)
    ep.run_phases([("wb_track", refs, T)])
    rec = ep.base_log[-1]
    assert rec["clearance_query_every"] == 1 and ep.clearance_probe.query_every == 1
    assert rec["stop_req"] is not None and rec["stop_req"]["kind"] == "base_clearance_low" and ep._wb_rest["u_stop"] is not None
    assert _speed(ep) < 0.005 and ep._wb_rest["tau_end"] < T - 0.1


def test_weld_places_the_load_on_the_posed_claws():
    ep = _ep()
    m = ep.m
    sc = __import__("mujoco").MjData(m)
    sc.qpos[:], sc.qvel[:] = ep.d.qpos, 0.0
    i = ep.weld_id["left"]
    b1, b2 = int(m.eq_obj1id[i]), int(m.eq_obj2id[i])
    assert ep.d.eq_active[i] and b2 == int(ep.obj)
    def rel(d):
        R1 = d.xmat[b1].reshape(3, 3)
        return R1.T @ (d.xpos[b2] - d.xpos[b1])
    live = rel(ep.d)
    for s_ in ("left", "right"):
        sc.qpos[ep.addr[s_]] = ep.d.qpos[ep.addr[s_]] + np.array([0.0, 0.3, 0.0, 0.0, 0.0, 0.0, 0.0])      # pose the arms elsewhere (joint 2 by 0.3 rad)
    __import__("mujoco").mj_kinematics(m, sc)
    assert np.linalg.norm(rel(sc) - live) > 0.05                                                    # without the weld the free load stays behind the moved claw (the bug)
    assert CP.weld_place(m, sc, ep, set(int(b) for b in ep.carried))
    assert np.allclose(rel(sc), live, atol=2e-3)                                                    # with it the load sits where the weld holds it relative to the claw (2 mm: the sim's weld is soft)
    assert np.linalg.norm(sc.xpos[b2] - ep.d.xpos[b2]) > 0.05                                       # and it moved with the claw


def test_sweep_places_the_load_at_the_planned_pose_not_its_rest_pose():
    from world_model.v2.backends import base_sweep as BSW
    w = CS.build_world("box_stand")
    ep = BSW._episode(w)
    j = [j for j in range(ep.m.njnt) if int(ep.m.jnt_bodyid[j]) == int(ep.obj) and ep.m.jnt_type[j] == 0][0]
    a = ep.m.jnt_qposadr[j]
    rest = ep.d.qpos[a:a + 7].copy()
    p0 = BSW.start_pose(w)
    qh = BSW.hold_q(w)
    only_load = lambda m, g1, g2: int(m.body_rootid[m.geom_bodyid[g1]]) == int(m.body_rootid[m.body("base").id])      # skip every robot pair: the minimum is the load's own
    xyzw = np.r_[rest[:3], rest[4:7], rest[3]]
    d_rest = BSW.sweep(w, [(0, *p0)], q_hold=qh, clearance_min=1.0, skip_pair=only_load)["min_dist"]
    lifted = xyzw.copy()
    lifted[2] += 0.15
    d_lift = BSW.sweep(w, [(0, *p0)], q_hold=qh, clearance_min=1.0, skip_pair=only_load, load_pose_per_pose=[lifted])["min_dist"]
    d_same = BSW.sweep(w, [(0, *p0)], q_hold=qh, clearance_min=1.0, skip_pair=only_load, load_pose_per_pose=[xyzw])["min_dist"]
    assert abs(d_same - d_rest) < 2e-3                                                              # the planned pose = the rest pose: the same distance
    assert d_lift > d_rest + 0.12                                                                   # lifted 15 cm: the load-vs-world distance follows the PLANNED pose (a rest-pose sweep would not change)
