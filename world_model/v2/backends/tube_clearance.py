"""backends/tube_clearance.py -- the planner's tube data for the base-drive parts of an HPP solution (USER 2026-12-15, STELA-style).  SIMULATION ONLY.

The run-time obstacle problem is a planning problem: for every knot of G0 / P2 the exact planned clearance d_plan (robot incl. BOTH ARMS at that knot's joint values, the base at that knot's pose, the welded load on P2
or the crate as an obstacle on G0) against the scene the plan is made on, then r = d_plan - CLEARANCE_MIN - e_arm (planners/hpp_plan.tube_radius), with e_arm = the MEASURED arm-track card's travel-leg deviation
(the same number m_move_fixed reads: robots/nero_arm/arm_track_card).  The levels of v_allow are the base card's MEASURED path_dev.dev_max_m per command level (backends/base_route: key loaded:<task>/<cmd> on the
carry part, arms/<cmd> on G0).  planners/hpp_goal_planner calls hpp_plan.attach_tube(sol, make_clearance_fn(...), arm_deviation(), levels(...), CLEARANCE_MIN, map_error_m) which stores the tube in sol; hpp_plan.time_part turns it into the path-varying speed limit.

Distance routine = backend.sweep at ONE pose (base_sweep: convex-hull GJK of every robot geom vs every world geom; geom_world: the same on the GROWN set scene), the one the plan's route check uses.
Per knot the sweep poses the FULL planned configuration (2026-12-15 review): base pose, both arms, and on a carry part the load at HPP's planned crate pose (sweep load_pose_per_pose), not at its rest pose carried
rigidly with the base.  Every HPP waypoint is evaluated (one batched sweep per support-skip combination).  MODEL gaps (reported): the lift is held 0 by every HPP part (a part whose lift is not 0 raises PlanRefused);
the load vs its OWN start / goal support is skipped only for the knots whose crate is within SUPPORT_NEAR_M of the part's first / last crate position.
"""
from __future__ import annotations

import numpy as np

from world_model.v2.backends import base_route as BR
from world_model.v2.core import base_box as BX
from world_model.v2.core.types import PlanRefused

CARRY_PARTS = ("P1", "P2", "P3")     # = planners/hpp_plan.CARRY_PARTS (backends/ may not import planners/; tests/fast/test_stela_tube.py keeps the copies equal)
D_CAP_M = 1.0     # MODEL m: the sweep reports distances up to this (clearance_min passed to the sweep)


def arm_deviation(card_path=None):
    """-> (e_arm_m, tag): the MEASURED arm-track card's travel-leg deviation (the m_move_fixed number).  Raises PlanRefused(missing_card) when the card is not readable (fail closed)."""
    from world_model.v2.robots.nero_arm import arm_track_card as ATC
    card, why = ATC.load()
    if card is None:
        raise PlanRefused(f"tube: {why}", reason="missing_card", part="P2", detail=str(why))
    return float(ATC.margins(card)["travel"]), f"MEASURED {ATC.ARM_TRACK_CARD} travel-leg deviation (max over n)"


def arm_hold(part, card_path=None):
    """-> (e_hold_m or None, tag): the MEASURED arm hold deviation for `part` where the planned arms are still (robots/nero_arm/arm_track_card.hold_margin); None = no card / no entry: the travel deviation
    (arm_deviation) then applies at every knot."""
    from world_model.v2.core import results as RES
    from world_model.v2.robots.nero_arm import arm_track_card as ATC
    path = card_path if card_path is not None else RES.ARM_HOLD_CARD
    v, why = ATC.hold_margin(part, path)
    return v, (f"MEASURED {path} (max over n runs; {part})" if v is not None else why)


def arm_geom_dev(ep, t=None, detail=False):
    """MODEL [m]: the arm collision geoms' largest hull-point displacement between FK(q actual) and FK(q commanded) at the ACTUAL base pose (the quantity of the arm-track card, robots/nero_arm/arm_track_card), both arms;
    t = the command time (default ep.k * DT).  What the arm tracker leaves between the planned and the real arm at this instant (still arms: a hold error; moving arms: the tracking lag)."""
    import mujoco
    from world_model.v2.core.types import DT
    from world_model.v2.robots.nero_arm import clearance as CL
    m, d = ep.m, ep.d
    d2 = mujoco.MjData(m)
    d2.qpos[:] = d.qpos
    tt = ep.k * DT if t is None else float(t)
    for sd in ("left", "right"):
        d2.qpos[ep.addr[sd]] = np.asarray(ep._cmd(sd, tt), float)
    mujoco.mj_kinematics(m, d2)
    best, who = 0.0, None
    for g in range(m.ngeom):
        nm = m.geom(g).name or ""
        if not nm.startswith(("left_arm_", "right_arm_")) or not (m.geom_contype[g] | m.geom_conaffinity[g]):
            continue
        P = CL._hull_pts(m, g)[0]
        Wa = P @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
        Wb = P @ d2.geom_xmat[g].reshape(3, 3).T + d2.geom_xpos[g]
        v = float(np.linalg.norm(Wa - Wb, axis=1).max())
        if v > best:
            best, who = v, g
    if not detail:
        return best
    near = None                                                       # the distance of the worst geom to the carried bodies (crate, contents) [m], capped at 0.5
    if who is not None:
        near = 0.5
        for gc in range(m.ngeom):
            if int(m.geom_bodyid[gc]) in getattr(ep, "carried", ()) and (m.geom_contype[gc] | m.geom_conaffinity[gc]):
                near = min(near, float(mujoco.mj_geomDistance(m, d, who, gc, 0.5, np.zeros(6))))
    return best, (None if who is None else m.geom(who).name), near


def card_levels(task, part, card_path=None):
    """-> {cmd: dict(e_m, R_m, n, lat_max_m, yaw_max_deg, dev_max_m, off_max_m, src, key)}: the MEASURED base end-error card entries of the part's levels (base_route's validity rules: a missing / invalid /
    malformed entry is left out).  Carry parts (key loaded:<task>/<cmd>): ONLY commands <= core/base_box.ROUTE_CMD (USER 2026-12-04 "Always 0.1": a loaded drive is never faster than 0.1, so v_allow of a
    loaded part never exceeds it).  G0 (unloaded, key tucked/<cmd>): every grid command (its own levels).
    e_m = the tube's deviation measure |dxy| + R |dyaw| (xy distance from the reference + the yaw lever, R = the card's own lever path_R_m, MODEL: the largest horizontal distance of the swept robot / load geoms
    from the base rotation centre): the card's off_max_m (max over n runs of the max over route steps of |dxy_to_nearest_planned_pose| + |dyaw| R); the older `dev_max_m` (lat + |dyaw| R, lateral = perpendicular to the
    route only) when a card has no off_max_m.  Both are MEASURED max over n, not bounds.  The card keeps lat_max_m and yaw_max_deg separately (max over n each): their sum lat + R yaw is an upper bound of dev."""
    out = {}
    for x in BX.CARD_GRID:
        if part in CARRY_PARTS and x > BX.ROUTE_CMD + 1e-9:
            continue
        if part == "G0":
            m, _, src = BR.pre_tracking_margin("tucked", x, card_path)
            ent = None if m is None else BR._read_card(src)["per"][f"tucked/{BR._g(x)}"]
        else:
            m, _, src = BR.carry_tracking_margin(x, task, None, card_path)
            ent = None if m is None else BR._loaded_entry(x, task, None, card_path)[0]
        if ent is None:
            continue
        pd = ent["path_dev"]
        e = float(pd.get("off_max_m", pd["dev_max_m"]))
        out[float(x)] = dict(e_m=e, R_m=float(pd["R_m"]), n=int(pd["n"]), lat_max_m=float(pd["lat_max_m"]), yaw_max_deg=float(pd["yaw_max_deg"]), dev_max_m=float(pd["dev_max_m"]),
                             off_max_m=float(pd.get("off_max_m", float("nan"))), src=str(src), key=f"{'tucked' if part == 'G0' else 'loaded:' + task}/{BR._g(x)}")
    if part in CARRY_PARTS:                                            # the low-speed loaded levels: their own card per task; a missing file / key = the level is not available (fail closed, no error)
        from world_model.v2.core import results as RES
        low = card_path or RES.base_end_error_lowspeed_card(task)
        for x in BX.TUBE_LOW_GRID:
            if low is None or not __import__("os").path.exists(str(low)):
                break
            m, _, src = BR.carry_tracking_margin(x, task, None, low)
            ent = None if m is None else BR._loaded_entry(x, task, None, low)[0]
            if ent is None:
                continue
            pd = ent["path_dev"]
            out[float(x)] = dict(e_m=float(pd.get("off_max_m", pd["dev_max_m"])), R_m=float(pd["R_m"]), n=int(pd["n"]), lat_max_m=float(pd["lat_max_m"]), yaw_max_deg=float(pd["yaw_max_deg"]),
                                 dev_max_m=float(pd["dev_max_m"]), off_max_m=float(pd.get("off_max_m", float("nan"))), src=str(src), key=f"loaded:{task}/{BR._g(x)}")
    if not out:
        raise PlanRefused(f"tube: no valid base-card level for {task} {part}", reason="missing_card", part=part)
    return out


def levels(task, part, card_path=None, rho=None):
    """-> [(cmd, e_m)] of card_levels (the envelope's table).  e = lat_max_m + rho * yaw_max (rad) from the card's SEPARATE maxima (MEASURED, n stated in card_levels; max over n each, so the sum is an upper bound of any
    |dxy| + rho |dyaw| over those runs), rho = the lever the RUN uses (run_lever: max(card R, the geometry's lever)); rho None = the card's own R (the lever of its levels)."""
    cl = card_levels(task, part, card_path)
    r_ = max(v["R_m"] for v in cl.values()) if rho is None else float(rho)
    return [(c, float(v["lat_max_m"]) + r_ * float(np.radians(v["yaw_max_deg"]))) for c, v in sorted(cl.items())]


def drift_model_file():
    """the fitted base-drift regression's path (core/results.base_drift_model_file) when the file exists, else None."""
    from world_model.v2.core import results as RES
    f = RES.base_drift_model_file()
    return f if __import__("os").path.exists(f) else None


def error_model(task, part, card_path=None, rho=None, path_xyyaw=None, load_kg=None, box=None):
    """the tracking-error source of the tube for (task, part): e(v) of hpp_plan.  THE swap point (one function): when core/config tube_error_model names "regression" (default "card"; USER 2026-12-15: a results file's
    existence never switches the model) and the fitted regression file exists (backends/base_drift_model: dev on the plan-side features, upper
    bound by split conformal over held-out drives) and covers (task, part), its DriftEnvelope; else the EnvelopeError of the MEASURED card levels measured with the run's lever `rho` (fail closed: no card = missing_card).
    card_path forces the card.  rho = the run's lever (run_lever: max(card R, the geometry's lever)): the regression's dev is measured with the run's own lever per drive, so it ignores it.  path_xyyaw (N, 3): the
    part's planned base poses (x, y, yaw), the regression's geometry; None = the worst geometry of its training data.  load_kg None = its largest trained load.  box = the plan's command box (core/base_box.CommandBox
    or its dict): its yaw rate and accelerations at the speed asked follow the planner whole-box rule (planners/hpp_plan._Lims.mult: the plan box limited to box_of(v)), see base_drift_model.DriftEnvelope; None = box_of(ROUTE_CMD).  A fitted file that cannot be read is not used
    (the card answers)."""
    from world_model.v2.core import tube_error as TE
    from world_model.v2.core.config import config
    f = None if card_path is not None or part not in CARRY_PARTS or config().tube_error_model != "regression" else drift_model_file()      # USER 2026-12-15: the model is NAMED in the config; a file's existence never switches it
    if f is not None:
        try:
            from world_model.v2.backends import base_drift_model as DM
            M = DM.load(f)
            if M.covers(task, part):
                return M.envelope(part, None if path_xyyaw is None else DM.path_geometry(path_xyyaw), load_kg, box)
        except Exception:  # noqa: BLE001  -- an unreadable / mismatching model file: the card envelope
            pass
    return TE.EnvelopeError(levels(task, part, card_path, rho))


DRIVE_PARTS = ("G0", "P2")      # the parts that move the base; they share HPP's one "move" env


def drive_levels(task, cmd=None):
    """-> the speed LEVELS (m/s) the planner may try, FASTEST FIRST: the levels of P2's error model (the card's loaded levels by default) at or below `cmd` (None = all).  A level is a speed cap whose tube error e(level) the
    plan is made for (hpp_problem drift grow, planners/hpp_goal_planner level loop)."""
    lv = sorted({float(c) for c, _ in error_model(task, "P2").levels}, reverse=True)
    return [c for c in lv if cmd is None or c <= float(cmd) + 1e-9]


def hpp_drift_e(task, level):
    """-> (e [m], dict(part -> e)): the HORIZONTAL drift bound HPP's "move" env grows its obstacles by at speed `level`: the largest e(level) over the parts that share that env (G0, P2), each from `error_model` with the
    card's lever R (rho None) = RHO_run when the part's points lie within that lever of the base axis (run_geometry measures the run's lever and the tube takes max(card R, geometry); the plan reports that check).  MEASURED
    (card envelope) unless the config names the regression."""
    per = {p: float(error_model(task, p).e_of(float(level))) for p in DRIVE_PARTS}
    return max(per.values()), per


def lever(task, part, card_path=None):
    """-> R_m: the card's lever (max over its levels)."""
    return max(v["R_m"] for v in card_levels(task, part, card_path).values())


ARM_SWEEP_SAMPLES = 24     # ASSUMED (= robots/yor_base/clearance_probe.ARM_SWEEP_SAMPLES): knots of a part at which the lever of the geometry is measured


def run_geometry(backend, world, task, name, part, card_path=None):
    """-> dict(rho, rho_geo, rho_card, arm_lever (14,)): the run's lever and the per-joint arm levers of the PLANNED geometry (both arms at ARM_SWEEP_SAMPLES knots, the load at HPP's planned crate pose on a carry part).
    rho = max(the card's lever R, the geometry's lever): the SAME rule drive.BaseDriver.start_track uses at run time (max(rho_geo, plan rho)).  arm_lever[j] = the largest distance from joint j's axis to any point
    distal to it (claw and riding load included) over those knots (MODEL, sampled): the Lipschitz constant of any distal point in that joint's angle (hpp_plan between-knot bound).  Left joints 1..7, then right."""
    q = np.asarray(part["q"], float)
    ks = np.unique(np.linspace(0, len(q) - 1, min(len(q), ARM_SWEEP_SAMPLES)).round().astype(int))
    r = backend.sweep(world, *_poses(name, part, ks), clearance_min=D_CAP_M, load_rides=(name in CARRY_PARTS), want_lever=True, **_load_kw(name, part, ks))
    card = lever(task, name, card_path)
    jl = np.r_[np.asarray(r["joint_levers"]["left"], float), np.asarray(r["joint_levers"]["right"], float)]
    return dict(rho=max(card, float(r["lever_m"])), rho_geo=float(r["lever_m"]), rho_card=float(card), arm_lever=jl)


def run_lever(backend, world, task, name, part, card_path=None):
    """-> RHO_run [m] (run_geometry's rho)."""
    return run_geometry(backend, world, task, name, part, card_path)["rho"]


SUPPORT_NEAR_M = 0.10      # ASSUMED m: the load's own start / goal support is left out of the clearance only for the knots whose crate is within this distance (xy) of the part's first / last crate position


def _is_support_geom(name, support):
    """exact match of a world geom to the support entity `support` (TaskDef.start_support / goal_support): the geom `support` itself or its parts `support_part<N>` (scene builder naming).  'counter' does NOT match
    'counter2' or 'counter2_part3'."""
    import re
    return bool(support) and (name == support or re.fullmatch(re.escape(support) + r"_part\d+", name or "") is not None)


def _support_skip(task, start=False, goal=False):
    """skip_pair of the carry part: the load vs the geoms of its OWN start support (when `start`) / goal support (when `goal`), matched exactly (_is_support_geom).  MODEL: a load at the end of the part rests on or is
    being lifted off / put onto that surface, so its distance to it is ~0 by construction there; the caller sets start / goal only for the knots within SUPPORT_NEAR_M of the part's ends.  Every other pair counts."""
    from world_model.v2.core import tasks as TK
    t = TK.task(task)
    names = tuple(n for n, on in ((t.start_support, start), (t.goal_support, goal)) if n and on)
    if not names:
        return None

    def skip(m, g1, g2):
        root = int(m.body_rootid[m.jnt_bodyid[m.joint("floating_base").id]])
        if int(m.body_rootid[m.geom_bodyid[g1]]) == root:
            return False                                               # a robot geom: every robot pair counts
        gn = m.geom(g2).name or ""
        return any(_is_support_geom(gn, n) for n in names)
    return skip


def _poses(name, part, idx):
    """-> (poses, kwargs-free sweep args): one pose per knot index, q_hold = the first knot's arms (replaced per pose), q_per_pose."""
    q = np.asarray(part["q"], float)
    if np.abs(q[:, 3]).max() > 1e-4:
        raise PlanRefused(f"tube: {name} has the lift at {float(np.abs(q[:, 3]).max()):.4f} m; the sweep model has no lift joint (it is 0 in every HPP part)", reason="tube_lift_unsupported", part=name)
    arms = [{"left": q[i, 4:11], "right": q[i, 11:18]} for i in idx]
    return [(int(k), float(q[i, 0]), float(q[i, 1]), float(q[i, 2])) for k, i in enumerate(idx)], arms[0]


def _load_kw(name, part, idx):
    """the sweep kwargs of the knots idx: q_per_pose and, on a carry part, the planned crate pose of each knot (HPP's hpp_q crate entries)."""
    q = np.asarray(part["q"], float)
    kw = dict(q_per_pose=[{"left": q[i, 4:11], "right": q[i, 11:18]} for i in idx])
    if name in CARRY_PARTS:
        kw["load_pose_per_pose"] = [np.asarray(part["hpp_q"], float)[i, -7:] for i in idx]
    return kw


def make_clearance_fn(backend, world, task, load_margin=0.0, vertical=None):
    """clearance_fn(name, part, i) for hpp_plan.attach_tube, with .many(name, part, idxs) -> d array and .pairs(name, part, idxs) -> per knot (d (m,), h (m,), names (m,)): one batched sweep per support-skip
    combination over the FULL planned configuration (base pose, both arms and on a carry part the load at HPP's planned crate pose) vs every world geom, EVERY pair within D_CAP_M with its horizontal normal part h
    (base_sweep want_pairs).  The load vs its OWN start / goal support is left out only for the knots within SUPPORT_NEAR_M of the part's ends (the planned contacts: _support_skip).
    world = the scene the distances are measured in: on a set (run3_geo) the GROWN sim world (geom_world.grown_world(gw), every member of the measured set lies inside it), so d is a lower bound of the
    member worlds' distances with no subtracted scalar; load_margin = geom_world.load_margin(gw) [m] (MODEL: the member crates' pose / size spread beyond the grown crate) is subtracted from the pairs
    that involve the crate (base_sweep load_margin); 0 on a true scene.  vertical = (G, h_floor) or None: base_sweep's vertical_ref (the second separating direction u = e_z)."""
    def run(name, part, idxs, want_pairs):
        idx = np.asarray(list(idxs), int)
        d = np.empty(len(idx))
        pl = [None] * len(idx)
        flags = np.zeros((len(idx), 2), bool)
        if name in CARRY_PARTS:
            c = np.asarray(part["hpp_q"], float)[:, -7:-5]
            flags[:, 0] = np.linalg.norm(c[idx] - c[0], axis=1) <= SUPPORT_NEAR_M
            flags[:, 1] = np.linalg.norm(c[idx] - c[-1], axis=1) <= SUPPORT_NEAR_M
        for fs in {tuple(f) for f in flags}:
            sel = np.where((flags == np.array(fs)).all(axis=1))[0]
            ii = idx[sel]
            poses, hold = _poses(name, part, ii)
            r = backend.sweep(world, poses, q_hold=hold, clearance_min=D_CAP_M, load_rides=(name in CARRY_PARTS), want_pairs=want_pairs, load_margin=float(load_margin), vertical_ref=vertical,
                              skip_pair=_support_skip(task, *fs) if name in CARRY_PARTS else None, **_load_kw(name, part, ii))
            by = r["by_segment"]
            d[sel] = [float(by.get(k, D_CAP_M)) for k in range(len(ii))]
            if want_pairs:
                for k, j in enumerate(sel):
                    L = r["pairs"].get(k, [])
                    pl[j] = (np.array([p[0] for p in L], float), np.array([p[1] for p in L], float), [(p[2], p[3]) for p in L])
        return pl if want_pairs else d

    def many(name, part, idxs):
        return run(name, part, idxs, False)

    def pairs(name, part, idxs):
        return run(name, part, idxs, True)

    def f(name, part, i):
        return float(many(name, part, [i])[0])
    f.many, f.pairs = many, pairs
    return f
