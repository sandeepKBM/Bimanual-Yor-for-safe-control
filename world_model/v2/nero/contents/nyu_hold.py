"""nyu_hold.py -- hold poses of the contents scenes (tray / box with side tabs) for the NYU gripper (11-03 grasp-geometry fix).

The AgileX capture (results/.../capture.json) came from the pan Episode's pre-grasp IK with the AgileX TCP (ee_grasp_z 0.120): the NYU jaws overlapped
the object / world at those poses.  Here the hold pose is re-solved for the NYU TCP (nyu_gripper.EE_GRASP_Z, 40 % of pivot-to-tip):
  * ee_grasp site on obj_grasp_left / obj_grasp_right, approach from the SIDE (left -y, right +y, as before), jaw closing axis = world z;
  * jaws set so the inner gap at the TCP = tab thickness + 2 x GRASP_CLEARANCE_M (gripper.opening_for_width);
  * among converged IK solutions: clearance >= CLEARANCE_MIN (5 mm, ASSUMED) of every robot geom against the world, against the object (arm links and the
    OTHER gripper; each welded gripper vs the object is exempt, see weldcontact) and left vs right arm, at the grasp pose AND the 5 cm lift pose; then the
    largest joint-limit margin.
Result file: contents/capture_nyu.json (same layout as capture.json["pot"], cached separately from the earlier capture.json, which nothing loads any more).
    python -m world_model.v2.nero.contents.nyu_hold --write
"""
from __future__ import annotations

import json
import pathlib

import mujoco
import numpy as np

from .. import config as C
from .. import gripper as G
from .. import clearance as CL
from ..ik import ArmIK
from ..democ import kin as K
from ..pan import scene as PS
from . import scenes as SC
from . import envelope as E

CAP_NYU = pathlib.Path(__file__).resolve().parent / "capture_nyu.json"
APPROACH = {"left": np.array([0.0, -1.0, 0.0]), "right": np.array([0.0, 1.0, 0.0])}
JAW = np.array([0.0, 0.0, 1.0])
LIFT = 0.05
# 11-03 jaw/body fix (contents tabs only; the pot keeps gripper.TCP_FRAC and its opening):
SHIFT_M = 0.055         # ASSUMED: ee_grasp site sits this far OUTSIDE the tab centre, along -approach, so the tab lies in the distal part of the pads and the closed jaw
                        # tips stop short of the object body (grasp depth = EE_GRASP_Z + SHIFT_M; tray needs >= 0.053: 0.045 left the tips 2.8 mm inside the rim).  Old value 0.0 (site on the tab centre).
BODY_CLEAR_MIN = 0.005  # ASSUMED (= CL.CLEARANCE_MIN): every jaw / palm geom of a welded gripper vs the object BODY geoms (tab_* excluded)
JAW_Z_FAR = 0.2110      # MEASURED nyu_gripper.JAW_TIP_Z_OPEN_M: deepest point of the pad region the tab can reach (gap is checked up to here)


def _model(world, base_pose=None):
    """compiled model + data of `world`.  base_pose=(dx, dy, dyaw_deg): the robot base moved relative to its nominal pose BY A SPEC EDIT of body "base" (pos, quat):
    T' = Trans(dx, dy) . Rot_z(dyaw about the base geometry centre BS.base_geometry()[0]) . T0 (world frame; MODEL, as the 11-20 grasp search).  None = nominal."""
    if base_pose is None:
        m = PS.apply_sim_defaults(SC.build_spec(world).compile())
    else:
        m = _moved_model(world, base_pose)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    return m, d


def _qz(deg):
    a = np.deg2rad(deg) / 2
    return np.array([np.cos(a), 0.0, 0.0, np.sin(a)])


def _qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2, w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def _moved_model(world, base_pose):
    from ..base import scene as BS
    dx, dy, dyaw = (float(v) for v in base_pose)
    m0 = PS.apply_sim_defaults(SC.build_spec(world).compile())
    bid = m0.body("base").id
    assert int(m0.body_parentid[bid]) == 0, "body 'base' is not a child of the world body"
    p0, q0 = m0.body_pos[bid].copy(), m0.body_quat[bid].copy()
    c = np.asarray(BS.base_geometry()[0], float)[:2]
    a = np.deg2rad(dyaw)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    p = p0.copy()
    p[:2] = c + R @ (p0[:2] - c) + np.array([dx, dy])
    spec = SC.build_spec(world)
    b = spec.body("base")
    b.pos = p.tolist()
    b.alt.type = mujoco.mjtOrientation.mjORIENTATION_QUAT
    b.quat = _qmul(_qz(dyaw), q0).tolist()
    return PS.apply_sim_defaults(spec.compile())


def _grasp_norm(grasp):
    """grasp (None | dict | object with side / roll_deg / pitch_deg, duck-typed) -> (side, roll_deg, pitch_deg) or None when it is the default
    (side "same", roll None, pitch 0).  side in {"same", "swap"}, roll_deg in {None, 0, 180}."""
    if grasp is None:
        return None
    g = (lambda k, dflt: grasp.get(k, dflt)) if isinstance(grasp, dict) else (lambda k, dflt: getattr(grasp, k, dflt))
    side, roll, pitch = g("side", "same"), g("roll_deg", None), g("pitch_deg", 0.0)
    roll = None if roll is None else int(round(float(roll)))
    pitch = 0.0 if pitch is None else float(pitch)
    if side not in ("same", "swap"):
        raise ValueError(f"grasp side {side!r}: expected 'same' or 'swap'")
    if roll not in (None, 0, 180):
        raise ValueError(f"grasp roll_deg {roll!r}: expected None, 0 or 180")
    if side == "same" and roll is None and pitch == 0.0:
        return None
    return (side, roll, pitch)


def _base_pose_norm(base_pose):
    return None if base_pose is None else tuple(float(v) for v in base_pose)


def hold_opening(w=SC.TAB_Z, shift=None, z_far=JAW_Z_FAR, clearance=None, tab_outer=0.21, grasp_y=None, pitch=0.0):
    """jaw opening for the tab grasp with the grasp point `shift` outside the tab: the most closed jaw angle whose pad-to-pad gap is >= w + 2 clearance at
    EVERY depth from the tab's outer end to z_far (the jaws are a V: closing on the tab at the TCP only (gripper.opening_for_width) makes the gap shrink
    below the tab thickness deeper along the pad, 14.5 mm at 0.184 m for a 20 mm tab).  -> dict(frac, nut, theta, gap_min_over_tab, z_lo, z_hi, ...).
    The pot path does not call this.
    pitch (DEGREES, same unit as GraspSpec.pitch_deg; sign irrelevant here): the claw is pitched by p about the object x axis through the tab centre (see solve()), so the pads
    are tilted p against the tab plane and the gap needed at depth z along the pads grows (first order, MODEL):
        need(z) = (w + 2 clearance) / cos p  +  2 |z - z_c| tan|p|,      z_c = tcp_offset + shift   (depth of the tab centre = the pitch pivot)
    and the gap must be >= need(z) at every sampled z in [z_lo, z_far] (the same conservative range as pitch 0).  pitch = 0 is the code path above, unchanged."""
    ng = G._nyu()
    cl = ng.GRASP_CLEARANCE_M if clearance is None else float(clearance)   # ASSUMED 2 mm per side, as gripper.opening_for_width
    shift = SHIFT_M if shift is None else float(shift)
    target = float(w) + 2.0 * cl
    z_lo = G.tcp_offset() + ((SC.GRASP_Y if grasp_y is None else grasp_y) + shift - tab_outer)     # MODEL: depth along the pads of the tab's outer end
    zs = np.linspace(z_lo, z_far, 12)
    if float(pitch) != 0.0:
        p = np.deg2rad(abs(float(pitch)))
        z_c = G.tcp_offset() + shift
        need = target / np.cos(p) + 2.0 * np.abs(zs - z_c) * np.tan(p)      # MODEL
        best = None
        for th in np.arange(0.0, ng.THETA_MAX_RAD, 0.002):
            if all(G.jaw_gap_m(th, z) >= n for z, n in zip(zs, need)):
                best = th
        if best is None:
            raise RuntimeError(f"no jaw angle keeps the gap >= {need.max()*1e3:.1f} mm over the pad at pitch {pitch:g} deg")
        u = G.theta_to_nut(best)
        return dict(frac=1.0 - u / ng.NUT_TRAVEL_M, nut=u, theta=float(best), target=target, z_lo=float(z_lo), z_hi=float(z_far), pitch_deg=float(pitch),
                    need_max=float(need.max()), gap_min_over_tab=float(min(G.jaw_gap_m(best, z) for z in zs)))
    best = None
    for th in np.arange(0.0, ng.THETA_MAX_RAD, 0.002):
        if min(G.jaw_gap_m(th, z) for z in zs) >= target:
            best = th
    if best is None:
        raise RuntimeError("no jaw angle keeps the gap >= tab thickness over the pad")
    u = G.theta_to_nut(best)
    return dict(frac=1.0 - u / ng.NUT_TRAVEL_M, nut=u, theta=float(best), target=target, z_lo=float(z_lo), z_hi=float(z_far),
                gap_min_over_tab=float(min(G.jaw_gap_m(best, z) for z in zs)))


def hold_finger_frac(w=SC.TAB_Z):
    """hold_opening() as the opening fraction that carry.HOLD_FINGER / gripper.set_opening take (gripper.opening_for_width(TAB_Z)["frac"] would put
    the jaws 9.4 mm inside the tab, this one leaves them 1.6 mm clear)."""
    return hold_opening(w)["frac"]


def set_grip(m, d, w=SC.TAB_Z, shift=None, world=None, pitch=0.0):
    """world: the depth of the tab along the pads follows the world's tabs (BoxWorld: crate end wall); None = the nominal tab.  pitch [deg]: see hold_opening."""
    kw = {} if float(pitch) == 0.0 else dict(pitch=pitch)
    o = hold_opening(w, shift, **kw) if world is None else hold_opening(w, shift, tab_outer=getattr(world, "tab_outer_y", 0.21), grasp_y=world.grasp_y, **kw)
    for s in C.SIDES:
        G.set_opening(m, d, s, o["frac"])
    return o


def jaw_body_min(m, d, obj_body="obj"):
    """-> (min distance [m], (gripper geom, body geom)) of every jaw / palm geom of both grippers vs the object BODY geoms (tab_* geoms excluded: the tab is
    between the pads).  Negative = penetration.  Own GJK (clearance._dist)."""
    robot, _, obj = CL.classify(m, obj_body)
    nm = lambda g: m.geom(g).name or f"g{g}"
    body = [g for g in obj if not nm(g).startswith("tab")]
    best = (CL._DMAX, None)
    for s in C.SIDES:
        for g in robot[s]:
            if CL._is_grip(m, g):
                for o in body:
                    v = CL._dist(m, d, g, o)
                    if v < best[0]:
                        best = (v, (nm(g), nm(o)))
    return best


def pad_tab_min(m, d, obj_body="obj"):
    """-> (min GJK distance [m], (finger geom, tab geom)) of the fingers (bodies named *finger*, i.e. the pads) of both grippers vs the object's tab_* geoms.  Negative = penetration."""
    robot, _, obj = CL.classify(m, obj_body)
    nm = lambda g: m.geom(g).name or f"g{g}"
    tabs = [g for g in obj if nm(g).startswith("tab")]
    best = (CL._DMAX, None)
    for s in C.SIDES:
        for g in robot[s]:
            if "finger" in (m.body(m.geom_bodyid[g]).name or ""):
                for t in tabs:
                    v = CL._dist(m, d, g, t)
                    if v < best[0]:
                        best = (v, (nm(g), nm(t)))
    return best


def _base_geoms(m):
    """collidable geoms of the bodies under "base" that are not arm bodies (frame, lift column, wheels)."""
    bid = m.body("base").id
    under = set()
    for b in range(m.nbody):
        bb = b
        while bb != 0 and bb != bid:
            bb = int(m.body_parentid[bb])
        if bb == bid:
            under.add(b)
    return [g for g in range(m.ngeom) if (m.geom_contype[g] or m.geom_conaffinity[g]) and int(m.geom_bodyid[g]) in under and not CL._robot_side(m, g)]


def _base_clear(m, d):
    """-> (min GJK distance [m], (base geom, other geom)) of the base geoms vs the world geoms (table / counter / shelf / bookcase) and the object's geoms.  The base does
    not move with the arm joints, so this is computed once per model."""
    _, world, obj = CL.classify(m, "obj")
    nm = lambda g: m.geom(g).name or f"g{g}:{m.body(m.geom_bodyid[g]).name}"
    best = (CL._DMAX, None)
    for g in _base_geoms(m):
        for w in world + obj:
            v = CL._dist(m, d, g, w)
            if v < best[0]:
                best = (v, (nm(g), nm(w)))
    return best


def _pose_clear(m, d, ik, q, d_obj=0.0, base=None):
    """base: (min, pair) from _base_clear, folded into rep["min"] (only when a base_pose is given; None = the default path, unchanged)."""
    for s in C.SIDES:
        d.qpos[ik[s].qa] = q[s]
    mujoco.mj_forward(m, d)
    rep = CL.report(m, d, "obj", welded=C.SIDES, detail=True)
    jb, pair = jaw_body_min(m, d)
    rep["jaw_body"] = jb
    rep["pairs"]["jaw_body"] = pair
    rep["min"] = min(rep["min"], jb)          # BODY_CLEAR_MIN == CL.CLEARANCE_MIN (5 mm, ASSUMED), so one threshold covers all
    if base is not None:
        rep["base"] = base[0]
        rep["pairs"]["base"] = base[1]
        rep["min"] = min(rep["min"], base[0])
    return rep


def _tips_toward_object(ik, sols, approach):
    """ArmIK's approach error is a cross product, so it also accepts the anti-parallel gripper (jaw tips pointing AWAY from the object, palm over the body).
    Keep only the solutions whose gripper z axis points along `approach` (11-03 fix: at an outward-shifted grasp the right arm only had anti-parallel ones)."""
    keep = []
    for q, e in sols:
        ik.set_q(q)
        if float(ik.d.xmat[ik.gb].reshape(3, 3)[:, 2] @ approach) > 0.9:
            keep.append((q, e))
    return keep


def _srs_candidates(m, d, side, tgt, app, ik, n=12, n_psi=360, jaw=None, signs=(1.0, -1.0)):
    """11-19: exact closed-form (SRS) IK candidates at the same target as ArmIK.collect: every arm angle psi on a grid x both jaw signs x all branches inside the MJCF
    joint limits with residual <= 1e-5 m / 1e-4 rad (so the 1 mm / 1 deg grasp tolerance is not loosened); greedy picks by joint margin, >= 0.08 rad apart.  -> [(q, err)]"""
    from ...stack.kin.srs_ik import SRSArm
    arm = SRSArm(m, side)
    arm.refresh_base(d)
    found = []
    jaw = JAW if jaw is None else jaw
    for sg in signs:
        y = sg * jaw
        T = np.eye(4)
        T[:3, :3] = np.column_stack([np.cross(y, app), y, app])
        T[:3, 3] = tgt
        for psi in np.linspace(-np.pi, np.pi, n_psi, endpoint=False):
            for r in arm.ik_full(T, psi):
                if r["pos_err"] <= 1e-5 and r["rot_err"] <= 1e-4 and r["in_limits"]:
                    found.append((ik.margin(r["q"]), r["q"], r["pos_err"], r["rot_err"]))
    found.sort(key=lambda t: -t[0])
    out = []
    for mg, q, pe, re in found:
        if all(np.abs(q - o[0]).max() > 0.08 for o in out):
            out.append((q, (pe, re, 0.0)))
        if len(out) >= n:
            break
    return out


class _NoHold(RuntimeError):
    """solve() found no hold pose: the message of the old RuntimeError, plus .evidence (a JSON-safe dict naming the binding limit)."""

    def __init__(self, msg, evidence=None):
        super().__init__(msg)
        self.evidence = evidence


_CATS = ("world", "object", "arm_arm", "jaw_body", "base")


def _min_cat(rep):
    """-> (value, category, pair names) of the smallest of the clearance categories of a _pose_clear report."""
    c = min((k for k in _CATS if k in rep), key=lambda k: rep[k])
    pr = rep.get("pairs", {}).get(c)
    return float(rep[c]), c, (list(pr) if isinstance(pr, (tuple, list)) else pr)


def _limit_evidence(m, d, side, tgt, app, jaw, signs, n_psi=180):
    """why `side` has no IK candidate inside the joint limits: the exact SRS branch (any arm angle psi on a 2 deg grid, jaw signs `signs`) with the smallest largest joint-limit
    violation (the same exact-solution tolerances as _srs_candidates).  -> dict(side, joint (1-based), over_rad, joints_over, jaw_sign, psi_deg), or kind="no_exact_ik"."""
    from ...stack.kin.srs_ik import SRSArm
    arm = SRSArm(m, side)
    arm.refresh_base(d)
    best = None
    for sg in signs:
        y = sg * jaw
        T = np.eye(4)
        T[:3, :3] = np.column_stack([np.cross(y, app), y, app])
        T[:3, 3] = tgt
        for psi in np.linspace(-np.pi, np.pi, n_psi, endpoint=False):
            for r in arm.ik_full(T, psi):
                if r["pos_err"] <= 1e-5 and r["rot_err"] <= 1e-4:
                    v = np.maximum(np.maximum(arm.lo - r["q"], r["q"] - arm.hi), 0.0)
                    k = int(np.argmax(v))
                    if best is None or v[k] < best[0]:
                        best = (float(v[k]), k, v.copy(), sg, float(psi))
    if best is None:
        return dict(side=side, kind="no_exact_ik", note="no closed-form SRS solution at this target (out of reach)")
    return dict(side=side, kind="joint_limit", joint=best[1] + 1, over_rad=best[0], joints_over={f"joint{j+1}": float(x) for j, x in enumerate(best[2]) if x > 0},
                jaw_sign=best[3], psi_deg=float(np.rad2deg(best[4])), basis="SRS psi grid 2 deg, all branches, sampled")


def solve(world=None, n_sol=12, seeds=80, verbose=False, shift=None, grasp=None, base_pose=None):
    """-> dict(q={side: q7}, clear=report, opening=..., cands=(nL, nR)).  Raises RuntimeError (_NoHold, .evidence) when there is no pose.

    grasp (None | dict | object with side / roll_deg / pitch_deg; None = today's grasp; all three at their defaults = None):
      side "same": each claw on its own side's tab (left arm on obj_grasp_left, approach -y; right arm on obj_grasp_right, approach +y).
           "swap": the left arm takes the RIGHT tab (target = site obj_grasp_right, approach +y from the -y side) and vice versa (arms cross over).
      roll_deg: None = both jaw signs are searched (today); 0 = jaw axis +z only, 180 = -z only (both the DLS and the SRS candidates).
      pitch_deg p: MODEL definition: each claw's approach and jaw vectors are rotated about the OBJECT x axis (the tab's horizontal edge across the approach; through the tab
           centre, the pivot, so the site target is the tab centre minus shift along the pitched approach) by a = +p for the claw on the left tab and -p for the claw on the
           right tab, so that positive p = both claw tips point DOWN by p (tip z component = -sin p), negative = up.  The pads are then tilted p against the tab plane; the
           jaw opening for it is hold_opening(pitch=p).  p = 0 keeps today's vectors.
    base_pose = (dx, dy, dyaw_deg): the robot base moved relative to its nominal pose (spec edit, rotation about the base geometry centre, see _model); then the base geoms
           (_base_clear) are added to the clearance check at hold and lift.  None = nominal base, base geoms not checked (today)."""
    world = world or SC.TrayWorld()
    gs = _grasp_norm(grasp)
    side_mode, roll, pitch = ("same", None, 0.0) if gs is None else gs
    base_pose = _base_pose_norm(base_pose)
    m, d = _model(world) if base_pose is None else _model(world, base_pose)
    shift = SHIFT_M if shift is None else float(shift)
    try:
        op = set_grip(m, d, shift=shift, world=world) if pitch == 0.0 else set_grip(m, d, shift=shift, world=world, pitch=pitch)
    except RuntimeError as e:
        raise _NoHold(f"no hold pose: {e}", dict(step="opening", msg=str(e), pitch_deg=pitch))
    ik = {s: ArmIK(m, s) for s in C.SIDES}
    # ee_grasp site goes `shift` outside the tab centre (along -approach): the tab then lies `shift` deeper along the pads
    Ro = d.xmat[m.body("obj").id].reshape(3, 3)       # 11-19: the approach follows the object's start yaw (tab frame); Ro = I at yaw 0 (the captured pose)
    tab = {s: s for s in C.SIDES} if side_mode == "same" else {"left": "right", "right": "left"}
    app, jaw = {}, {}
    for s in C.SIDES:
        if pitch == 0.0:
            app[s], jaw[s] = Ro @ APPROACH[tab[s]], JAW
        else:
            a = np.deg2rad(pitch) * (1.0 if tab[s] == "left" else -1.0)       # MODEL: positive pitch = tip down for both claws (docstring)
            Rx = np.array([[1.0, 0.0, 0.0], [0.0, np.cos(a), -np.sin(a)], [0.0, np.sin(a), np.cos(a)]])
            app[s], jaw[s] = Ro @ (Rx @ APPROACH[tab[s]]), Ro @ (Rx @ JAW)
    signs = (1.0, -1.0) if roll is None else ((1.0,) if roll == 0 else (-1.0,))
    tgt = {s: d.site_xpos[m.site(f"obj_grasp_{tab[s]}").id].copy() - shift * app[s] for s in C.SIDES}
    sols = {s: _tips_toward_object(ik[s], ik[s].collect(tgt[s], app[s], jaw[s], n_sol=n_sol, seeds=seeds, seed=i), app[s]) for i, s in enumerate(C.SIDES)}
    if roll is not None:     # keep only the DLS solutions whose jaw axis has the forced sign
        for s in C.SIDES:
            keep = []
            for q, e in sols[s]:
                ik[s].set_q(q)
                if signs[0] * float(ik[s].d.xmat[ik[s].gb].reshape(3, 3)[:, 1] @ jaw[s]) > 0:
                    keep.append((q, e))
            sols[s] = keep
    base = None if base_pose is None else _base_clear(m, d)
    best = None
    best_hold = (-1e9, None, None)       # evidence: the largest pair-min at the grasp pose (value, category, pair)
    best_lift = (-1e9, None, None)       # ... and, among the pairs that pass at the grasp pose, at the lift pose
    n_hold_pass = 0
    for stage in (0, 1):     # stage 0: the DLS candidates only (reproduces capture_nyu.json at the nominal world); stage 1 (only if no pair passed): + exact SRS candidates (one rule for every world)
        if stage == 1:
            for s in C.SIDES:
                sols[s] = sols[s] + [c for c in _srs_candidates(m, d, s, tgt[s], app[s], ik[s], jaw=jaw[s], signs=signs) if all(np.abs(c[0] - o[0]).max() > 0.08 for o in sols[s])]
        for qa, _ in sols["left"]:
            for qb, _ in sols["right"]:
                q = {"left": qa, "right": qb}
                rep = _pose_clear(m, d, ik, q) if base is None else _pose_clear(m, d, ik, q, base=base)
                if rep["min"] < CL.CLEARANCE_MIN:
                    if rep["min"] > best_hold[0]:
                        best_hold = (float(rep["min"]),) + _min_cat(rep)[1:]
                    continue
                n_hold_pass += 1
                ql = {}
                for s in C.SIDES:
                    pik = K.PoseIK(m, s)
                    p0, R0 = pik.ik.pose(q[s])
                    qq, err = pik.solve(p0 + [0, 0, LIFT], R0, q[s], q_post=q[s], k_post=0.1, iters=200, tol=1e-9)
                    ql[s] = qq
                rl = _pose_clear(m, d, ik, ql) if base is None else _pose_clear(m, d, ik, ql, base=base)
                if rl["min"] < CL.CLEARANCE_MIN:
                    if rl["min"] > best_lift[0]:
                        best_lift = (float(rl["min"]),) + _min_cat(rl)[1:]
                    continue
                score = min(ik[s].margin(q[s]) for s in C.SIDES)
                if best is None or score > best[0]:
                    best = (score, q, rep, rl)
        if best is not None:
            break
    if best is None:
        msg = f"no hold pose with >= {CL.CLEARANCE_MIN*1e3:.0f} mm clearance ({len(sols['left'])}/{len(sols['right'])} IK solutions incl. exact SRS)"
        ncand = {s: len(sols[s]) for s in C.SIDES}
        if min(ncand.values()) == 0:
            ev = dict(step="ik_joint_limit", n_candidates=ncand, sides=[_limit_evidence(m, d, s, tgt[s], app[s], jaw[s], signs) for s in C.SIDES if ncand[s] == 0])
        elif n_hold_pass == 0:
            ev = dict(step="clearance_hold", n_candidates=ncand, clear_best_m=best_hold[0], category=best_hold[1], pair=best_hold[2])
        else:
            ev = dict(step="clearance_lift", n_candidates=ncand, n_hold_pass=n_hold_pass, clear_best_m=best_lift[0], category=best_lift[1], pair=best_lift[2])
        ev.update(clear_min_required_m=CL.CLEARANCE_MIN, grasp=dict(side=side_mode, roll_deg=roll, pitch_deg=pitch), base_pose=None if base_pose is None else list(base_pose))
        raise _NoHold(msg, ev)
    score, q, rep, rl = best
    return dict(q=q, clear=rep, clear_lift=rl, margin=float(score), opening=op, shift=shift, cands=(len(sols['left']), len(sols['right'])), world=world,
                tcp=tgt)


from ...stack.planners.closed_chain import PlanRefused      # noqa: E402  (a refusal for behind_job / the planners: outcome refused_planner)


class GraspUnreachable(PlanRefused):
    """no hold pose with both claws on the world's tabs and >= CLEARANCE_MIN clearance: a PlanRefused with reason "grasp_unreachable".
    .evidence (None or a JSON-safe dict, see solve / hold_report) names the binding limit; also in .info["evidence"] when present."""

    def __init__(self, msg, evidence=None):
        super().__init__(msg, reason="grasp_unreachable", **({} if evidence is None else dict(evidence=evidence)))
        self.evidence = evidence


# world fields that do not move the arms' hold pose (contents mass / position / size, fills): the pose is a kinematic IK to the tabs + clearance of the geometry
_HOLD_IRRELEVANT = ("contents_kg", "contents_xy", "contents_half", "contents_mu", "fills_kg", "box_mu", "box_mass", "tray_mu", "tray_mass", "cup_mu", "cup_mass", "counter_mu")
_HOLD_MEMO = {}


_FP_SOURCES = ("contents/nyu_hold.py", "contents/scenes.py", "ik.py", "clearance.py", "gripper.py", "nyu_gripper.py", "config.py", "democ/kin.py", "pan/scene.py",
               "../stack/kin/srs_ik.py")      # relative to nero/: every file whose code the solve runs (a source edit changes the key)
_FP_MODEL_ARRAYS = ("jnt_range", "body_pos", "body_quat", "body_mass", "body_inertia", "body_ipos", "geom_size", "geom_pos", "geom_quat", "geom_type", "geom_contype",
                    "geom_conaffinity", "geom_margin", "geom_gap", "geom_rbound", "dof_armature", "dof_damping", "actuator_forcerange", "actuator_gear", "site_pos", "site_quat")
_FP_MODEL_MEMO = {}


def _simple_attrs(mod):
    """the module's public constants (numbers, strings, tuples / lists / dicts of them, arrays): what a test may monkeypatch."""
    out = {}
    for k in sorted(vars(mod)):
        v = vars(mod)[k]
        if k.startswith("_") or isinstance(v, (type, type(mod))) or callable(v):
            continue
        out[k] = v.tolist() if isinstance(v, np.ndarray) else v
    return out


def _cpu_tag():
    """CPU model + machine: hold poses from different CPUs differ at the IK tolerance level (0.0024 rad measured 11-19), so a cache entry is per CPU."""
    import platform
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip() + "|" + platform.machine()
    except OSError:
        pass
    return platform.processor() + "|" + platform.machine()


def solver_fingerprint():
    """sha1 hex of every input of solve() other than the world: source of the files the solve runs, the module constants of nyu_hold / scenes / config / gripper /
    clearance / the NYU gripper module, every BIMANUAL_* env var, the identity of the model-building callables, and the arrays of the compiled robot model the IK /
    clearance read.  The cheap part is hashed per call; the compiled-model part is computed once per process for each distinct cheap part."""
    import hashlib
    import os
    nero = pathlib.Path(__file__).resolve().parents[1]
    h = hashlib.sha1()
    for rel in _FP_SOURCES:
        try:
            h.update((nero / rel).read_bytes())
        except OSError:
            h.update(rel.encode())
    import sys
    for mod in (sys.modules[__name__], SC, C, G, CL, G._nyu()):
        h.update(repr(sorted(_simple_attrs(mod).items(), key=lambda t: t[0])).encode())
    h.update(repr(sorted((k, v) for k, v in os.environ.items() if k.startswith("BIMANUAL"))).encode())
    h.update(_cpu_tag().encode())          # USER 11-19 ("Tag cache by CPU"): the iterative IK stops at its tolerance at a CPU-dependent point (AMD EPYC 7352 vs Intel Xeon Gold 5220: 0.0024 rad)
    try:
        h.update(repr((float(C.claw_default()), int(C.substeps_default()), float(G.tcp_offset()))).encode())
    except Exception as e:      # a patched callable that fails must still change the key
        h.update(repr(e).encode())
    cheap = h.hexdigest()
    mk = (cheap, PS.apply_sim_defaults, SC.build_spec, ArmIK.solve, CL.report)   # the OBJECTS (not id()): the memo holds references, so a dead callable's address can never be reused by another one while its entry exists
    if mk not in _FP_MODEL_MEMO:
        m = PS.apply_sim_defaults(SC.build_spec(SC.BoxWorld()).compile())
        hm = hashlib.sha1()
        for a in _FP_MODEL_ARRAYS:
            hm.update(np.ascontiguousarray(getattr(m, a)).tobytes())
        hm.update(repr(float(m.opt.timestep)).encode())
        _FP_MODEL_MEMO[mk] = hm.hexdigest()
    return hashlib.sha1((cheap + _FP_MODEL_MEMO[mk]).encode()).hexdigest()


def _hold_key(world, grasp=None, base_pose=None):
    """cache key: the world's geometry fields + the solver fingerprint (a patched / edited solver input gives another key).  A non-default grasp / base_pose appends a suffix
    (`_g<side>-<roll>-<pitch>`, `_b<dx>_<dy>_<dyaw>`); the default key has none (so it is the key of the code before grasp / base_pose existed)."""
    import dataclasses
    import hashlib
    d = {k: v for k, v in dataclasses.asdict(world).items() if k not in _HOLD_IRRELEVANT}
    key = type(world).__name__ + "_" + hashlib.sha1(repr(sorted(d.items())).encode()).hexdigest()[:16] + "_" + solver_fingerprint()[:16]
    gs = _grasp_norm(grasp)
    if gs is not None:
        key += f"_g{gs[0]}-{'auto' if gs[1] is None else gs[1]}-{gs[2]:g}"
    bp = _base_pose_norm(base_pose)
    if bp is not None:
        key += "_b{:.4f}_{:.4f}_{:.3f}".format(*bp)
    return key


def _write_atomic(f, text):
    """tmp file in the same directory + os.replace: a reader never sees a partial entry, concurrent writers of one key leave one complete file."""
    import os
    tmp = f.with_name(f".{f.name}.{os.getpid()}.tmp")
    tmp.write_text(text)
    os.replace(tmp, f)


_EVID_SEP = "\n@@evidence@@"      # a cached refusal is the old string "grasp_unreachable: <msg>"; the evidence (JSON) follows this separator (an older reader just sees a longer message)


def _refusal_str(e):
    ev = getattr(e, "evidence", None)
    s = f"grasp_unreachable: {e}"
    return s if ev is None else s + _EVID_SEP + json.dumps(ev)


def _refusal_exc(r):
    msg, _, ev = r.partition(_EVID_SEP)
    try:
        evidence = json.loads(ev) if ev else None
    except ValueError:
        evidence = None
    return GraspUnreachable(msg, evidence)


def hold_pose(world, grasp=None, base_pose=None):
    """MODEL: {side: q (7,)} arm configuration with each claw's ee_grasp site on its grasp tab of `world`'s object (tab positions from the world's obj_xy, obj_yaw
    and counter height) at the start, before the lift.  One rule for every world: solve(world) (the procedure that wrote capture_nyu.json; at the nominal tray /
    box world it reproduces the captured W0_liftoff exactly, error 0.0).  Cached per world geometry (memory + $BIMANUAL_PLAN_CACHE/hold_pose, default
    stack/planners/plan_cache/hold_pose).  Raises GraspUnreachable (with .evidence) when no pose with >= CLEARANCE_MIN clearance exists; a cached refusal keeps its evidence.
    grasp / base_pose: see solve() (None = today's grasp at the nominal base; a non-default value has its own cache key suffix)."""
    import os
    if _grasp_norm(grasp) is None and base_pose is None and isinstance(world, SC.PotWorld):     # EXCEPTION (reported 11-19): the pot has handles, not tabs; solve() finds no >= 5 mm pose for it, and no geometry prior varies it -> its captured pose
        cap = json.loads(CAP_NYU.read_text())["pot"]["q"]["W0_liftoff"]
        return {s: np.array(cap[s], float) for s in C.SIDES}
    key = _hold_key(world, grasp, base_pose)
    if key in _HOLD_MEMO:
        r = _HOLD_MEMO[key]
        if isinstance(r, str):
            raise _refusal_exc(r)
        return {s: np.array(v) for s, v in r.items()}
    root = pathlib.Path(os.environ.get("BIMANUAL_PLAN_CACHE", pathlib.Path(__file__).resolve().parents[2] / "stack" / "planners" / "plan_cache")) / "hold_pose"
    f = root / f"{key}.json"
    try:
        r = json.loads(f.read_text())
    except (OSError, ValueError):
        r = None
    if r is None:
        kw = {}
        if grasp is not None:
            kw["grasp"] = grasp
        if base_pose is not None:
            kw["base_pose"] = base_pose
        try:
            q = solve(world, **kw)["q"]
            r = {s: [float(x) for x in q[s]] for s in C.SIDES}
        except RuntimeError as e:
            r = _refusal_str(e)
        try:
            root.mkdir(parents=True, exist_ok=True)
            _write_atomic(f, json.dumps(r))
        except OSError:
            pass
    _HOLD_MEMO[key] = r
    if isinstance(r, str):
        raise _refusal_exc(r)
    return {s: np.array(v) for s, v in r.items()}


def hold_report(world, grasp=None, base_pose=None):
    """-> dict(ok, q, margin_by_joint, clear_min_m, pair, evidence); never raises for an unreachable grasp (not cached: it calls solve()).
    ok: q = {side: list of 7}, margin_by_joint = {side: [7 normalised distances to the nearest URDF joint limit, 1 = mid-range, 0 = at a limit]}, clear_min_m = min over the
    hold and lift poses of all clearance categories (arms vs world / object / each other, jaws vs object body, base geoms if base_pose is given), pair = the geom pair of it,
    evidence = None.
    refused: q = margin_by_joint = None; evidence names the binding limit: step "ik_joint_limit" (per side without a candidate: joint (1-based) and over_rad = how far the
    closest exact SRS branch is outside the limit), "clearance_hold" / "clearance_lift" (clear_best_m = the best pair minimum, category, pair; clear_min_m / pair repeat them),
    or "opening" (no jaw angle for the pitched claw)."""
    kw = {}
    if grasp is not None:
        kw["grasp"] = grasp
    if base_pose is not None:
        kw["base_pose"] = base_pose
    try:
        r = solve(world, **kw)
    except RuntimeError as e:
        ev = getattr(e, "evidence", None) or dict(step="unknown", msg=str(e))
        return dict(ok=False, q=None, margin_by_joint=None, clear_min_m=ev.get("clear_best_m"), pair=ev.get("pair"), evidence=ev)
    lo, hi = C.URDF_LIMITS[:, 0], C.URDF_LIMITS[:, 1]
    mb = {s: (np.minimum(np.asarray(r["q"][s]) - lo, hi - np.asarray(r["q"][s])) / (0.5 * (hi - lo))).tolist() for s in C.SIDES}
    vh, ch, ph = _min_cat(r["clear"])
    vl, cl_, pl = _min_cat(r["clear_lift"])
    v, c, p = (vh, ch, ph) if vh <= vl else (vl, cl_, pl)
    return dict(ok=True, q={s: [float(x) for x in r["q"][s]] for s in C.SIDES}, margin_by_joint=mb, clear_min_m=v, pair=dict(category=c, geoms=p, at="hold" if vh <= vl else "lift"),
                evidence=None)


def report_at(world, obj_pose, base_pose=None, grasp=None):
    """hold_report of `world` with its object moved to obj_pose = (x, y, yaw) [m, m, rad], world frame (MODEL: the world's obj_xy / obj_yaw fields replaced, nothing else;
    the scene is rebuilt from them).  base_pose / grasp as hold_report (base_pose = (dx m, dy m, dyaw deg) relative to the nominal base).  Never raises for an unreachable grasp."""
    import dataclasses
    x, y, yaw = (float(v) for v in obj_pose)
    return hold_report(dataclasses.replace(world, obj_xy=(x, y), obj_yaw=yaw), grasp=grasp, base_pose=base_pose)


def capture(world=None, **kw):
    """capture_nyu.json content: capture.json['pot'] layout, q / tcp per waypoint (continuation IK, orientation held, as envelope.capture)."""
    r = solve(world, **kw)
    world = r["world"]
    m, d = _model(world)
    set_grip(m, d, shift=r['shift'], world=world)
    q, tcp, clear = {}, {}, {}
    ik = {s: ArmIK(m, s) for s in C.SIDES}
    for s in C.SIDES:
        pik = K.PoseIK(m, s)
        q0 = np.asarray(r["q"][s])
        p0, R0 = pik.ik.pose(q0)
        for wp, dl in E.WAYPOINTS.items():
            qq = q0.copy()
            for i in range(1, 61):
                qq, err = pik.solve(p0 + np.asarray(dl, float) * i / 60, R0, qq, q_post=q0, k_post=0.1, iters=60, tol=1e-9)
            q.setdefault(wp, {})[s] = qq.tolist()
            tcp.setdefault(wp, {})[s] = pik.ik.pose(qq)[0].tolist()
            if err > 1e-4:
                q[wp][s + "_ik_err"] = float(err)
    for wp in q:
        for s in C.SIDES:
            d.qpos[ik[s].qa] = q[wp][s]
        clear[wp] = {k: v for k, v in CL.report(m, d, "obj", welded=C.SIDES).items()}
        clear[wp]["jaw_body"] = jaw_body_min(m, d)[0]
    old = json.loads((E.RESULTS / "capture.json").read_text())["pot"]      # object-side numbers do not depend on the gripper (pot: o0, R0, empty mass / COM)
    grip = float(m.body_subtreemass[m.body("left_arm_gripper_base").id])
    cap = dict(obj="pot", grasp_frac=old["grasp_frac"], sides=["left", "right"], q=q, tcp=tcp, qpos_rest=[], o0=old["o0"], R0=old["R0"],
               empty_mass=old["empty_mass"], empty_com_world=old["empty_com_world"], gripper_mass=grip,
               provenance=dict(gripper="nyu", tcp_z=G.tcp_offset(), grasp_shift_m=r['shift'], grasp_shift_label='ASSUMED (11-03; old 0.0)', body_clear_min_m=BODY_CLEAR_MIN, tab_thickness=SC.TAB_Z, opening=r["opening"], clearance_min_required_m=CL.CLEARANCE_MIN,
                               clearance_at_hold=r["clear"], clearance_at_lift=r["clear_lift"], clearance_by_waypoint=clear, n_ik_solutions=list(r["cands"]),
                               joint_margin=r["margin"],
                               note="solved by contents/nyu_hold.py; o0/R0/empty_* copied from results/contents_envelope_2026-11-01/capture.json (object side, gripper independent)"))
    return cap


def write(path=CAP_NYU, **kw):
    cap = capture(**kw)
    pathlib.Path(path).write_text(json.dumps({"pot": cap}, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    return cap


if __name__ == "__main__":
    import sys
    c = write()
    print(json.dumps(c["provenance"], indent=1, default=str))
