"""backends/hpp_static.py -- the static rows (static_admission.admit_static) and the probe's rest-pose rows on an HPP plan's own arm configurations
(USER 2026-11-30: "yes add the probe to HPP runs"; decision rule "Yes, static rows").  SIMULATION ONLY.  MODEL, quasi-static:

  arms     each sample's planned arm joint angles on the envelope's arm model (envelope.Arms: the arm MJCF with the base at the start pose).  The
           torque and payload rows depend on the arm angles only: the base is level and every HPP part holds the lift at 0, as in that model
  object   o = midpoint of the two claw TCPs - the tab height world.grasp_z in the same model (the claws on the symmetric tabs).
           The offsets are o - thresholds.o_ref(world), so the envelope's o0 + offset = o
  yaw      R0 = Rz(crate yaw - base yaw) at the grasp: the crate's axes in the arm model, constant while held (the weld is rigid).  The closed-chain
           path uses the identity here (a pre-existing approximation, not changed)
  support  the destination row at the plan's end: the crate point at thresholds.o_ref(world), carried by the planned crate pose from rest to end

Samples: N_PER_PART per part (carry_cert.N_PER_MOVE), evenly in the part's waypoint index, both ends, the boundary sample shared with the next
part.  Guarantee: sampled over the samples (each row is a proof under MODEL at its sample).

Not covered (independent review 2026-11-30): (a) the caller's crate acceleration bound (runs/hpp_wb_smoke: TOPP-RA, a_admit / sqrt 2 per world
axis) holds for the crate frame origin; the contents COM up to ~0.19 m from it adds alpha r + omega^2 r when the crate turns (about 0.14 m/s^2 at
the base yaw limits of the command box); (b) the crate's rotational inertia (I alpha); (c) the bound is on the planned crate spline, not on the FK of the tracked
joints between knots; (d) it holds at DT samples within planners/hpp_plan.RATIO_TOL; (e) the tracking error; (f) R0 is the grasp value, while the
crate's yaw relative to the base drifts over the parts (measured 11-30: up to 1.2 deg world 3, 6.4 deg world 9; u changed by <= 0.02 there);
(g) configurations between samples (11-30: ~150 samples per plan gave the same u as 6 per part on worlds 3, 9).

Plan data come in as plain arrays (backends/ may not import planners/): per part the runner's 18-column q (runs/hpp_wb_smoke.load_solution: base
x, y, yaw, lift, left 7, right 7) and the crate poses (x, y, z, qx, qy, qz, qw) of the full HPP q.
"""
from __future__ import annotations

import dataclasses

import numpy as np

from world_model.v2.backends import payload_envelope as PE
from world_model.v2.backends.carry import carry_cert as CC
from world_model.v2.backends.carry import envelope as E
from world_model.v2.backends.carry import thresholds as TH
from world_model.v2.checks.admit import PathSamples

SIDES = ("left", "right")
SEGS = (("lift", "P1"), ("carry", "P2"), ("place", "P3"))      # admission segment <- HPP part
N_PER_PART = CC.N_PER_MOVE
COL = dict(left=slice(4, 11), right=slice(11, 18), yaw=2)


def rz(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def quat_R(q):
    """rotation matrix of a quaternion (x, y, z, w)."""
    x, y, z, w = (float(v) for v in q)
    n = np.sqrt(x * x + y * y + z * z + w * w)
    if not (np.isfinite(n) and n > 1e-9):
        raise ValueError(f"quat_R: quaternion {tuple(q)} has norm {n} (not a rotation)")
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def quat_yaw(q):
    R = quat_R(q)
    return float(np.arctan2(R[1, 0], R[0, 0]))


def crate_R0(crate_rest, base_yaw):
    """the crate's axes in the arm model at the grasp: Rz(crate yaw - base yaw)."""
    return rz(quat_yaw(np.asarray(crate_rest, float)[3:7]) - float(base_yaw))


def _cap(qs):
    caps = PE.caps()["pot"]
    q = {k: {s: [float(v) for v in np.asarray(qq, float)[COL[s]]] for s in SIDES} for k, qq in qs.items()}
    return dict(caps, q=q, sides=list(SIDES), planner="hpp")


def _offsets(arms, keys, world):
    o_ref = TH.o_ref(world)
    dz = np.array([0.0, 0.0, float(world.grasp_z)])
    return {k: 0.5 * (arms.terms[(k, "left")]["p"] + arms.terms[(k, "right")]["p"]) - dz - o_ref for k in keys}


class Backend(PE.EnvelopeBackend):
    """checks.admit.Backend on HPP samples: the envelope with R0 (the crate's axes in the arm model); the Arms of a cap are built once."""

    def __init__(self, world, R0, end_yaw=None):
        """end_yaw: the crate's world yaw at the plan's end (the support row; None for a backend that judges no landing)."""
        super().__init__(world)
        self.R0 = np.asarray(R0, float)
        self.end_yaw = end_yaw
        self._arms = {}

    def arms(self, cap):
        k = id(cap)
        if k not in self._arms:
            self._arms[k] = (cap, E.Arms(cap))                          # the cap is kept, so its id stays unique
        return self._arms[k][1]

    def make_envelope(self, spec, cap, offs):
        return E.Envelope(spec, self.arms(cap), self.o_ref(), self.R0, list(SIDES), grip_mass=PE.caps()["pot"]["gripper_mass"], offsets=offs)


def end_point(world, crate_rest, crate_end):
    """world position of the crate point at thresholds.o_ref(world) when the crate is at crate_end (it is at o_ref when the crate is at crate_rest)."""
    o = TH.o_ref(world)
    pr, pe = np.asarray(crate_rest, float)[:3], np.asarray(crate_end, float)[:3]
    return pe + quat_R(crate_end[3:7]) @ (quat_R(crate_rest[3:7]).T @ (o - pr))


def path_samples(parts, world, crate_rest, crate_end, base_yaw_grasp, n=N_PER_PART):
    """parts: {"P1": (m, 18), "P2": ..., "P3": ...} -> (PathSamples, Backend).  Keys p0 (the grasp configuration), p1, ...; per_seg lift / carry / place."""
    qs, per_seg, prev, k = {}, {}, None, 0
    for seg, pn in SEGS:
        Q = np.asarray(parts[pn], float)
        idx = np.unique(np.round(np.linspace(0, len(Q) - 1, n + 1)).astype(int))
        keys = []
        for j, i in enumerate(idx):
            if j == 0 and prev is not None:
                keys.append(prev)                                       # shared boundary sample
                continue
            key = f"p{k}"
            k += 1
            qs[key] = Q[i]
            keys.append(key)
        per_seg[seg] = keys
        prev = keys[-1]
    be = Backend(world, crate_R0(crate_rest, base_yaw_grasp), end_yaw=quat_yaw(np.asarray(crate_end, float)[-4:]))
    cap = _cap(qs)
    arms = be.arms(cap)
    offs = _offsets(arms, list(qs), world)
    cap["tcp"] = {k: {s: arms.terms[(k, s)]["p"].tolist() for s in SIDES} for k in qs}
    disp = end_point(world, crate_rest, crate_end) - TH.o_ref(world)
    return PathSamples(offs, per_seg, cap, disp), be


def keyed_samples(be, qs, world):
    """cap + object offsets of arbitrary keyed 18-column configurations {key: q18} on the arm model path_samples uses (be = path_samples' Backend) -> (cap, offs).
    backends/rule1_hpp puts the static keys, the motion keys and the branch / stop-end keys into one cap."""
    cap = _cap(qs)
    arms = be.arms(cap)
    offs = _offsets(arms, list(qs), world)
    cap["tcp"] = {k: {s: arms.terms[(k, s)]["p"].tolist() for s in SIDES} for k in qs}
    return cap, offs


def plan_samples(parts, world, segs):
    """(PathSamples, Backend) of a whole HPP plan: parts = planners/hpp_planner.run's solution ({part: dict with "q" (n, 18)}, grasp mode: G2 present), segs = the plan's timed Segments (hpp_plan.segments:
    meta["full_q"] holds the full HPP rows whose last 7 columns are the crate pose).  world = a SIM world (the planning point world of a set: geom_world.point_world); see admit_plan for what that covers."""
    fq = {sg.meta["part"]: sg.meta.get("full_q") for sg in segs if sg.meta.get("full_q") is not None}
    if "P1" not in fq or "P3" not in fq or "G2" not in parts:
        raise ValueError("hpp_static.plan_samples: needs a grasp-mode plan (parts G2, P1, P2, P3 and the timed full_q of P1 and P3)")
    crate_rest, crate_end = np.asarray(fq["P1"][0][-7:], float), np.asarray(fq["P3"][-1][-7:], float)
    jg = parts["G2"]["q"][-1]
    return path_samples({n: parts[n]["q"] for n in ("P1", "P2", "P3")}, world, crate_rest, crate_end, float(jg[2]))


WELD_GAP_TOL = 1e-4      # ASSUMED [rad, m] (numerics, 2026-12-15): the weld is made at G2's last configuration and P1 starts from its first; one configuration, so the planned gap is 0.0


def weld_continuity(parts, tol=WELD_GAP_TOL):
    """fail closed: the configuration the weld is made at (G2's last configuration, what the executor welds at) is the configuration the admission rows start from (P1's first sample, the rows' grasp configuration p0):
    arms and lift, base x, y and yaw (the difference wrapped to [-pi, pi]: each part unwraps its own heading) and, when both parts carry their full HPP rows ("hpp_q"), the crate xyz (its last 7 columns; the quaternion
    is left out: q and -q are one rotation).  parts = {part: dict with "q" (n, 18) [, "hpp_q"]}.  Raises ValueError (runs/carry/hpp_carry: refusal "hpp_planned_path") when they differ by more than tol (acvar
    a_s1 / c_s1, 2026-12-15: the rows judged P1 from JG while the claws were welded at the pre-grasp).  Returns the gap."""
    if "G2" not in parts or "P1" not in parts:
        raise ValueError("hpp_static.weld_continuity: needs a grasp-mode plan (parts G2 and P1)")
    qg, q1 = np.asarray(parts["G2"]["q"], float)[-1], np.asarray(parts["P1"]["q"], float)[0]
    cols = np.r_[np.arange(0, 2), np.arange(3, 18)]                  # base x, y, lift + both arms
    d = [np.abs(qg[cols] - q1[cols]).max(), abs((qg[2] - q1[2] + np.pi) % (2.0 * np.pi) - np.pi)]
    if "hpp_q" in parts["G2"] and "hpp_q" in parts["P1"]:
        hg, h1 = np.asarray(parts["G2"]["hpp_q"], float)[-1], np.asarray(parts["P1"]["hpp_q"], float)[0]
        d.append(np.abs(hg[-7:-4] - h1[-7:-4]).max())
    gap = float(max(d)) if all(np.isfinite(d)) else float("nan")
    if not np.isfinite(gap) or gap > float(tol):
        raise ValueError(f"hpp_static.weld_continuity: the weld configuration (G2 end) is {gap:.4g} rad / m from where the admission rows start (P1 start), tolerance {tol:g}")
    return gap


def held_poses(segs, n=N_PER_PART):
    """the planned carry configurations of the parts that drive the base, for the base rows (base_envelope.pick_command_held): n + 1 samples per part, evenly in the timed sample index, both ends.
    segs = the plan's timed Segments (hpp_plan.segments: meta["phases"][0] = ("wb_track", refs, n), meta["full_q"] = the HPP rows: base x, y, cos, sin first, crate pose last).
    A part drives the base when its base pose changes by more than 1e-6 (rounding of a locked base).  -> [base_tip_model.HeldPose]; raises ValueError when no carry part drives the base or one has no full_q."""
    from world_model.v2.backends.base_tip_model import HeldPose
    out = []
    for sg in segs:
        part, ph, fq = sg.meta.get("part"), sg.meta.get("phases"), sg.meta.get("full_q")
        if part not in ("P1", "P2", "P3") or not ph or ph[0][0] != "wb_track" or ph[0][2] <= 0:
            continue
        refs = ph[0][1]
        if fq is None or len(fq) != len(refs["t"]):
            raise ValueError(f"hpp_static.held_poses: {part} has no timed full_q of {len(refs['t'])} samples")
        fq = np.asarray(fq, float)
        if np.ptp(fq[:, :4], axis=0).max() <= 1e-6:
            continue
        for i in np.unique(np.round(np.linspace(0, len(fq) - 1, n + 1)).astype(int)):
            yaw = float(np.arctan2(fq[i, 3], fq[i, 2]))
            out.append(HeldPose(f"{part}[{i}]", {s: np.asarray(refs[s][i], float).copy() for s in SIDES}, rz(-yaw) @ quat_R(fq[i, -4:])))
    if not out:
        raise ValueError("hpp_static.held_poses: no carry part of the plan drives the base")
    return out


def rest_envelope(world, q_grasp, R0, spec):
    """the probe's rest-pose Envelope (path key "p0") at the planned grasp arms q_grasp (18 columns); spec as probe._rest_envelope_c (the prior)."""
    be = Backend(world, R0)
    cap = _cap({"p0": q_grasp})
    arms = be.arms(cap)
    return E.Envelope(spec, arms, TH.o_ref(world), be.R0, list(SIDES), grip_mass=PE.caps()["pot"]["gripper_mass"], offsets=_offsets(arms, ["p0"], world))


def admit(task, world, c_lo, c_hi, path, be, meas=None):
    """the static admission of contents mass [c_lo, c_hi] on the HPP samples (static_admission.admit_static, planner "hpp").
    meas (A2, objects.Measured or None): the weighing's measured COM box and static claw loads; every row then judges the measured COM set (clipped to the interior) and the torque_payload row's claw Fz
    is the measured bound (envelope.Envelope.u claw_N).  None = the whole interior and the lever model, bit-identical to before."""
    from world_model.v2.backends import static_admission as SA
    from world_model.v2.backends.carry import probe as PR
    spec = PR.interval_spec(task, c_lo, c_hi, world=world, meas=meas)
    end_xy = TH.o_ref(world)[:2] + np.asarray(path.disp, float)[:2]
    return SA.admit_static(task, (round(float(c_lo), 4), round(float(c_hi), 4)), world, spec, path, "hpp", be=be, end_xy=end_xy, end_yaw=be.end_yaw)


ROWS_COVERED = ("torque_payload[lift|carry|place] at N_PER_PART HPP samples per part (sampled; each sample a proof under MODEL)", "open_content (tray tasks, proof under MODEL)",
                "support_dest at the plan's end (proof under MODEL, placement error not covered)")
ROWS_NOT_COVERED = ("the SET members: size vertices x COM-offset corners (static_admission.static_cell_set refuses be / end_xy): the rows are judged on ONE sim world, the planning point world of the set",
                    "pre-grasp rows (approach / hold clearance over the 8 corners of the MEASURED base end-pose error box): HPP clears its own grasp path with its margins and the timed recheck instead",
                    "a per-plan tilt MEASUREMENT by a sim run; planned_path_rows here covers the planned path only (FK closed chain + planned crate tilt, no physics)", "Rule 1 (rule1_contents: branch-point recovery certificates; backends/rule1_hpp.py is not built)",
                    "Rule 2 / T2 / T4 re-asks: the HPP path runs the weigh probe once after the grasp (runs/carry/hpp_carry), then admits or refuses; no re-ask")


_ARM_MODEL = []


def _arm_model():
    """the arm model of Arms (MJCF, base at the start pose), composed once per process."""
    if not _ARM_MODEL:
        from world_model.v2.backends.pan import covered as CV
        _ARM_MODEL.append(CV.compose())
    return _ARM_MODEL[0]


def timed_poses(segs, model=None):
    """FK of the TIMED arm references of the carry parts: {part: dict(t (n,), TL (n,4,4), TR (n,4,4), tilt_deg (n,))}.  TL / TR = the claw TCP site poses
    (arm model frame; the base and lift cancel in the left-right relation); tilt = the crate z axis vs the world z from the last 4 columns (x, y, z, w) of
    the part's timed full_q.  Needs the segments of hpp_plan.segments (meta phases wb_track + full_q)."""
    import mujoco
    from world_model.v2.nero import adapters as A
    m = model or _arm_model()
    d = mujoco.MjData(m)
    qa = {s: A.arm_addrs(m, s)[0] for s in SIDES}
    site = {s: m.site(f"{s}_arm_ee_grasp").id for s in SIDES}
    out = {}
    for sg in segs:
        part, ph, fq = sg.meta.get("part"), sg.meta.get("phases"), sg.meta.get("full_q")
        if part not in ("P1", "P2", "P3") or not ph or ph[0][0] != "wb_track" or ph[0][2] <= 0:
            continue
        refs = ph[0][1]
        n = len(refs["t"])
        T = {s: np.tile(np.eye(4), (n, 1, 1)) for s in SIDES}
        for k in range(n):
            for s in SIDES:
                d.qpos[qa[s]] = refs[s][k]
            mujoco.mj_kinematics(m, d)
            for s in SIDES:
                T[s][k, :3, 3] = d.site_xpos[site[s]]
                T[s][k, :3, :3] = d.site_xmat[site[s]].reshape(3, 3)
        if fq is None or len(fq) != n:
            raise ValueError(f"hpp_static.timed_poses: {part} has no timed full_q of {n} samples")
        qx, qy, qz, qw = (np.asarray(fq, float)[:, -4:] / np.linalg.norm(np.asarray(fq, float)[:, -4:], axis=1, keepdims=True)).T
        tilt = np.degrees(np.arccos(np.clip(1.0 - 2.0 * (qx * qx + qy * qy), -1.0, 1.0)))
        out[part] = dict(t=np.asarray(refs["t"], float), TL=T["left"], TR=T["right"], tilt_deg=tilt, q=dict(left=np.asarray(refs["left"], float), right=np.asarray(refs["right"], float)))
    return out


JOINT_LIMIT_TOL_RAD = 5e-4   # USER 2026-12-14 ("max 2 decimals okay or 3"): an overshoot counts when it rounds to 0.001 rad or more (3 decimals; 5e-4 rad = 0.03 deg)


def _joint_limit_row(m, part, v):
    """every timed sample of both arms inside the MJCF joint ranges (config.URDF_LIMITS: the exporter asserts they are equal, the HPP URDF carries them).  margin = min over
    samples and joints of the distance to the nearest limit [rad], negative = outside; the timed reference is a spline through the HPP waypoints, which ride limits, so it can
    overshoot between them (2026-12-10: left j7 / right j6 by 0.013-0.033 rad)."""
    from world_model.v2.checks.row import Row
    from world_model.v2.robots.nero_arm import config as C
    worst = None
    for side, names in (("left", C.LEFT_ARM_JOINTS), ("right", C.RIGHT_ARM_JOINTS)):
        lo = np.array([m.joint(n).range[0] for n in names])
        hi = np.array([m.joint(n).range[1] for n in names])
        q = v["q"][side]
        mar = np.minimum(q - lo, hi - q)
        k, j = np.unravel_index(int(np.argmin(mar)), mar.shape)
        if worst is None or mar[k, j] < worst["margin_rad"]:
            worst = dict(side=side, joint=int(j) + 1, index=int(k), t=float(v["t"][k]), q=float(q[k, j]), lo=float(lo[j]), hi=float(hi[j]), margin_rad=float(mar[k, j]))
    ok = bool(worst["margin_rad"] >= -JOINT_LIMIT_TOL_RAD)
    return Row("joint_limits", ok=ok, margin=worst["margin_rad"], unit="rad to the nearest MJCF limit", guarantee="sampled" if ok else "refuted", worst=worst, n=int(len(v["t"])),
               assumptions=dict(limits="MODEL: MJCF jnt_range of the arm model = config.URDF_LIMITS = the HPP URDF bounds (checked 2026-12-10, 14 joints)", tol=dict(v=JOINT_LIMIT_TOL_RAD, tag="USER 2026-12-14: 3 decimals"),
                                sampling="DT samples of the timed reference; the tracked joints (controller error) NOT covered"),
               why="" if ok else f"{part}: {worst['side']} arm joint {worst['joint']} at {worst['q']:.4f} rad is {-worst['margin_rad']:.4f} rad outside [{worst['lo']:.3f}, {worst['hi']:.3f}] at t={worst['t']:.1f} s")


def planned_path_rows(task, segs, model=None):
    """the rows on the PLANNED, TIMED path of an HPP plan (before anything moves): -> {"closed_chain": Row, "obj_tilt": Row, "joint_limits": Row}, each the worst part of P1 / P2 / P3.
      closed_chain  checks.motion.closed_chain_row (EPS_CC_POS / EPS_CC_ROT unchanged) on the object pose each arm implies: A = T_left(t), B = T_right(t) G with
                    G = T_right(0)^-1 T_left(0) the grasp relation of the first carry sample (the weld freezes it).  Both are FK of the planned arm joints at the
                    timed DT samples, i.e. the reference the tracker follows (the interpolation between HPP waypoints included).
      obj_tilt      the crate tilt of the timed full_q vs the task's U limit obj_tilt_deg (core/tasks.u_tilt_limit_deg).
      joint_limits  every timed arm sample inside the MJCF joint ranges (_joint_limit_row; USER 2026-12-10 B4 finding).
    Guarantee: sampled at the DT samples; between samples, the tracking error and the contents' COM offset are not covered."""
    from world_model.v2.core import tasks as TK
    from world_model.v2.checks import motion as MO
    from world_model.v2.checks.row import Row
    poses = timed_poses(segs, model)
    if not poses:
        raise ValueError("hpp_static.planned_path_rows: no carry part with a timed reference")
    first = poses[next(p for p in ("P1", "P2", "P3") if p in poses)]
    G = np.linalg.inv(first["TR"][0]) @ first["TL"][0]
    lim = TK.u_tilt_limit_deg(task)
    m = model or _arm_model()
    cc, tl, jl = {}, {}, {}
    for part, v in poses.items():
        cc[part] = MO.closed_chain_row(v["TL"], np.einsum("nij,jk->nik", v["TR"], G), t=v["t"], name="closed_chain")
        mx = float(v["tilt_deg"].max())
        k = int(np.argmax(v["tilt_deg"]))
        ok = bool(mx < lim)
        tl[part] = Row("obj_tilt", ok=ok, margin=float(1.0 - mx / lim), unit="1 - tilt/U", guarantee="sampled" if ok else "refuted",
                       worst=dict(index=k, t=float(v["t"][k]), tilt_deg=mx, limit_deg=lim), n=int(len(v["t"])),
                       assumptions=dict(limit=dict(v=lim, tag="ASSUMED (core/tasks U obj_tilt_deg)"), model="MODEL: crate z axis of the timed HPP full_q vs world z",
                                        sampling="DT samples of the timed reference; tracking error and the contents' COM offset NOT covered"),
                       why="" if ok else f"planned crate tilt {mx:.1f} deg exceeds {lim:.1f} deg in {part} at t={v['t'][k]:.1f} s")
        jl[part] = _joint_limit_row(m, part, v)
    out = {}
    for name, rows in (("closed_chain", cc), ("obj_tilt", tl), ("joint_limits", jl)):
        part = min(rows, key=lambda p: rows[p].margin)
        r = rows[part]
        per = {p: dict(margin=float(x.margin), ok=bool(x.ok), worst=x.worst) for p, x in rows.items()}
        out[name] = dataclasses.replace(r, assumptions={**r.assumptions, "per_part": per, "worst_part": part}, why=("" if r.ok else f"{part}: {r.why}"))
    return out


PLANNED_REFUSAL = dict(closed_chain="hpp_closed_chain", obj_tilt="hpp_obj_tilt", joint_limits="hpp_joint_limit")      # row -> refusal code of the run (runs/carry/hpp_carry)


def admit_plan(task, world, parts, segs, c_lo, c_hi):
    """the static admission of contents mass [c_lo, c_hi] on a whole HPP plan: -> (admission dict as admit, PathSamples, Backend).  Rows: ROWS_COVERED; not covered: ROWS_NOT_COVERED.
    The planned-path rows (planned_path_rows: closed chain, crate tilt) are evaluated on the timed segments and do not depend on the contents: they go in
    st["planned_path"] = {row: Row dict}; a failing one sets st["planned_path_refused"] = [codes] (hpp_closed_chain | hpp_obj_tilt); the caller refuses by name.
    Guarantee: sampled over the HPP samples on `world` (see admit); the module doc lists what the samples do not cover."""
    ps, be = plan_samples(parts, world, segs)
    st = admit(task, world, c_lo, c_hi, ps, be)
    rows = planned_path_rows(task, segs)
    st["planned_path"] = {k: dataclasses.asdict(r) for k, r in rows.items()}
    st["planned_path_refused"] = [(PLANNED_REFUSAL[k], r.why) for k, r in rows.items() if not r.ok]
    return st, ps, be


def c_admit_max(task, world, path, be, tol=0.01, meas=None):
    """largest contents mass c with [c, c] admitted (bisection, as probe._c_admit_max_on: admission is monotone in the mass, MODEL); None if the
    lightest prior member is refused.  meas (A2): judge on a measured COM set instead of the whole interior (a caller that has measured; the probe's own stop rule is on the PRIOR, meas None)."""
    from world_model.v2.backends.carry import probe as PR
    lo, hi = PR.prior_contents(task)
    adm = lambda c: not admit(task, world, c, c, path, be, meas)["action"].startswith("refuse")
    if not adm(lo):
        return None
    if adm(hi):
        return hi
    a, b = lo, hi
    while b - a > tol:
        c = 0.5 * (a + b)
        a, b = (c, b) if adm(c) else (a, c)
    return a
