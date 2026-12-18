"""backends/base_envelope.py -- MuJoCo backend of checks/base_motion (rows base_torque, base_open_content).  SIMULATION ONLY.

BaseEnvelope(task, world, scene)  (protocol base_motion.BaseLoads)
  pose      scene = a planned carry configuration (base_tip_model.held_scenes); None = the compiled swerve scene at the episode start (hold pose).  Arms hold their joints.
  arm ID    mujoco.mj_rne (M qacc + C(q, qd), gravity inside) with the base free joint given the twist / acceleration of a rigid motion about the rotation
            centre c (a_c = R0 [a_bx, a_by, 0], alpha z, w) and the arm qd = qdd = 0; gravcomp zeroed (the motors carry the arm, as backends/carry/envelope.Arms).
  object    point masses: the empty object (ObjectSpec empty_mass / empty_com) + the contents vertex (m, c), a_i = a_c + alpha z x r_i - w^2 r_i;
            F = sum m_i (a_i - g), T_o = sum m_i (p_i - o) x (a_i - g); the lever split is backends/carry/envelope.lever_split (uniform acc = F / M)
            plus the inertial moment T_o - S x acc split equally (the lever rule's own twist split).
  spread    bound on the bodies' spread about their lumped points: |dT| <= (alpha + w^2) (m_c rho_c^2 + m_e rho_e^2), rho_c = diameter of the contents COM
            polytope, rho_e = diameter of the object's geoms (MODEL, conservative); per claw dT / 2, mapped to a joint by |J_ang column|.
  limits    tau = config.tau_limit() (MJCF 100 Nm, USER 11-05), F_cap = (3 kg - gripper) g (payload_envelope.caps), the payload row's definitions.
Helpers: torque_row / open_row / mug_geom for one task, command and acceleration source ("measured" admits; "command" is reported only).
"""
from __future__ import annotations

import copy
import dataclasses
import functools

import mujoco
import numpy as np

from world_model.v2.backends import base_tip_model as BT
from world_model.v2.backends import contents_specs as CS
from world_model.v2.backends import payload_envelope as PE
from world_model.v2.nero import adapters as A
from world_model.v2.robots.nero_arm import config as C
from world_model.v2.backends.carry import envelope as E
from world_model.v2.core.worlds import objects as OB
from world_model.v2.backends.scenes import contents as SC
from world_model.v2.core import tasks as TK
from world_model.v2.core import base_box as BX
from world_model.v2.checks import base_motion as BM
from world_model.v2.checks import base_tip as BTIP
from world_model.v2.checks.row import Row, missing

G = OB.G
Z = np.array([0.0, 0.0, 1.0])
MU_CUP = 0.5          # ASSUMED = scenes.TrayWorld.cup_mu (ceramic on glaze).  MuJoCo's pair rule would use max(cup 0.5, tray 0.6) = 0.6; the lower one is used.
SIDES = ("left", "right")


class BaseEnvelope:
    def __init__(self, task: str, world=None, scene=None):
        self.task = task
        w = CS.build_world(task) if world is None else world
        ep = BT._episode(w) if scene is None else scene
        self.m, self.d = ep.m, ep.d
        m, d = self.m, self.d
        mujoco.mj_forward(m, d)
        self.R0, o, _ = BT._frame(m, d)
        self.c = np.asarray(o, float)                      # rotation centre on the floor, world
        self.base = m.body("base").id
        self.jadr = int(m.jnt_dofadr[m.body_jntadr[self.base]])
        self.arms = SIDES
        self.da = {s: A.arm_addrs(m, s)[1] for s in SIDES}
        self.site = {s: m.site(f"{s}_arm_ee_grasp").id for s in SIDES}
        self.p_claw = {s: d.site_xpos[self.site[s]].copy() for s in SIDES}
        self.J = {}
        for s in SIDES:
            jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
            mujoco.mj_jacSite(m, d, jp, jr, self.site[s])
            self.J[s] = np.vstack([jp[:, self.da[s]], jr[:, self.da[s]]])
        self.o = d.site_xpos[m.site("obj_ref").id].copy()
        ob = m.body("obj").id
        self.Ro = d.xmat[ob].reshape(3, 3).copy()
        spec = CS.spec_from_cell(task, *TK.prior_box(task), world=w)      # contents from the PRIOR box; the empty object / crate size from the world
        self.m_e = float(spec.empty_mass)
        self.p_e = self.Ro @ np.asarray(spec.empty_com, float) + self.o
        self.P = np.asarray(spec.contents.P, float)
        self.rho_c = max((float(np.linalg.norm(a - b)) for a in self.P for b in self.P), default=0.0)
        self.rho_e = self._obj_diameter(ob)
        self.tau_lim = np.broadcast_to(np.asarray(C.tau_limit(), float), (7,)).copy()
        self.grip = float(PE.caps()["pot"]["gripper_mass"])
        self.F_cap = (C.MANUAL["payload_kg"] - self.grip) * G
        self._id_cache = {}

    def com_shifted(self, shift):
        """this envelope with the EMPTY object's COM moved by `shift` (object frame), as base_tip_model.shift_mass_model: the object sits `shift` from where the claws expect it.  The arms, the claw points
        and the arm inverse dynamics (and its cache) are shared."""
        shift = np.asarray(shift, float).reshape(3)
        if not np.any(shift):
            return self
        e = copy.copy(self)
        e.p_e = self.p_e + self.Ro @ shift
        return e

    def _obj_diameter(self, ob):
        pts = []
        for g in range(self.m.ngeom):
            if self.m.geom_bodyid[g] != ob:
                continue
            c, h = self.m.geom_aabb[g, :3], self.m.geom_aabb[g, 3:]
            Rg, pg = self.d.geom_xmat[g].reshape(3, 3), self.d.geom_xpos[g]
            for sx in (-1, 1):
                for sy in (-1, 1):
                    for sz in (-1, 1):
                        pts.append(pg + Rg @ (c + np.array([sx, sy, sz]) * h))
        return max(float(np.linalg.norm(a - b)) for a in pts for b in pts)

    # ---- arm inverse dynamics under the base motion ---------------------------------------------------------------------
    def arm_id(self, a_b, alpha, w2) -> dict:
        """{arm: (7,)} = rne rows of the arm joints: floating model, base rigid motion about c, arm qd = qdd = 0, gravcomp off."""
        key = (round(float(a_b[0]), 9), round(float(a_b[1]), 9), round(float(alpha), 9), round(float(w2), 9))
        if key in self._id_cache:
            return self._id_cache[key]
        m = self.m
        gc = m.body_gravcomp.copy()
        m.body_gravcomp[:] = 0.0
        try:
            dd = mujoco.MjData(m)
            dd.qpos[:] = self.d.qpos
            mujoco.mj_fwdPosition(m, dd)
            Rb = self.d.xmat[self.base].reshape(3, 3)
            r = self.d.xpos[self.base] - self.c
            rh = np.array([r[0], r[1], 0.0])
            w = float(np.sqrt(w2))
            a_c = self.R0 @ np.array([a_b[0], a_b[1], 0.0])
            dd.qvel[:] = 0.0
            dd.qacc[:] = 0.0
            dd.qvel[self.jadr:self.jadr + 3] = w * np.cross(Z, rh)
            dd.qvel[self.jadr + 3:self.jadr + 6] = Rb.T @ (w * Z)
            dd.qacc[self.jadr:self.jadr + 3] = a_c + alpha * np.cross(Z, rh) - w2 * rh
            dd.qacc[self.jadr + 3:self.jadr + 6] = Rb.T @ (alpha * Z)
            mujoco.mj_comVel(m, dd)                           # rne reads cvel / cdof_dot: without this the velocity terms (centrifugal) are dropped
            res = np.zeros(m.nv)
            mujoco.mj_rne(m, dd, 1, res)
        finally:
            m.body_gravcomp[:] = gc
        out = {s: res[self.da[s]].copy() for s in SIDES}
        self._id_cache[key] = out
        return out

    # ---- object wrench + lever split --------------------------------------------------------------------------------------
    def _accel_at(self, p, a_b, alpha, w2):
        rh = np.array([p[0] - self.c[0], p[1] - self.c[1], 0.0])
        return self.R0 @ np.array([a_b[0], a_b[1], 0.0]) + alpha * np.cross(Z, rh) - w2 * rh

    def claw_wrenches(self, vertex, a_b, alpha, w2):
        """{arm: (F (3,), T (3,))} the lever-split wrench each claw applies to the object (world axes, T about the claw point)."""
        mc, cobj = float(vertex[0]), np.asarray(vertex[1], float)
        pc = self.Ro @ cobj + self.o
        ms, ps = (self.m_e, mc), (self.p_e, pc)
        up = np.array([0.0, 0.0, G])
        F = np.zeros(3)
        T = np.zeros(3)
        for mi, pi in zip(ms, ps):
            acc = self._accel_at(pi, a_b, alpha, w2) + up
            F += mi * acc
            T += mi * np.cross(pi - self.o, acc)
        Mtot = self.m_e + mc
        S = self.m_e * (self.p_e - self.o) + mc * (pc - self.o)
        acc_c = F / Mtot
        FL, TL, FR, TR = E.lever_split(Mtot, acc_c, S, self.o, self.p_claw["left"], self.p_claw["right"])
        dT = T - np.cross(S, acc_c)                          # inertial moment beyond the uniform-acceleration part
        return {"left": (FL, TL + 0.5 * dT), "right": (FR, TR + 0.5 * dT)}

    def loads(self, vertex, a_b, alpha, w2) -> dict:
        idr = self.arm_id(a_b, alpha, w2)
        wr = self.claw_wrenches(vertex, a_b, alpha, w2)
        out = {}
        for s in SIDES:
            F, T = wr[s]
            out[s] = (idr[s] + self.J[s].T @ np.concatenate([F, T]), float(F[2]))
        return out

    def claw_fz(self, vertex, a_b, alpha, w2) -> dict:
        """{arm: signed Fz} MODEL of the claw_dynamic row (checks/base_motion docstring): Fz_{L,R} = F_z / 2 +- (T_q . n) / (2 g_y); q = claw midpoint, g_y = half span, u = claw axis (right -> left, horizontal),
        n = u x z, F_z = sum m_i (a_iz + g), T_q = sum m_i (p_i - q) x (a_i + g z) over the empty crate and the contents vertex, a_i = the base motion at p_i (_accel_at)."""
        mc, cobj = float(vertex[0]), np.asarray(vertex[1], float)
        pc = self.Ro @ cobj + self.o
        pl, pr = self.p_claw["left"], self.p_claw["right"]
        q = 0.5 * (pl + pr)
        d = np.array([pl[0] - pr[0], pl[1] - pr[1], 0.0])
        gy = 0.5 * float(np.linalg.norm(d))
        n = np.cross(d / (2.0 * gy), Z)
        Fz, Tq = 0.0, np.zeros(3)
        for mi, pi in zip((self.m_e, mc), (self.p_e, pc)):
            acc = self._accel_at(pi, a_b, alpha, w2) + np.array([0.0, 0.0, G])
            Fz += mi * acc[2]
            Tq += mi * np.cross(pi - q, acc)
        dm = float(Tq @ n) / (2.0 * gy)
        return {"left": 0.5 * Fz + dm, "right": 0.5 * Fz - dm}

    def claw_spread(self, vertex, alpha, w2) -> float:
        """extra |Fz| per claw from the bodies' spread about their lumped points: the same |dT| bound as spread() carried by the Fz couple, dT / (2 g_y) (MODEL, conservative)."""
        gy = 0.5 * float(np.linalg.norm((self.p_claw["left"] - self.p_claw["right"])[:2]))
        return (alpha + w2) * (float(vertex[0]) * self.rho_c ** 2 + self.m_e * self.rho_e ** 2) / (2.0 * gy)

    def spread(self, vertex, alpha, w2) -> dict:
        dT = (alpha + w2) * (float(vertex[0]) * self.rho_c ** 2 + self.m_e * self.rho_e ** 2)
        return {s: 0.5 * dT * np.linalg.norm(self.J[s][3:], axis=0) for s in SIDES}


@functools.lru_cache(maxsize=4)
def envelope(task: str) -> BaseEnvelope:
    return BaseEnvelope(task)


def _no_box(name: str, cmd: float) -> Row:
    return missing(name, f"no measured acceleration box at command {cmd:g} (card entry missing, not usable or not finite)")


def torque_row(task: str, contents, cmd: float, source: str = "measured", world=None):
    """base_torque row of `contents` (OB.Contents) on task at command `cmd`; source "measured" admits (sampled), "command" is reported only (proof of the model).  No box at cmd -> MISSING."""
    accs = BT.accels(cmd, source)
    if accs is None:
        return _no_box("base_torque", cmd)
    if CS.is_set_world(world):      # M4: the row must hold at every crate-size vertex; the worst is returned
        sv = CS.size_vertices(world)
        return CS.worst_row([BM.torque_row(BaseEnvelope(task, w), CS.contents_at(contents, w), accs) for _, w in sv], [l for l, _ in sv])
    env = envelope(task) if world is None else BaseEnvelope(task, world)
    return BM.torque_row(env, contents, accs)


def claw_row(task: str, contents, cmd: float, source: str = "measured", world=None):
    """claw_dynamic row (checks/base_motion.claw_dynamic_row) of `contents` on task at command `cmd`: the per-claw payload row on the base motion, SAME acceleration boxes as base_tip (BT.accels).  No box at cmd -> MISSING."""
    accs = BT.accels(cmd, source)
    if accs is None:
        return _no_box("claw_dynamic", cmd)
    if CS.is_set_world(world):
        sv = CS.size_vertices(world)
        return CS.worst_row([BM.claw_dynamic_row(BaseEnvelope(task, w), CS.contents_at(contents, w), accs) for _, w in sv], [l for l, _ in sv])
    env = envelope(task) if world is None else BaseEnvelope(task, world)
    return BM.claw_dynamic_row(env, contents, accs)


def mug_geom(task: str) -> BM.MugGeom:
    """MODEL / ASSUMED mug of the tray scenes (objects.CUP + scenes constants).  z_c: the mug is a solid cylinder (COM H/2, scenes.py) and the fill sits on the
    inner bottom (COM CUP_BOT + h/2, h = m_f / (rho pi r_in^2)); z_c(m_f) is monotone, so the highest is at an end of the fill interval."""
    D, H = OB.CUP["D"], OB.CUP["H"]
    mc = OB.CUP["empty"]

    def zc(mf):
        h = mf / (OB.WATER * np.pi * SC.CUP_RIN ** 2)
        return (mc * H / 2 + mf * (SC.CUP_BOT + h / 2)) / (mc + mf)

    z_hi = max(zc(0.0), zc(OB.CUP["fill_max_kg"]))
    return BM.MugGeom(D, H, H - OB.CUP["freeboard_min"], MU_CUP, float(z_hi),
                      labels=dict(mug_labels=dict(geometry="ASSUMED mug D/H/fill (objects.CUP); fill up to the freeboard_min below the lip",
                                           mu_cup=f"ASSUMED {MU_CUP} (= scenes.TrayWorld.cup_mu; the sim pair rule uses 0.6 with the tray)",
                                           zc="MODEL: solid cylinder COM H/2, fill on the inner bottom; max over the fill interval")))


def mug_corners(task: str, footprint: str = "tray", world=None, mm=None):
    """mug positions [m] from the rotation centre, in B: the tray footprint corners (ASSUMED A10; 'cups' = the cup-centre rectangle, smaller).  mm: the mass model to read the object frame from."""
    mm = BT.mass_model(task, world) if mm is None else mm
    if footprint == "tray":
        hx, hy = OB.TRAY["lx"] / 2, OB.TRAY["ly"] / 2
    else:
        hx, hy = OB.TRAY["lx"] / 2 - OB.CUP["D"] / 2, OB.TRAY["ly"] / 2 - OB.CUP["D"] / 2
    return np.array([(mm.obj_R @ np.array([sx * hx, sy * hy, 0.0]) + mm.obj_p)[:2] for sx in (-1, 1) for sy in (-1, 1)])


def open_row(task: str, cmd: float, source: str = "measured", footprint: str = "tray", world=None):
    """base_open_content row (tray tasks only).  No box at cmd -> MISSING."""
    accs = BT.accels(cmd, source)
    if accs is None:
        return _no_box("base_open_content", cmd)
    return BM.open_content_base_row(mug_geom(task), mug_corners(task, footprint, world), accs)


def plan_lift_note(wp):
    """11-17: the base rows are evaluated at the HOLD pose (the episode start), not at the plan's carry pose.  The plan lifts the object (steps before the base move) by `lift_dz`
    and the arms move with it: NOT modelled (ASSUMED: the hold-pose tip / torque rows stand in for the carry pose).  -> dict (the rows' assumptions["plan_pose"]) or None (no wp)."""
    if wp is None:
        return None
    ib = min((int(b[0]) for b in (getattr(wp, "base", ()) or ())), default=len(wp.deltas))
    dz = float(sum(float(d[2]) for d in wp.deltas[:ib]))
    return dict(pose="hold pose (episode start)", plan_lift_dz_m=round(dz, 4), steps_before_base_move=list(wp.names[:ib]),
                modelled=False, tag="ASSUMED: plan lift not modelled (object and arm masses evaluated at the hold pose, not at the carry pose)")


PLAN_POSES_TAG = "sampled: every row at each planned carry configuration listed (arms and object relative to the base, backends/hpp_static.held_poses); between them not covered"


def _worst_pose(rows, keys):
    """ONE row over the planned carry configurations: ok = every one ok, margin = the smallest; the configuration is named in worst["plan_pose"] and assumptions["plan_poses"]."""
    r = CS.worst_row(rows, keys)
    ass, worst = dict(r.assumptions or {}), r.worst
    sv = ass.pop("size_vertices", None)
    if isinstance(worst, dict) and "size_vertex" in worst:
        worst = dict(worst)
        worst["plan_pose"] = worst.pop("size_vertex")
    ass["plan_poses"] = dict(tag=PLAN_POSES_TAG, keys=list(keys), worst=(sv or {}).get("worst_vertex", ass.pop("size_vertex", keys[0])), n=len(keys))
    return dataclasses.replace(r, assumptions=ass, worst=worst)


def pick_command_held(task: str, spec, poses, cmds, source: str = "measured", world=None):
    """pick_command on the PLAN's own carry configurations: every base row at every HeldPose of `poses` (the configurations of the parts that drive the base) x the crate-size vertices of a set world; the
    tip, torque and claw rows also x the crate-pose COM corners (the object sits off the measured pose); the tip minus the set allowance, as base_tip_model.pick_command.  Same acceleration boxes, limits and row functions as pick_command; only the pose differs.
    -> (cmd | None, {cmd: {row name: Row}})."""
    if not poses:
        raise ValueError("pick_command_held: no planned carry configuration")
    cmds = tuple(cmds)
    is_set = CS.is_set_world(world)
    sv = CS.size_vertices(world) if is_set else [("nominal", CS.build_world(task) if world is None else world)]
    shifts = OB.com_shifts(CS.com_offset_hw(world)) if is_set else [("c0", np.zeros(3))]
    accs, poly, tray = {x: BT.accels(x, source) for x in cmds}, BT.polygons(task), TK.task(task).kind == "tray"
    keys = [p.key for p in poses]
    per, labs = {x: {} for x in cmds}, {}
    for lab, w in sv:
        c0 = CS.contents_at(spec.contents, w) if is_set else spec.contents
        sc = [(BaseEnvelope(task, w, s), BT.mass_model(task, w, scene=s)) for _, s in BT.held_scenes(w, poses)]
        for cl, sh in shifts:
            cont = c0 if not np.any(sh) else OB.Contents(c0.m_lo, c0.m_hi, np.asarray(c0.P, float) + sh, dict(c0.labels), c0.meas)
            for x in cmds:
                a = accs[x]
                fs = {"base_tip": lambda e, mm: BTIP.tip_row(BT.shift_mass_model(mm, sh), cont, poly, a), "base_torque": lambda e, mm: BM.torque_row(e.com_shifted(sh), cont, a),
                      "claw_dynamic": lambda e, mm: BM.claw_dynamic_row(e.com_shifted(sh), cont, a)}
                if tray and cl == shifts[0][0]:                         # the mug corners are the footprint's: no COM enters this row
                    fs["base_open_content"] = lambda e, mm: BM.open_content_base_row(mug_geom(task), mug_corners(task, "tray", w, mm), a)
                for k, f in fs.items():
                    per[x].setdefault(k, []).append(_worst_pose([_no_box(k, x) if a is None else f(e, mm) for e, mm in sc], keys))
                    if x == cmds[0]:
                        labs.setdefault(k, []).append(lab if len(shifts) == 1 else f"{lab}|{cl}")
    rows = {x: {k: (BT.set_tip_row(v, labs[k]) if k == "base_tip" and is_set else CS.worst_row(v, labs[k])) for k, v in per[x].items()} for x in cmds}
    ok = [x for x in cmds if all(r.ok for r in rows[x].values())]
    return (max(ok) if ok else None), rows


def pick_command(task: str, spec, cmds=None, source: str = "measured", wp=None, world=None):
    """the base command of the admission (design section 3): the HIGHEST command at which every base row passes on spec.contents (Theta_t): base_tip, base_torque, claw_dynamic and (tray
    tasks only) base_open_content, all on the acceleration box of `source` ("measured" = the MPC card, sampled; "command" is for comparison only).  cmds None = the card's commands.
    Robot masses and the arm envelope are the scene of `world` (geometry: crate size, object / counter pose; None = the task's default scene); the hidden contents enter only through spec.contents.
    A command without a box has MISSING rows (never ok).  cmds None = the card's commands up to core/base_box.ROUTE_CMD (USER 2026-12-04 "Always 0.1": routes are checked at that
    command, so the carry is not driven faster).  -> (cmd | None, {cmd: {row name: Row}}); None = no command passes -> refuse."""
    cmds = tuple(x for x in BT.card_commands() if float(x) <= BX.ROUTE_CMD + 1e-9) if cmds is None else tuple(cmds)
    if CS.is_set_world(world):      # M4: every row at every crate-size vertex (single-world path below, unchanged); the worst vertex per row is the command's row
        sv = CS.size_vertices(world)
        per = [pick_command(task, type("S", (), {"contents": CS.contents_at(spec.contents, w)})(), cmds, source, wp, w)[1] for _, w in sv]
        rows = {x: {k: CS.worst_row([p[x][k] for p in per], [l for l, _ in sv]) for k in per[0][x] if k != "base_tip"} for x in cmds}
        tip = BT.pick_command(task, spec, cmds, source, world=world)[1]      # base_tip: BT's own path = worst over size vertices x the 8 COM corners (G2b, user 11-20); not duplicated here
        note = plan_lift_note(wp)
        for x in cmds:
            if note is not None:
                tip[x].assumptions = dict(tip[x].assumptions or {}, plan_pose=note)
            rows[x] = {k: (tip[x] if k == "base_tip" else rows[x][k]) for k in per[0][x]}
        ok = [x for x in cmds if all(r.ok for r in rows[x].values())]
        return (ok[-1] if ok else None), rows
    rows, best = {}, None
    note = plan_lift_note(wp)      # record only: the decision is unchanged
    for x in cmds:
        accs = BT.accels(x, source)
        r = {"base_tip": _no_box("base_tip", x) if accs is None else BTIP.tip_row(BT.mass_model(task, world), spec.contents, BT.polygons(task), accs),
             "base_torque": torque_row(task, spec.contents, x, source, world),
             "claw_dynamic": claw_row(task, spec.contents, x, source, world)}
        if TK.task(task).kind == "tray":
            r["base_open_content"] = open_row(task, x, source, world=world)
        if note is not None:
            for y in r.values():
                y.assumptions = dict(y.assumptions or {}, plan_pose=note)
        rows[x] = r
        if all(y.ok for y in r.values()):
            best = x
    return best, rows


def yor_caps():
    """the base speed / acceleration caps: the YOR Base defaults (MEASURED from the YOR source, swerve.YOR_MAX_VEL / YOR_MAX_ACCEL); using them as caps is ASSUMED."""
    from world_model.v2.checks import base_bound as BB
    from world_model.v2.robots.yor_base import swerve as SW
    v, a = SW.YOR_MAX_VEL, SW.YOR_MAX_ACCEL
    return BB.Caps(v=float(min(v[0], v[1])), a=float(min(a[0], a[1])), w=float(v[2]), alpha=float(a[2]),
                   src="MEASURED YOR/robot/yor.py:55-56 + base_motor.py:323-324 (swerve.YOR_MAX_VEL / YOR_MAX_ACCEL); used as caps: ASSUMED")


def bound_inverses(task: str, spec, world=None) -> dict:
    """{label: f(w, alpha, a_lin=0) -> {line, alpha, w}} (joint entries): the closed-form inverses of every base row of `task` on spec.contents, over the same vertex sets the rows use
    (crate-size vertices for torque / claw / open content; size vertices x the crate-pose COM corners for the tip, as base_tip_model.pick_command)."""
    sv = CS.size_vertices(world) if CS.is_set_world(world) else [("nominal", world)]
    shifts = OB.com_shifts(CS.com_offset_hw(world)) if CS.is_set_world(world) else [("c0", np.zeros(3))]     # crate-pose COM corners of the SET world
    out = {}                                                                                                   # (as base_tip_model.pick_command; review 12-03 U1)
    for lab, w in sv:
        env = envelope(task) if w is None else BaseEnvelope(task, w)
        c0 = CS.contents_at(spec.contents, w) if w is not None else spec.contents
        out[f"base_torque|{lab}"] = functools.partial(lambda e, c, w_, al, a_=0.0: BM.a_torque(e, c, w=w_, alpha=al, a_lin=a_), env, c0)
        out[f"claw_dynamic|{lab}"] = functools.partial(lambda e, c, w_, al, a_=0.0: BM.a_claw_dynamic(e, c, w=w_, alpha=al, a_lin=a_), env, c0)
        if TK.task(task).kind == "tray":
            mg, cor = mug_geom(task), mug_corners(task, "tray", w)
            out[f"base_open_content|{lab}"] = functools.partial(lambda g, k, w_, al, a_=0.0: BM.a_open_content_base(g, k, w=w_, alpha=al, a_lin=a_), mg, cor)
        mm0 = BT.mass_model(task, w)
        for cl, sh in shifts:
            cont = c0 if not np.any(sh) else OB.Contents(c0.m_lo, c0.m_hi, np.asarray(c0.P, float) + sh, dict(c0.labels), c0.meas)
            mm = BT.shift_mass_model(mm0, sh) if np.any(sh) else mm0
            out[f"base_tip|{lab}|{cl}"] = functools.partial(lambda m_, c, p, w_, al, a_=0.0: BTIP.a_tip_box(m_, c, p, w=w_, alpha=al, a_lin=a_), mm, cont, BT.polygons(task))
    return out


def bound(task: str, spec, world=None, turn_rad: float = np.pi):
    """the admissible base command box of `task` on spec.contents (checks/base_bound.bound over bound_inverses, YOR caps)."""
    from world_model.v2.checks import base_bound as BB
    b = BB.bound(bound_inverses(task, spec, world), yor_caps(), turn_rad)
    b.assumptions = dict(b.assumptions, task=task, world_vertices="crate-size vertices" if CS.is_set_world(world) else "nominal")
    return b
