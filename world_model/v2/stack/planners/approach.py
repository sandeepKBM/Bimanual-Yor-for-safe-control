"""stack/planners/approach.py -- the approach to the grasp: arm pose while the base drives before the grasp, pre-grasp pose, joint paths.  SIMULATION ONLY.   (11-20 plan series B3)

    plan_approach(inp, q_travel, standoff_m) -> Approach      (raises closed_chain.PlanRefused, reason "approach_*")
    approach_for(inp)                         -> Approach      (cached; q_travel = TUCKED_Q, standoff = STANDOFF_M; what closed_chain.geometry_for / plan use)

inp = closed_chain.PlanInputs of the PLANNING world (the base already at its pre-grasp end pose), q0 = the hold pose of the planned grasp.
  pre-grasp pose  q_pre = the hold pose backed off by `standoff_m` along each claw's approach axis (the claw's gripper_base z axis at the hold, MODEL), orientation kept: a Cartesian
                  straight line from the hold, solved with the planner's own SRS chain (closed_chain._dp_chain: joint limits, continuity, margin), claws fully open.
  legs            to_pre = joint-space straight line q_travel -> q_pre (None when they coincide); final = the chain q_pre -> q_hold (the straight approach along the axis).
                  Timing: min-jerk (quintic) path parameter over a cubic spline of the samples, rest to rest; the duration is the smallest that keeps |qd| <= JPATH_SPEED_FRAC x datasheet
                  speed and |qdd| <= closed_chain.QDD_MAX (and >= JPATH_T_MIN_S).
  clearance       robot vs the world at the planning-world base pose along both legs, claws fully open (backend.sweep with q_per_pose): to_pre with the object as an OBSTACLE
                  (load_rides=False), final with the object as the grasp (robot-vs-object pairs exempt, as in every sweep).  < the backend's CLEARANCE_MIN -> PlanRefused.
Labels (AGENTS.md bounds rule): STANDOFF_M, CLOSE_T_S, JPATH_SPEED_FRAC, JPATH_T_MIN_S, JP_STEP_RAD, TUCKED_Q are ASSUMED (below); the clearance is a MODEL sweep, sampled at JP_STEP_RAD.
"""
from __future__ import annotations

import math

import numpy as np

from world_model.v2.stack.planners import base_route as BR
from world_model.v2.stack.planners import closed_chain as CCP
from world_model.v2.stack.types import SIDES

STANDOFF_M = 0.05        # ASSUMED (user-accepted 11-20): the pre-grasp pose = the hold pose backed off this far along the approach axis
CLOSE_T_S = 1.0          # ASSUMED [s]: time the executor gives the claw nut to close on the tabs (phase ("claw", frac, T))
JPATH_SPEED_FRAC = 0.5   # ASSUMED: joint speed of the approach legs as a fraction of the datasheet speed (config.MANUAL)
JPATH_T_MIN_S = 0.5      # ASSUMED [s]: shortest approach leg
JP_STEP_RAD = 0.05       # ASSUMED [rad]: joint-space sampling of a leg for the clearance sweep (inf-norm)
# ASSUMED (owner 11-20): ONE named arm pose, "tucked": claws inside the base footprint (the wheel-module bounding box x +-0.156 m, y -0.416..-0.003 m in the scene's base frame, MODEL).
# Chosen by random search (rng seed 0, 150000 joint samples per arm inside 85% of the MJCF ranges): the claw bodies inside the footprint with a 0.04 m inset, then the candidate pair with
# the largest self clearance (arm-arm, arm-base, arm-floor/counter by nero/clearance.report + nyu_hold._base_clear) and joint margin >= 0.6 rad: 10.2 mm min clearance (> CLEARANCE_MIN 5 mm),
# joint-limit margin 0.62 rad; sweep clearance of the arms and open claws vs every world geom at the scene start pose on worlds 0-49 of box_bookcase: see the tests.
TUCKED_Q = {"left": (1.548, 0.999, 1.7797, -0.3576, 1.5744, 0.2767, -0.9538),
            "right": (-1.5885, 1.0509, 0.4118, 0.2135, 0.0892, 0.3107, -0.2492)}

CLAW_OPEN = 1.0          # opening fraction of the pre-grasp pose (gripper.set_opening: 1 = fully open)


def tucked_q():
    return {s: np.asarray(TUCKED_Q[s], float) for s in SIDES}


class JPiece:
    """one rest-to-rest joint-space leg at the control period; duck-typed like closed_chain.Piece for _q_ref (q / qd / qdd {side}: (n+1, 7), n, T)."""

    def __init__(self, T, q, qd, qdd):
        self.T, self.q, self.qd, self.qdd = float(T), q, qd, qdd

    @property
    def n(self):
        return self.q["left"].shape[0] - 1

    def summary(self):
        return dict(T=round(self.T, 4), qd_max={s: float(np.abs(self.qd[s]).max()) for s in SIDES}, qdd_max=float(max(np.abs(self.qdd[s]).max() for s in SIDES)))


class Approach:
    """to_pre (JPiece | None), final (JPiece), q_travel / q_pre / q_hold {side: (7,)}, standoff_m, info."""

    def __init__(self, q_travel, q_pre, q_hold, to_pre, final, standoff_m, info):
        self.q_travel, self.q_pre, self.q_hold, self.to_pre, self.final, self.standoff_m, self.info = q_travel, q_pre, q_hold, to_pre, final, standoff_m, info

    def q_arm(self, arms):
        """the arm pose held while the base drives before the grasp: "pregrasp" -> q_pre, "tucked" -> q_travel (= TUCKED_Q)."""
        if arms not in ("pregrasp", "tucked"):
            raise ValueError(f"arms {arms!r}: expected pregrasp | tucked")
        return self.q_pre if arms == "pregrasp" else self.q_travel


def approach_axis(inp, side):
    """world unit vector of the claw approach axis (gripper_base z) at the hold pose (MODEL: read from the compiled model by FK at q0)."""
    arm = inp.arms[side]
    arm.fk(inp.q0[side])
    return arm.d.xmat[inp.m.body(f"{side}_arm_gripper_base").id].reshape(3, 3)[:, 2].copy()


def pre_grasp_q(inp, standoff_m=STANDOFF_M):
    """{side: q_pre (7,)} and {side: chain (N, 7) pre -> hold}: the Cartesian back-off from the hold pose along -approach, solved with the planner's SRS chain."""
    n = max(3, int(math.ceil(standoff_m / CCP.DS - 1e-9)))
    qp, ch = {}, {}
    for s in SIDES:
        app = approach_axis(inp, s)
        offs = np.array([-app * standoff_m * f for f in np.linspace(0.0, 1.0, n + 1)])
        psis = CCP._psi_grid(inp.arms[s], inp.q0[s])[0]
        try:
            c = CCP._dp_chain(inp.arms[s], inp.T0[s], offs, inp.q0[s], psis)
        except CCP.PlanRefused as e:
            raise CCP.PlanRefused(f"pre-grasp pose ({standoff_m} m back along the approach axis): {e}", reason="approach_standoff", arm=s, inner=str(e)) from e
        ch[s] = c["q"][::-1].copy()
        qp[s] = ch[s][0]
    return qp, ch


def _time_leg(Q):
    """Q = {side: (N, 7)} samples of one leg (same N) -> JPiece (rest to rest, quintic path parameter over a cubic spline)."""
    from scipy.interpolate import CubicSpline
    N = Q["left"].shape[0]
    u = np.linspace(0.0, 1.0, N)
    cs = {s: CubicSpline(u, Q[s], axis=0, bc_type="clamped") for s in SIDES}
    vlim = JPATH_SPEED_FRAC * CCP.vlim()

    def eval_(T):
        n = int(math.ceil(T / CCP.DT))
        tau = np.linspace(0.0, 1.0, n + 1)
        uu = 10 * tau**3 - 15 * tau**4 + 6 * tau**5
        ud = (30 * tau**2 - 60 * tau**3 + 30 * tau**4) / (n * CCP.DT)
        udd = (60 * tau - 180 * tau**2 + 120 * tau**3) / (n * CCP.DT) ** 2
        q = {s: cs[s](uu) for s in SIDES}
        qd = {s: cs[s](uu, 1) * ud[:, None] for s in SIDES}
        qdd = {s: cs[s](uu, 2) * ud[:, None] ** 2 + cs[s](uu, 1) * udd[:, None] for s in SIDES}
        return n * CCP.DT, q, qd, qdd

    T = JPATH_T_MIN_S
    for _ in range(4):
        T, q, qd, qdd = eval_(T)
        rv = max(float((np.abs(qd[s]) / vlim).max()) for s in SIDES)
        ra = max(float(np.abs(qdd[s]).max()) for s in SIDES) / CCP.QDD_MAX
        f = max(rv, math.sqrt(ra))
        if f <= 1.0 + 1e-9:
            break
        T *= f * 1.001
    return JPiece(T, q, qd, qdd)


def _linear_leg(qa, qb):
    n = max(2, int(math.ceil(max(float(np.abs(qb[s] - qa[s]).max()) for s in SIDES) / JP_STEP_RAD - 1e-9)) + 1)
    return {s: np.linspace(qa[s], qb[s], n) for s in SIDES}


def _sweep_leg(be, world, Q, load_rides, what, clr):
    p0 = be.start_pose(world)
    N = Q["left"].shape[0]
    qs = [{s: Q[s][i] for s in SIDES} for i in range(N)]
    r = be.sweep(world, [(i, *p0) for i in range(N)], q_per_pose=qs, load_rides=load_rides, claw_frac=CLAW_OPEN, clearance_min=clr)
    if r["min_dist"] < clr:
        w = r["worst"]
        raise CCP.PlanRefused(f"grasp approach, {what}: {w['group']} geom {w['pair'][0]} vs world geom {w['pair'][1]} at {r['min_dist'] * 1e3:.1f} mm (need >= {clr * 1e3:.1f} mm)",
                              reason="approach_clearance", leg=what, dist_m=float(r["min_dist"]), pair=list(w["pair"]))
    return dict(min_dist_m=float(r["min_dist"]), worst=r["worst"], n_samples=int(N), load_rides=bool(load_rides))


def plan_approach(inp, q_travel, standoff_m=STANDOFF_M, backend=None, check=True):
    """see the module doc.  q_travel = {side: q (7,)} the arm pose at the start of the plan (TUCKED_Q for a free start)."""
    q_travel = {s: np.asarray(q_travel[s], float) for s in SIDES}
    q_pre, chain = pre_grasp_q(inp, standoff_m)
    q_hold = {s: np.asarray(inp.q0[s], float) for s in SIDES}
    same = max(float(np.abs(q_travel[s] - q_pre[s]).max()) for s in SIDES) < 1e-6
    to_pre = None if same else _time_leg(_linear_leg(q_travel, q_pre))
    final = _time_leg({s: chain[s] for s in SIDES})
    info = dict(standoff_m=float(standoff_m), standoff_tag="ASSUMED (user-accepted 11-20)", T_to_pre=None if to_pre is None else to_pre.T, T_final=final.T,
                speed_frac=JPATH_SPEED_FRAC, speed_frac_tag="ASSUMED", margin_pre={s: float(np.minimum(q_pre[s] - inp.arms[s].lo, inp.arms[s].hi - q_pre[s]).min()) for s in SIDES})
    if check:
        be = backend or CCP._BASE_BACKEND or BR.default_backend()
        clr = float(getattr(be, "CLEARANCE_MIN", 0.005))
        legs = {}
        if to_pre is None:                                     # the pre-grasp pose itself, object as an obstacle
            legs["pre_pose"] = _sweep_leg(be, inp.world, {s: q_pre[s][None, :].repeat(2, 0) for s in SIDES}, False, "pre-grasp pose", clr)
        else:
            legs["to_pre"] = _sweep_leg(be, inp.world, _linear_leg(q_travel, q_pre), False, "travel pose -> pre-grasp pose", clr)
        legs["final"] = _sweep_leg(be, inp.world, {s: chain[s] for s in SIDES}, True, "pre-grasp pose -> hold pose", clr)
        info["clearance"] = dict(legs, clearance_min_m=clr, tag="MODEL sweep (convex-hull GJK) at the planning-world base pose, claws fully open, sampled at JP_STEP_RAD / the chain samples")
    return Approach(q_travel, q_pre, q_hold, to_pre, final, float(standoff_m), info)


_APPROACH = {}


def approach_for(inp):
    k = inp.key()
    if k not in _APPROACH:
        _APPROACH[k] = plan_approach(inp, tucked_q(), STANDOFF_M)
    return _APPROACH[k]
