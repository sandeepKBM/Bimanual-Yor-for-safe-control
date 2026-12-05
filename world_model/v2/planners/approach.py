"""planners/approach.py -- the approach to the grasp: arm pose while the base drives before the grasp, pre-grasp pose, collision-free joint paths.  SIMULATION ONLY.   (11-20 plan series B3, approach planner)

    plan_approach(inp, q_travel, standoff_m) -> Approach      (raises closed_chain.PlanRefused, reason "approach_*")
    approach_for(inp)                         -> Approach      (cached; q_travel = TUCKED_Q, standoff = the longest of STANDOFF_LIST_M that clears, Approach.standoff_m; what closed_chain.geometry_for / plan use)

inp = closed_chain.PlanInputs of the PLANNING world (the base already at its pre-grasp end pose), q0 = the hold pose of the planned grasp.

  pre-grasp pose  q_pre = the hold pose backed off by `standoff_m` along an APPROACH AXIS d (the claws move along +d into the grasp), orientation kept: a Cartesian straight line
                  hold -> hold - standoff d solved with the planner's own SRS chain (closed_chain._dp_chain: joint limits, joint continuity, margin).  Axis candidates, in this fixed order:
                    claw_z       d = the claw's gripper_base z axis at the hold (MODEL, FK at q0)  -- what 11-20 B3 used
                    world_down   d = world -z (descend onto the tab from above)
                    bisector     d = unit(claw_z + world_down)
                    yaw+15 yaw-15 yaw+30 yaw-30   d = claw_z turned about the world z axis by that many degrees (ADDITION to the three above, ASSUMED: the jaws straddle the horizontal tab
                                 plate, so a horizontal slide at a yaw offset keeps them straddling; it changes the pre-grasp pose by up to 0.025 m sideways and can bring the chain inside the joint limits)
                  The first axis whose chain exists AND whose legs are clear is used (Approach.method["axis"]).  The jaws open along the world z axis (nyu_hold.JAW, MODEL), so the tab is a horizontal plate between an upper and a lower jaw: an axis with a z component moves the lower jaw
                  towards the tab by standoff x |d_z| (MODEL), which needs the open pad gap G at the tab depth to be >= tab thickness + 2 CLEARANCE_MIN + 2 standoff |d_z|.  No axis is dropped a priori:
                  the sweep decides (the pad-tab and jaw-counter pairs fail for world_down and bisector on the worlds scanned, see the report) and info["tried"] keeps the pair and distance per try.
  claw opening    the claws stay at ONE opening fraction `claw_open` over the whole approach (travel, pre-grasp pose, final leg): the first of OPEN_FRACS (widest first) for which the legs are clear.
                  Fully open (1.0) fans the jaws out so far that the lower jaw penetrates the counter at the hold pose on worlds whose tab is low (MODEL sweep, world 2: -16 mm).
                  NOTE for the executor / base_route.check_pre: they must use Approach.claw_open (they use 1.0 today).
  legs            to_pre = the travel path q_travel -> q_pre (None when they coincide); final = the chain q_pre -> q_hold (straight along the axis).
                  Travel methods, first that passes wins (Approach.method["travel"]):
                    joint_line  joint-space straight line q_travel -> q_pre
                    via         per arm: Cartesian lift straight up (chain) to VIA_CLEAR_M above the highest support / object top near the claws (backend geometry), joint-space transfer at that
                                height to the top of the descent, Cartesian descent (chain) to q_pre
                    rrt         seeded RRT-Connect in the 14-D joint space (both arms), edges checked at JP_STEP_RAD, then random shortcut smoothing; deterministic for a given input
                  Timing: min-jerk (quintic) path parameter over a cubic spline of the samples, rest to rest; the duration is the smallest that keeps |qd| <= JPATH_SPEED_FRAC x datasheet
                  speed and |qdd| <= closed_chain.QDD_MAX (and >= JPATH_T_MIN_S).
  hold opening    the LAST opening candidate is the hold's own jaw state (hold_open_frac = nyu_hold.hold_opening, read from the code), so the final leg ends at the solved hold geometry (method
                  claw_open_label "hold").  Its claw-vs-own-tab threshold is min(GRASP_CLEARANCE_M, the gap the hold itself realizes at the last sample) (MODEL): the hold design is not
                  realized exactly (V-shaped jaws, hull GJK: 1.36 mm vs the nominal 2 mm on world 2), so requiring the nominal gap would refuse the hold pose itself.  Every other pair: CLEARANCE_MIN.
  tab edge axes   tab_edge+ / tab_edge-: the long edge of the grasped tab (the tab geom's y axis, MODEL), signs agreeing / opposing claw_z.  Sliding along the long edge keeps both pads parallel to the
                  tab faces while the jaws slide on, so it is the exact in-plane slide; claw_z is the gripper axis measured at the hold and differs from it by the solver's alignment tolerance.
                  The opposite sign comes from the crate side; the sweep refuses it when it hits the crate walls.
  clearance       TRAVEL legs: robot vs the world at the planning-world base pose, claws at `claw_open`, along the TIMED path (samples <= JP_STEP_RAD apart): backend.sweep with the object as an
                  OBSTACLE (load_rides=False), plus the self clearance (left vs right arm, arms vs base / lift / wheels) by the compiled model, threshold CLEARANCE_MIN.
                  FINAL leg: computed by the routine that certifies the hold pose (nyu_hold._pose_clear on the hold scene, see _Pairs), so its last sample IS the hold certificate; per-pair rule:
                  claw vs its own tab >= GRASP_CLEARANCE_M (ASSUMED user 11-03; the hold jaw state: min of that and the realized hold gap, MODEL), every other pair >= CLEARANCE_MIN (ASSUMED 5 mm).
Labels (AGENTS.md bounds rule): STANDOFF_LIST_M (STANDOFF_M = its first entry), CLOSE_T_S, JPATH_SPEED_FRAC, JPATH_T_MIN_S, JP_STEP_RAD, TUCKED_Q, OPEN_FRACS, OWN_TAB_TOL_M, VIA_CLEAR_M, VIA_NEAR_M, RRT_* , SELF_STATIC_M are ASSUMED (below);
the clearance is a MODEL sweep, sampled at JP_STEP_RAD ("sampled" guarantee type, not a proof).
"""
from __future__ import annotations

import dataclasses
import importlib
import math

import numpy as np

from world_model.v2.backends import base_route as BR
from world_model.v2.planners import closed_chain as CCP
from world_model.v2.core.types import SIDES

STANDOFF_LIST_M = (0.05, 0.035, 0.02)   # ASSUMED (user 11-20): pre-grasp stand-off candidates [m], tried in this order, the LONGEST that clears wins (plan_approach_list)
STANDOFF_M = STANDOFF_LIST_M[0]          # ASSUMED (user 11-20): the first (longest) candidate; the name other code reads.  The chosen one is Approach.standoff_m
CLOSE_T_S = CCP.CLOSE_T_S   # ASSUMED [s]: closed_chain.CLOSE_T_S (the claw close time of the grasp segment)
JPATH_SPEED_FRAC = 0.5   # ASSUMED: joint speed of the approach legs as a fraction of the datasheet speed (config.MANUAL)
JPATH_T_MIN_S = 0.5      # ASSUMED [s]: shortest approach leg
JP_STEP_RAD = 0.05       # ASSUMED [rad]: joint-space sampling of a leg for the clearance sweep (inf-norm)
# ASSUMED (owner 11-20): ONE named arm pose, "tucked": claws inside the base footprint (the wheel-module bounding box x +-0.156 m, y -0.416..-0.003 m in the scene's base frame, MODEL).
# Chosen by random search (rng seed 0, 150000 joint samples per arm inside 85% of the MJCF ranges): the claw bodies inside the footprint with a 0.04 m inset, then the candidate pair with
# the largest self clearance (arm-arm, arm-base, arm-floor/counter by nero/clearance.report + nyu_hold._base_clear) and joint margin >= 0.6 rad: 10.2 mm min clearance (> CLEARANCE_MIN 5 mm),
# joint-limit margin 0.62 rad; sweep clearance of the arms and open claws vs every world geom at the scene start pose on worlds 0-49 of box_bookcase: see the tests.
TUCKED_Q = {"left": (1.548, 0.999, 1.7797, -0.3576, 1.5744, 0.2767, -0.9538),
            "right": (-1.5885, 1.0509, 0.4118, 0.2135, 0.0892, 0.3107, -0.2492)}

CLAW_OPEN = 1.0          # the widest opening fraction (gripper.set_opening: 1 = fully open); the approach starts its search here
OPEN_FRACS = (1.0, 0.8, 0.6, 0.5, 0.4)   # ASSUMED: opening fractions tried, widest first (the claw opening of the whole approach; hold opening is 0.216, nyu_hold.hold_finger_frac, the jaws are still >= 5 mm clear of the tab at 0.3 on the worlds probed)
AXES = ("claw_z", "tab_edge+", "tab_edge-", "world_down", "bisector", "yaw+15", "yaw-15", "yaw+30", "yaw-30")   # ASSUMED: approach-axis candidates, in this order (see the module doc); the first three are the owner's, the yaw fan is an addition (claw_z turned about world z, so the jaws still straddle the tab plate)
VIA_CLEAR_M = 0.08       # ASSUMED [m]: the via route's height above the highest obstacle top near the claws
VIA_NEAR_M = 0.30        # ASSUMED [m]: a support counts as "near the claws" when its xy rectangle, grown by this, holds a claw start / pre-grasp position
RRT_MAX_ITERS = 150      # ASSUMED: RRT-Connect iterations (each = one extend + one connect)
RRT_STEP_RAD = 0.25      # ASSUMED [rad]: RRT extension step (inf-norm, 14-D)
RRT_GOAL_BIAS = 0.15     # ASSUMED: probability that the random sample is the root of the other tree
RRT_SEED = 0             # ASSUMED: the RRT's RNG seed (fixed; the path is deterministic for a given input)
RRT_SHORTCUT_ITERS = 30  # ASSUMED: random shortcut attempts after a path is found
RRT_LIMIT_PAD_RAD = 0.02  # ASSUMED [rad]: random samples stay this far inside the MJCF joint limits
OWN_TAB_TOL_M = 1e-4     # ASSUMED [m]: slack on the hold-jaw-state own-tab floor (the spline between two chain samples dips up to 13 microns below the hold gap on world 38; 0.1 mm covers that interpolation noise)
SELF_STATIC_M = 0.001    # ASSUMED [m]: a self-collision geom pair that is closer than this at BOTH the travel and the hold pose is a mounting contact (arm base on the lift column) and is not checked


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
    """to_pre (JPiece | None), final (JPiece), q_travel / q_pre / q_hold {side: (7,)}, standoff_m, info, method (dict: axis, travel, claw_open, ...), claw_open (the opening fraction of the whole approach)."""

    def __init__(self, q_travel, q_pre, q_hold, to_pre, final, standoff_m, info, method=None, claw_open=CLAW_OPEN):
        self.q_travel, self.q_pre, self.q_hold, self.to_pre, self.final, self.standoff_m, self.info = q_travel, q_pre, q_hold, to_pre, final, standoff_m, info
        self.method = dict(method or {})
        self.claw_open = float(claw_open)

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


def approach_dir(inp, side, axis="claw_z"):
    """world unit vector d of the claw's motion into the grasp for the axis candidate `axis` (see AXES)."""
    a = approach_axis(inp, side)
    if axis == "claw_z":
        return a
    down = np.array([0.0, 0.0, -1.0])
    if axis == "world_down":
        return down
    if axis == "bisector":
        b = a + down
        return b / np.linalg.norm(b)
    if axis in ("tab_edge+", "tab_edge-"):
        e = _tab_edge(inp, side)
        e = e if float(e @ a) >= 0.0 else -e                      # "+" = the sign of the long edge that agrees with claw_z
        return e if axis == "tab_edge+" else -e
    if axis.startswith("yaw"):                                   # claw_z turned about the world z axis by +-N degrees (horizontal stays horizontal)
        th = math.radians(float(axis[3:]))
        c, sn = math.cos(th), math.sin(th)
        return np.array([c * a[0] - sn * a[1], sn * a[0] + c * a[1], a[2]])
    raise ValueError(f"axis {axis!r}: expected one of {AXES}")


def _tab_edge(inp, side):
    """MODEL: world unit vector along the long edge of the tab the claw of `side` grasps (the tab geom's own y axis; the tab is a box of cross-section TAB_X x TAB_Z, long in y), read from the
    compiled model with the object at its start pose.  Sliding the claw along it keeps both pads parallel to the tab faces."""
    mj = importlib.import_module("mujoco")
    d = mj.MjData(inp.m)
    mj.mj_kinematics(inp.m, d)
    g = inp.m.geom(f"tab_{side}").id
    e = d.geom_xmat[g].reshape(3, 3)[:, 1].copy()
    return e / np.linalg.norm(e)


def hold_open_frac(inp):
    """the opening fraction of the hold's own jaw state: nyu_hold.hold_opening (the opening set_grip gives the claws at the hold: the most closed jaw angle whose pad gap is >= tab thickness +
    2 GRASP_CLEARANCE_M at every depth of the tab, for the world's tab and the grasp pitch).  Read from the code, no copied number.  (gripper.opening_for_width(tab) alone puts the jaws inside the tab, see nyu_hold.hold_finger_frac.)"""
    NH = importlib.import_module("world_model.v2.backends.carry.nyu_hold")
    w = CCP._plan_point(inp.world)
    kw = {}
    if inp.wp is not None and inp.wp.grasp and inp.wp.grasp[0][2] is not None and float(inp.wp.grasp[0][2]) != 0.0:
        kw["pitch"] = float(inp.wp.grasp[0][2])
    return float(NH.hold_opening(NH.SC.TAB_Z, None, tab_outer=getattr(w, "tab_outer_y", 0.21), grasp_y=w.grasp_y, **kw)["frac"])


def pre_grasp_q(inp, standoff_m=STANDOFF_M, axis="claw_z"):
    """{side: q_pre (7,)} and {side: chain (N, 7) pre -> hold}: the Cartesian back-off from the hold pose along -d(axis), solved with the planner's SRS chain."""
    n = max(3, int(math.ceil(standoff_m / CCP.DS - 1e-9)))
    qp, ch = {}, {}
    for s in SIDES:
        d = approach_dir(inp, s, axis)
        offs = np.array([-d * standoff_m * f for f in np.linspace(0.0, 1.0, n + 1)])
        psis = CCP._psi_grid(inp.arms[s], inp.q0[s])[0]
        try:
            c = CCP._dp_chain(inp.arms[s], inp.T0[s], offs, inp.q0[s], psis)
        except CCP.PlanRefused as e:
            raise CCP.PlanRefused(f"pre-grasp pose ({standoff_m} m back along the approach axis {axis}): {e}", reason="approach_standoff", arm=s, axis=axis, inner=str(e)) from e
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


def _resample(P, n):
    """(m, 7) polyline samples -> (n, 7) by linear interpolation over the sample index."""
    if P.shape[0] == n:
        return P
    x = np.linspace(0.0, P.shape[0] - 1.0, n)
    return np.stack([np.interp(x, np.arange(P.shape[0]), P[:, j]) for j in range(P.shape[1])], axis=1)


def _concat(pieces):
    """list of {side: (n_k, 7)} (each piece starts where the previous ends) -> {side: (sum n_k - (k-1), 7)}; the join sample is kept once."""
    out = {s: [pieces[0][s]] for s in SIDES}
    for p in pieces[1:]:
        for s in SIDES:
            out[s].append(p[s][1:])
    return {s: np.concatenate(out[s], axis=0) for s in SIDES}


def _stride_idx(Q):
    """indices of the samples of a timed path to sweep: first, last, and one whenever the cumulative joint path length (max over the arms of the inf-norm step) crosses a multiple of JP_STEP_RAD."""
    n = Q["left"].shape[0]
    d = np.max([np.abs(np.diff(Q[s], axis=0)).max(1) for s in SIDES], axis=0) if n > 1 else np.zeros(0)
    cum = np.concatenate([[0.0], np.cumsum(d)])
    k = np.floor(cum / JP_STEP_RAD + 1e-9).astype(int)
    idx = [0] + [i for i in range(1, n) if k[i] != k[i - 1]]
    if idx[-1] != n - 1:
        idx.append(n - 1)
    return idx


class _Self:
    """self clearance of the compiled model: left arm vs right arm and both arms vs the non-arm robot geoms (base, lift column, wheels), convex-hull GJK (nero/clearance._dist).
    Imported lazily (the stack core imports no physics).  Pairs that are closer than SELF_STATIC_M at both reference poses are mounting contacts and are dropped (MODEL: they do not move).
    Not checked: link vs link of one arm."""

    def __init__(self, inp, refs):
        self.mj = importlib.import_module("mujoco")
        self.CL = importlib.import_module("world_model.v2.robots.nero_arm.clearance")
        self.G = importlib.import_module("world_model.v2.robots.nero_arm.gripper")
        m = self.m = inp.m
        self.d = self.mj.MjData(m)
        self.adr = {s: [int(m.jnt_qposadr[m.joint(f"{s}_arm_joint{j + 1}").id]) for j in range(7)] for s in SIDES}
        bid = m.body("base").id
        under = set()
        for b in range(m.nbody):
            bb = b
            while bb != 0 and bb != bid:
                bb = int(m.body_parentid[bb])
            if bb == bid:
                under.add(b)
        valid = lambda g: bool(m.geom_contype[g] | m.geom_conaffinity[g])
        side = {s: [] for s in SIDES}
        other = []
        for g in range(m.ngeom):
            if not valid(g):
                continue
            sd = self.CL._robot_side(m, g)
            if sd:
                side[sd].append(g)
            elif int(m.geom_bodyid[g]) in under:
                other.append(g)
        self.pairs = [(a, b) for a in side["left"] for b in side["right"]] + [(a, b) for s in SIDES for a in side[s] for b in other]
        self.rad = {}
        for g in {x for p in self.pairs for x in p}:
            try:
                self.rad[g] = float(self.CL._hull_pts(m, g)[1])
            except NotImplementedError:
                self.rad[g] = None
        self.skip = set()
        if refs:
            dmin = {}
            for qr, f in refs:
                for p, v in self._all(qr, f).items():
                    dmin[p] = max(dmin.get(p, -1.0), v)
            self.skip = {p for p, v in dmin.items() if v < SELF_STATIC_M}

    def _kin(self, q, frac):
        d = self.d
        for s in SIDES:
            for j, a in enumerate(self.adr[s]):
                d.qpos[a] = q[s][j]
            self.G.set_opening(self.m, d, s, float(frac))
        self.mj.mj_kinematics(self.m, d)

    def _dist(self, a, b):
        ra, rb = self.rad[a], self.rad[b]
        d = self.d
        if ra is not None and rb is not None and np.linalg.norm(d.geom_xpos[a] - d.geom_xpos[b]) - ra - rb > self.CL._DMAX:
            return self.CL._DMAX
        return float(self.CL._dist(self.m, d, a, b))

    def _all(self, q, frac):
        self._kin(q, frac)
        return {p: self._dist(*p) for p in self.pairs}

    def min_dist(self, Q, idx, frac):
        """-> (min distance, (geom, geom) names) over the samples idx of the path Q {side: (n, 7)}."""
        best = (self.CL._DMAX, None)
        for i in idx:
            self._kin({s: Q[s][i] for s in SIDES}, frac)
            for p in self.pairs:
                if p in self.skip:
                    continue
                v = self._dist(*p)
                if v < best[0]:
                    best = (v, p)
        nm = lambda g: self.m.geom(g).name or (self.m.body(self.m.geom_bodyid[g]).name + "/geom")
        return float(best[0]), (None if best[1] is None else [nm(best[1][0]), nm(best[1][1])])


def base_end_error_corners(inp):
    """[(dx, dy, dyaw_deg)]: the base poses (offsets from the planning world's base pose) the approach and the hold are checked at (USER 11-24 "Planner checks the 8 corners").  A plan with a pre-grasp
    base_move: backends/grasp_rows.corners() of the MEASURED end-pose error box of the card entry "<arms>/<level>" (grasp_rows.load_card, the call the job's grasp_rows makes; the nominal pose and the
    8 corners, sampled).  Raises PlanRefused (reason missing_card) when the entry is missing / invalid / does not cover the route.  A plan without one: the nominal pose only (no drive, no drive error)."""
    wp = getattr(inp, "wp", None)
    if wp is None or not getattr(wp, "pre_base", None):
        return [(0.0, 0.0, 0.0)]
    GR = importlib.import_module("world_model.v2.backends.grasp_rows")
    route, level, arms = wp.pre_base[0]
    box, _card, why = GR.load_card(None, arms, level, tuple(route))
    if box is None:
        raise CCP.PlanRefused(f"grasp approach: base end-pose error box of the pre-grasp base_move (arms {arms}, level {level}): {why}", reason=GR.REASON_MISSING, arms=arms, level=level)
    return GR.corners(box)


class _Pairs:
    """clearance of the FINAL leg, computed by the routine nyu_hold uses to certify the hold pose: the hold scene (nyu_hold._model of the world with the base moved by its base_pose, exactly as
    hold_pose / solve build it), nyu_hold._pose_clear (clearance.report: arms vs world incl. floor and base geoms, non-claw robot geoms vs object, arm vs arm; jaw_body_min: claw geoms vs the object
    BODY; _base_clear when the base was moved) and nyu_hold._min_cat.  So at the final sample (the hold pose, the hold's jaw state) the distance is the hold certificate's own number.
    Per-pair thresholds: every category >= `clr` (the backend CLEARANCE_MIN, 5 mm ASSUMED); in addition the claw geoms vs the tabs (the certificate leaves them out: the tab is between the pads),
    measured with the same distance function (clearance._dist): the claw of side s vs the tab it grasps (geom "tab_<s>") >= nyu_gripper.GRASP_CLEARANCE_M (hold design, ASSUMED user 11-03; for the
    hold's jaw state min(that, the gap the hold realizes at the last sample)), the claw vs the other tab >= clr.  Lazy imports (the stack core imports no physics).  Sampled."""
    floor = None          # own-tab threshold floor (hold jaw state only, see own_tab_at_hold)

    def __init__(self, inp, ex=(0.0, 0.0, 0.0)):
        self.NH = NH = importlib.import_module("world_model.v2.backends.carry.nyu_hold")
        self.CL, self.G, self.ng, self.mj = NH.CL, NH.G, importlib.import_module("world_model.v2.robots.nero_arm.nyu_gripper"), NH.mujoco
        wset = inp.world
        dp = tuple(float(v) for v in getattr(wset, "base_dpose", (0.0, 0.0, 0.0)))
        dp = tuple(dp[i] + float(ex[i]) for i in range(3))                             # the base end-pose error corner (dyaw in deg, as nyu_hold's base_pose)
        w = CCP._plan_point(wset)                                                      # a set world: its point (midpoint) sim world (R4); base_dpose is applied below as for a truth world
        w0 = dataclasses.replace(w, base_dpose=(0.0, 0.0, 0.0))
        self.m, self.d = NH._model(w0) if dp == (0.0, 0.0, 0.0) else NH._model(w0, dp)           # as nyu_hold.hold_pose(replace(w, base_dpose=0), base_pose=dp)
        m, d = self.m, self.d
        self.ik = {s: NH.ArmIK(m, s) for s in SIDES}
        self.mj.mj_forward(m, d)
        self.base = None if dp == (0.0, 0.0, 0.0) else NH._base_clear(m, d)
        robot, _, obj = self.CL.classify(m, "obj")
        nm = lambda g: m.geom(g).name or f"g{g}"
        self.grip = [(s, g) for s in SIDES for g in robot[s] if self.CL._is_grip(m, g)]
        self.tabs = {nm(g): g for g in obj if nm(g).startswith("tab")}
        self.name = nm

    def _kin(self, Q, i, frac):
        for s in SIDES:
            self.G.set_opening(self.m, self.d, s, float(frac))
        q = {s: np.asarray(Q[s][i], float) for s in SIDES}
        rep = self.NH._pose_clear(self.m, self.d, self.ik, q, base=self.base)             # sets the arm joints, mj_forward, the hold certificate's categories
        return rep

    def tab_margins(self, clr):
        """the claw-vs-tab pairs at the current state -> (margin, dist, [geom, geom], threshold) of the smallest margin."""
        best = (1e9, None, None, None)
        for s, g in self.grip:
            for tn, tg in self.tabs.items():
                t = float(self.ng.GRASP_CLEARANCE_M) if tn == f"tab_{s}" else clr
                if tn == f"tab_{s}" and self.floor is not None:
                    t = min(t, self.floor - OWN_TAB_TOL_M)
                v = float(self.CL._dist(self.m, self.d, g, tg))
                if v - t < best[0]:
                    best = (v - t, v, [self.name(g), tn], t)
        return best

    def own_tab_at_hold(self, Q, frac):
        """MODEL: min distance of the claws to the tab each grasps at the LAST sample of Q (the hold pose) with the claws at `frac`.  For the hold's own jaw state this is the gap the hold design
        actually realizes (hull GJK; the V-shaped jaws leave less than the nominal GRASP_CLEARANCE_M at some depth, 1.36 mm on world 2 vs 2 mm nominal)."""
        self._kin(Q, Q["left"].shape[0] - 1, frac)
        return min(float(self.CL._dist(self.m, self.d, g, self.tabs[f"tab_{s}"])) for s, g in self.grip)

    def path(self, Q, idx, frac, clr):
        """-> (min margin over pairs of (distance - threshold), distance of that pair, [geom, geom], threshold) over the samples idx of Q."""
        best = (1e9, None, None, None)
        for i in idx:
            rep = self._kin(Q, i, frac)
            v, cat, pr = self.NH._min_cat(rep)
            if v - clr < best[0]:
                best = (v - clr, v, list(pr) if isinstance(pr, (list, tuple)) else ["-", str(cat)], clr)
            tm = self.tab_margins(clr)
            if tm[0] < best[0]:
                best = tm
        return best


def own_tab_pair(m, g1, g2):
    """skip_pair of the final leg (the one source; backends/grasp_rows.py uses it too): a claw geom of side s vs the tab "tab_<s>" it is about to grasp touches by design (that gap is certified by the hold
    pose / the grasp_hold row).  Every other pair, robot vs anything incl. the crate walls, the other tab, the counter, keeps the clearance rule."""
    CL = importlib.import_module("world_model.v2.robots.nero_arm.clearance")
    n2 = m.geom(g2).name or ""
    if not n2.startswith("tab_") or not CL._is_grip(m, g1):
        return False
    return CL._robot_side(m, g1) == n2[4:]


class _Check:
    """clearance evaluator of one approach plan: world (backend.sweep, object an obstacle) + self; counts its calls."""

    def __init__(self, inp, be, clr, q_travel):
        self.inp, self.be, self.clr = inp, be, clr
        self.pair_margin = getattr(be, "ARM_TRACK_PAIR_MARGIN", None)       # MEASURED per-arm-geom path deviation of the travel leg (nero/arm_track_card); None until the card is installed
        self.final_pair_margin = getattr(be, "ARM_TRACK_FINAL_PAIR_MARGIN", None)   # MEASURED per-arm-geom path deviation of the FINAL leg (same card, arm_track_card.pair_margin(card, "final")); None until the card is installed
        self.clr_path = clr
        self.p0 = be.start_pose(inp.world)
        self.corners = base_end_error_corners(inp)                       # the base poses of the approach and the hold (nominal first); [nominal] without a pre-grasp base_move
        self.poses = [self._pose(ex) for ex in self.corners]
        wp = getattr(inp, "wp", None)
        self.travel_corners = [(0.0, 0.0, 0.0)] if (wp is not None and wp.pre_base and wp.pre_base[0][2] == "pregrasp") else self.corners     # with arms = pregrasp the travel leg ran during the drive
        self._self = None
        self._pairs = {}
        self._ref = [(q_travel, 1.0), ({s: np.asarray(inp.q0[s], float) for s in SIDES}, 1.0)]
        self.n_sweep = 0

    def _pose(self, ex):
        return (self.p0[0] + ex[0], self.p0[1] + ex[1], self.p0[2] + math.radians(ex[2]))

    @property
    def selfc(self):
        if self._self is None:
            self._self = _Self(self.inp, self._ref)
        return self._self

    def path(self, Q, frac, what, idx=None):
        """-> dict(ok, min_dist_m, pair, kind ("world" | "self"), leg, n_samples) over the samples idx (default: _stride_idx) of Q."""
        idx = _stride_idx(Q) if idx is None else idx
        qs = [{s: Q[s][i] for s in SIDES} for i in idx]
        r, cx = None, (0.0, 0.0, 0.0)
        for ex in ([(0.0, 0.0, 0.0)] if what == "pre-grasp pose" else self.travel_corners):      # the worst over the base end-pose error corners
            ri = self.be.sweep(self.inp.world, [(k, *self._pose(ex)) for k in range(len(qs))], q_per_pose=qs, load_rides=False, claw_frac=frac, clearance_min=self.clr_path, **({} if self.pair_margin is None else dict(pair_margin=self.pair_margin)))
            self.n_sweep += len(qs)
            if r is None or float(ri["min_dist"]) < float(r["min_dist"]):
                r, cx = ri, ex
        w = r.get("worst") or {}
        pair = w.get("pair")                                           # absent when no geom pair was within the backend's search range (nothing near), or the backend returned no pair
        out = dict(leg=what, n_samples=len(idx), min_dist_m=float(r["min_dist"]), pair=list(pair) if pair else ["-", "-"], kind="world", group=w.get("group"), corner=list(cx),
                   worst_sample=int(idx[min(int(w.get("seg", 0)), len(idx) - 1)]))
        if not pair and out["min_dist_m"] < self.clr_path:                  # fail closed: a too-small distance with no pair named is not accepted as clear
            out.update(pair=["?", "?"], reason="backend sweep reported a distance below the clearance without naming a geom pair")
        if out["min_dist_m"] >= self.clr_path:                          # the world is clear: the self clearance of the same samples
            sd, sp = self.selfc.min_dist(Q, idx, frac)
            if sd < out["min_dist_m"]:
                out.update(min_dist_m=sd, pair=sp or ["-", "-"], kind="self")
        out["ok"] = bool(out["min_dist_m"] >= self.clr_path)
        return out

    def final_path(self, Q, frac, what, hold_state=False):
        """the final leg by nyu_hold's own hold-certificate routine with the per-pair rule (see _Pairs), at every base end-pose error corner; the worst corner's result (smallest margin).  -> dict like path(), plus rule, corner."""
        worst = None
        for ex, pose in zip(self.corners, self.poses):
            out = self._final_at(Q, frac, what, hold_state, ex, pose)
            if worst is None or out["margin_m"] < worst["margin_m"]:
                worst = out
        return worst

    def _final_at(self, Q, frac, what, hold_state, ex, pose):
        """final_path at one base pose (ex = its offset from the planning world's base pose); no separate self check (the certificate has arm-arm and arm-base)."""
        if ex not in self._pairs:
            self._pairs[ex] = _Pairs(self.inp, ex)
        pairs = self._pairs[ex]
        idx = _stride_idx(Q)
        pairs.floor = None
        if hold_state:                                            # the hold's own jaw state: the claw-vs-own-tab gap must not fall below the gap the hold itself realizes (MODEL, measured at the last sample)
            pairs.floor = pairs.own_tab_at_hold(Q, frac)
        mg, dist, pair, t = pairs.path(Q, idx, frac, self.clr)
        pairs.floor = None
        out = dict(leg=what, n_samples=len(idx), min_dist_m=float(dist if dist is not None else self.clr), pair=pair if pair else ["-", "-"], kind="world", threshold_m=float(t), margin_m=float(mg),
                   rule="claw vs its own tab >= GRASP_CLEARANCE_M, all else >= CLEARANCE_MIN", corner=list(ex))
        if self.final_pair_margin is not None and len(idx) > 1:
            # MEASURED arm path-tracking deviation of the final leg (USER 11-23: the planner applies the card the grasp_approach row applies): the SAME rule as backends/grasp_rows.py -- every sample but the
            # last (the hold: no margin) swept by the backend with only claw-vs-own-tab exempt, each pair (arm geom g, world geom) must clear CLEARANCE_MIN + final_pair_margin(g)
            qs = [{s: Q[s][i] for s in SIDES} for i in idx[:-1]]
            r = self.be.sweep(self.inp.world, [(k, *pose) for k in range(len(qs))], q_per_pose=qs, load_rides=False, claw_frac=frac, clearance_min=self.clr_path, skip_pair=own_tab_pair,
                              pair_margin=self.final_pair_margin)
            self.n_sweep += len(qs)
            w = r.get("worst") or {}
            wpair = w.get("pair")
            if float(r["min_dist"]) - self.clr_path < out["margin_m"]:                     # min_dist already has each pair's measured deviation subtracted
                out.update(min_dist_m=float(r["min_dist"]), pair=list(wpair) if wpair else ["?", "?"], threshold_m=float(self.clr_path), margin_m=float(r["min_dist"]) - self.clr_path,
                           rule=out["rule"] + "; every sample but the hold: + MEASURED per-arm-geom final-leg deviation of the arm-track card")
        out["ok"] = bool(out["margin_m"] >= 0.0)
        return out

    def configs(self, qs, frac):
        """min distance over a list of configurations {side: (7,)} (a batch); -> (min dist, pair, kind)."""
        Q = {s: np.array([q[s] for q in qs]) for s in SIDES}
        r = self.path(Q, frac, "cfg", idx=list(range(len(qs))))
        return r["min_dist_m"], r["pair"], r["kind"]


# ---- the travel-leg methods --------------------------------------------------------------------------------------------------------------
def _top_height(be, world, pts_xy):
    """MODEL (backend geometry): the highest top among the supports whose xy rectangle (grown by VIA_NEAR_M) holds one of the claw positions pts_xy, and the object's top (it stands on the
    counter: counter top + the box height).  -> (z, what)."""
    tops = []
    try:
        sup = be.supports(world)
    except Exception as e:      # noqa: BLE001
        raise CCP.PlanRefused(f"via-route height: the support lookup failed ({type(e).__name__}: {e})", reason="approach_geometry", what="supports") from e
    for name, v in sup.items():
        try:
            (x0, x1), (y0, y1) = v["x"], v["y"]
        except Exception:
            continue
        if any(x0 - VIA_NEAR_M <= x <= x1 + VIA_NEAR_M and y0 - VIA_NEAR_M <= y <= y1 + VIA_NEAR_M for x, y in pts_xy):
            tops.append((float(max(v.get("top", -9.0), v.get("z_roof", -9.0))), name))
    try:
        ob = be.object_box(world)
        ctop = float(sup["counter"]["top"]) if "counter" in sup else 0.0
        tops.append((ctop + 2.0 * float(ob["half"][2]), "object"))
    except Exception as e:      # noqa: BLE001
        raise CCP.PlanRefused(f"via-route height: the object box lookup failed ({type(e).__name__}: {e})", reason="approach_geometry", what="object_box") from e
    if not tops:
        raise CCP.PlanRefused("via-route height: no support under the route and no object top", reason="approach_geometry", what="none")
    return max(tops)


def _lift_chain(arm, q, dz):
    """Cartesian straight line up by dz [m] from configuration q (orientation kept) -> (n, 7) joint chain starting at q, or raises PlanRefused."""
    if dz <= 1e-6:
        return q[None, :].copy()
    T0 = arm.fk(q)
    n = max(2, int(math.ceil(dz / CCP.DS - 1e-9)))
    offs = np.array([[0.0, 0.0, dz * f] for f in np.linspace(0.0, 1.0, n + 1)])
    psis = CCP._psi_grid(arm, q)[0]
    return CCP._dp_chain(arm, T0, offs, np.asarray(q, float), psis)["q"].copy()


def _via_path(inp, be, q_travel, q_pre):
    """-> ({side: (N, 7)} path, info) of the via route, or raises PlanRefused (reason approach_via)."""
    pts = []
    zs = {}
    for s in SIDES:
        a = inp.arms[s]
        ps, pp = a.fk(q_travel[s])[:3, 3], a.fk(q_pre[s])[:3, 3]
        pts += [(float(ps[0]), float(ps[1])), (float(pp[0]), float(pp[1]))]
        zs[s] = (float(ps[2]), float(pp[2]))
    ztop, what = _top_height(be, inp.world, pts)
    z_hi = ztop + VIA_CLEAR_M
    lifts, descs = {}, {}
    try:
        for s in SIDES:
            z_s, z_p = zs[s]
            zh = max(z_hi, z_s, z_p)
            lifts[s] = _lift_chain(inp.arms[s], q_travel[s], zh - z_s)
            descs[s] = _lift_chain(inp.arms[s], q_pre[s], zh - z_p)[::-1]     # up from q_pre, reversed = the descent to q_pre
    except CCP.PlanRefused as e:
        raise CCP.PlanRefused(f"via route: {e}", reason="approach_via", inner=str(e)) from e
    n1 = max(lifts[s].shape[0] for s in SIDES)
    n3 = max(descs[s].shape[0] for s in SIDES)
    p1 = {s: _resample(lifts[s], n1) for s in SIDES}
    p3 = {s: _resample(descs[s], n3) for s in SIDES}
    p2 = _linear_leg({s: p1[s][-1] for s in SIDES}, {s: p3[s][0] for s in SIDES})
    return _concat([p1, p2, p3]), dict(z_top_m=float(ztop), z_top_what=what, z_via_m=float(z_hi), clear_m=VIA_CLEAR_M, n_samples=[int(n1), int(p2["left"].shape[0]), int(n3)])


def _rrt(chk, inp, q_travel, q_pre, frac):
    """seeded RRT-Connect in the 14-D joint space (left 7 | right 7), edges swept at JP_STEP_RAD (world + self), shortcut smoothing.  -> ({side: (N, 7)} path, info) or raises PlanRefused."""
    rng = np.random.default_rng(RRT_SEED)
    lo = np.concatenate([inp.arms[s].lo for s in SIDES]) + RRT_LIMIT_PAD_RAD
    hi = np.concatenate([inp.arms[s].hi for s in SIDES]) - RRT_LIMIT_PAD_RAD
    vec = lambda q: np.concatenate([np.asarray(q[s], float) for s in SIDES])
    unvec = lambda v: {"left": v[:7], "right": v[7:]}
    stats = dict(edges=0)

    def edge_ok(a, b):
        stats["edges"] += 1
        n = max(2, int(math.ceil(float(np.abs(b - a).max()) / JP_STEP_RAD - 1e-9)) + 1)
        qs = [unvec(a + (b - a) * t) for t in np.linspace(0.0, 1.0, n)[1:]]
        return chk.configs(qs, frac)[0] >= chk.clr_path

    qa, qb = vec(q_travel), vec(q_pre)
    for nm, v in (("travel pose", qa), ("pre-grasp pose", qb)):
        dd, pr, kd = chk.configs([unvec(v)], frac)
        if dd < chk.clr_path:
            raise CCP.PlanRefused(f"rrt: the {nm} itself is not clear ({kd} pair {pr} at {dd * 1e3:.1f} mm)", reason="approach_rrt", dist_m=float(dd), pair=pr, kind=kd)

    def extend(T, P, qr):
        i = int(np.argmin(np.linalg.norm(np.array(T) - qr, axis=1)))
        dv = qr - T[i]
        m = float(np.abs(dv).max())
        if m < 1e-9:
            return i, "reached"
        qn = T[i] + dv * min(1.0, RRT_STEP_RAD / m)
        if not edge_ok(T[i], qn):
            return None, "trapped"
        T.append(qn)
        P.append(i)
        return len(T) - 1, ("reached" if m <= RRT_STEP_RAD else "advanced")

    def trace(T, P, i):
        out = []
        while i != -1:
            out.append(T[i])
            i = P[i]
        return out[::-1]

    Ta, Pa, Tb, Pb, a_is_start = [qa], [-1], [qb], [-1], True
    path = None
    for it in range(RRT_MAX_ITERS):
        qr = Tb[0] if rng.random() < RRT_GOAL_BIAS else rng.uniform(lo, hi)
        ia, st = extend(Ta, Pa, qr)
        if ia is not None:
            tgt = Ta[ia]
            ib, st2 = None, "advanced"
            for _ in range(int(math.ceil(float(np.abs(np.array(Tb) - tgt).max(1).min()) / RRT_STEP_RAD)) + 2):
                ib, st2 = extend(Tb, Pb, tgt)
                if ib is None or st2 == "reached":
                    break
            if ib is not None and st2 == "reached" and float(np.abs(Tb[ib] - tgt).max()) < 1e-9:
                pa, pb = trace(Ta, Pa, ia), trace(Tb, Pb, ib)
                path = pa + pb[::-1][1:] if a_is_start else pb + pa[::-1][1:]
                break
        Ta, Pa, Tb, Pb, a_is_start = Tb, Pb, Ta, Pa, not a_is_start
    if path is None:
        raise CCP.PlanRefused(f"rrt: no path in {RRT_MAX_ITERS} iterations (seed {RRT_SEED}, {stats['edges']} edges checked)", reason="approach_rrt", iters=RRT_MAX_ITERS)
    n0 = len(path)
    for _ in range(RRT_SHORTCUT_ITERS):
        if len(path) < 3:
            break
        i, j = sorted(rng.choice(len(path), size=2, replace=False).tolist())
        if j - i >= 2 and edge_ok(path[i], path[j]):
            path = path[:i + 1] + path[j:]
    legs = [_linear_leg(unvec(path[k]), unvec(path[k + 1])) for k in range(len(path) - 1)]
    return _concat(legs), dict(waypoints_raw=int(n0), waypoints=len(path), iters=int(it + 1), edges_checked=int(stats["edges"]), seed=RRT_SEED, seed_tag="ASSUMED", max_iters=RRT_MAX_ITERS)


# ---- the planner -------------------------------------------------------------------------------------------------------------------------
def _refuse_info(tried):
    """best evidence over the tries: the clearance failure with the largest min distance (closest to passing)."""
    ev = [t for t in tried if t.get("min_dist_m") is not None]
    return max(ev, key=lambda t: t["min_dist_m"]) if ev else None


def plan_approach(inp, q_travel, standoff_m=STANDOFF_M, backend=None, check=True):
    """see the module doc.  q_travel = {side: q (7,)} the arm pose at the start of the plan (TUCKED_Q for a free start).  check=False: no clearance (first axis with a chain, joint_line, claw_open 1.0)."""
    q_travel = {s: np.asarray(q_travel[s], float) for s in SIDES}
    q_hold = {s: np.asarray(inp.q0[s], float) for s in SIDES}
    tried, chains = [], {}
    for ax in AXES:
        try:
            chains[ax] = pre_grasp_q(inp, standoff_m, ax)
        except CCP.PlanRefused as e:
            tried.append(dict(axis=ax, stage="ik_chain", ok=False, reason=str(e)[:240], arm=e.info.get("arm")))
        if ax in chains and not check:
            break
    if not chains:
        e0 = tried[0]
        raise CCP.PlanRefused("pre-grasp pose: no approach axis has a joint-continuous in-limit chain: " + " | ".join(f"{t['axis']}: {t['reason']}" for t in tried), reason="approach_standoff", tried=tried, arm=e0.get("arm"))

    be = None
    if check:
        be = backend or BR.default_backend()
        clr = float(getattr(be, "CLEARANCE_MIN", 0.005))
        chk = _Check(inp, be, clr, q_travel)

    def finish(ax, f, travel, Qtr, tinfo, legs):
        qp, ch = chains[ax]
        same = Qtr is None
        to_pre = None if same else _time_leg(Qtr)
        final = _time_leg({s: ch[s] for s in SIDES})
        method = dict(axis=ax, travel=travel, claw_open=float(f), claw_open_label=("hold" if (check and abs(f - f_hold) < 1e-12) else "fixed"), standoff_m=float(standoff_m))
        info = dict(standoff_m=float(standoff_m), standoff_tag="ASSUMED (user 11-20, list STANDOFF_LIST_M)", T_to_pre=None if to_pre is None else to_pre.T, T_final=final.T, speed_frac=JPATH_SPEED_FRAC, speed_frac_tag="ASSUMED",
                    margin_pre={s: float(np.minimum(qp[s] - inp.arms[s].lo, inp.arms[s].hi - qp[s]).min()) for s in SIDES}, method=method, travel_info=tinfo, tried=tried)
        if check:
            info["clearance"] = dict(legs, clearance_min_m=clr, tag="MODEL sweep (convex-hull GJK) of the TIMED path at the planning-world base pose, object an obstacle on every leg (no pad-tab exemption), claws at "
                                     "claw_open, sampled at JP_STEP_RAD; plus self clearance (arm-arm, arm-base)")
        return Approach(q_travel, qp, q_hold, to_pre, final, float(standoff_m), info, method=method, claw_open=f)

    if not check:
        ax = next(iter(chains))
        qp = chains[ax][0]
        same = max(float(np.abs(q_travel[s] - qp[s]).max()) for s in SIDES) < 1e-6
        return finish(ax, CLAW_OPEN, "joint_line", None if same else _linear_leg(q_travel, qp), dict(), {})

    # phase A: the final leg per (axis, opening); passing combos in order.  Openings: OPEN_FRACS (widest first), then LAST the hold's own jaw state (hold_open_frac)
    f_hold = hold_open_frac(inp)
    openings = tuple(OPEN_FRACS) + ((f_hold,) if f_hold not in OPEN_FRACS else ())
    combos = []
    for ax in AXES:
        if ax not in chains:
            continue
        qp, ch = chains[ax]
        fin = _time_leg({s: ch[s] for s in SIDES})
        for f in openings:
            r = chk.final_path(fin.q, f, "pre-grasp pose -> hold pose", hold_state=(f == f_hold))
            tried.append(dict(axis=ax, claw_open=f, claw_label="hold" if f == f_hold else "fixed", stage="final", ok=r["ok"], min_dist_m=r["min_dist_m"], pair=r["pair"], kind=r["kind"], leg=r["leg"]))
            if r["ok"]:
                combos.append((ax, f, r))
    if not combos:
        per = []
        for ax in AXES:
            fin = [t for t in tried if t.get("axis") == ax and t.get("stage") == "final"]
            if fin:
                b = max(fin, key=lambda t: t["min_dist_m"])
                per.append(f"{ax}: best opening {b['claw_open']} {b['kind']} pair {b['pair'][0]} vs {b['pair'][1]} at {b['min_dist_m'] * 1e3:.1f} mm")
            else:
                per.append(f"{ax}: no chain")
        ev = _refuse_info(tried)
        raise CCP.PlanRefused(f"grasp approach, pre-grasp pose -> hold pose: no (axis, claw opening) is clear (need >= {clr * 1e3:.1f} mm{' + the arm-track card deviation of the arm geom (MEASURED, final leg)' if getattr(chk, 'final_pair_margin', None) is not None else ''}): " + "; ".join(per), reason="approach_clearance", leg="final",
                              dist_m=float(ev["min_dist_m"]), pair=ev["pair"], tried=tried)

    def with_travel(ax, f, rfin, travel, Qtr, tinfo):
        """sweep the timed travel path; -> Approach or None (the failure is appended to `tried`)."""
        qp = chains[ax][0]
        if Qtr is None:
            r = chk.path({s: qp[s][None, :].repeat(2, 0) for s in SIDES}, f, "pre-grasp pose")
            legs = dict(pre_pose=r, final=rfin)
        else:
            tp = _time_leg(Qtr)
            r = chk.path(tp.q, f, "travel pose -> pre-grasp pose")
            legs = dict(to_pre=r, final=rfin)
        tried.append(dict(axis=ax, claw_open=f, stage="travel", travel=travel, ok=r["ok"], min_dist_m=r["min_dist_m"], pair=r["pair"], kind=r["kind"], leg=r["leg"]))
        return finish(ax, f, travel, Qtr, tinfo, legs) if r["ok"] else None

    for ax, f, rfin in combos:                                   # (i) joint line, (ii) via
        qp = chains[ax][0]
        same = max(float(np.abs(q_travel[s] - qp[s]).max()) for s in SIDES) < 1e-6
        if same:
            ap = with_travel(ax, f, rfin, "none", None, dict())
            if ap is not None:
                return ap
            continue
        ap = with_travel(ax, f, rfin, "joint_line", _linear_leg(q_travel, qp), dict())
        if ap is not None:
            return ap
        try:
            Qv, vinfo = _via_path(inp, be, q_travel, qp)
        except CCP.PlanRefused as e:
            tried.append(dict(axis=ax, claw_open=f, stage="travel", travel="via", ok=False, reason=str(e)[:240]))
        else:
            ap = with_travel(ax, f, rfin, "via", Qv, vinfo)
            if ap is not None:
                return ap
    done = set()
    for ax, f, rfin in combos:                                   # (iii) RRT-Connect: once per axis, at its widest passing opening
        if ax in done:
            continue
        done.add(ax)
        qp = chains[ax][0]
        try:
            Qr, rinfo = _rrt(chk, inp, q_travel, qp, f)
        except CCP.PlanRefused as e:
            tried.append(dict(axis=ax, claw_open=f, stage="travel", travel="rrt", ok=False, reason=str(e)[:240], min_dist_m=e.info.get("dist_m"), pair=e.info.get("pair"), kind=e.info.get("kind")))
            continue
        ap = with_travel(ax, f, rfin, "rrt", Qr, rinfo)
        if ap is not None:
            return ap
    ev = _refuse_info([t for t in tried if t.get("stage") == "travel"]) or _refuse_info(tried)
    msg = "; ".join(f"{t['axis']}/{t.get('claw_open', '-')}/{t.get('travel', '-')}: {t.get('reason', '')}" for t in tried if t.get("stage") == "travel" and t.get("reason"))[:400]
    ev_s = "" if ev is None else f"closest: axis {ev['axis']}, opening {ev.get('claw_open')}, {ev.get('travel', ev.get('stage'))}: {ev['kind']} pair {ev['pair'][0]} vs {ev['pair'][1]} at {ev['min_dist_m'] * 1e3:.1f} mm (need >= {clr * 1e3:.1f} mm)"
    raise CCP.PlanRefused(f"grasp approach, travel pose -> pre-grasp pose: no method (joint_line, via, rrt) is clear. {ev_s} {msg}", reason="approach_clearance", leg="travel",
                          dist_m=None if ev is None else float(ev["min_dist_m"]), pair=None if ev is None else ev["pair"], tried=tried)


_APPROACH = {}


def plan_approach_list(inp, q_travel, standoffs=STANDOFF_LIST_M, backend=None, check=True):
    """try each standoff in order; the first that returns an Approach wins (Approach.standoff_m).  All refused: PlanRefused with info["standoffs_tried"] = [dict(standoff_m, reason, min_dist_m, pair)]."""
    rows, last = [], None
    for so in standoffs:
        try:
            return plan_approach(inp, q_travel, so, backend=backend, check=check)
        except CCP.PlanRefused as e:
            last = e
            ev = _refuse_info(e.info.get("tried") or [])
            d = e.info.get("dist_m")
            rows.append(dict(standoff_m=float(so), reason=e.info.get("reason"), min_dist_m=d if d is not None else (None if ev is None else float(ev["min_dist_m"])),
                             pair=e.info.get("pair") if e.info.get("pair") is not None else (None if ev is None else ev["pair"]), why=str(e)[:240]))
    msg = "no standoff in %s clears: " % (list(standoffs),) + " | ".join(
        f"{r['standoff_m'] * 1e3:.0f} mm: {r['reason']}" + ("" if r["min_dist_m"] is None else f" ({r['min_dist_m'] * 1e3:.1f} mm)") for r in rows)
    info = dict(last.info)
    info.update(standoffs_tried=rows)
    raise CCP.PlanRefused(msg + " || last: " + str(last)[:300], **info)


def approach_for(inp):
    k = inp.key()
    try:
        k = (k, tuple(base_end_error_corners(inp)))                      # the card box is part of the cached plan
    except CCP.PlanRefused:
        pass
    if k not in _APPROACH:
        try:
            _APPROACH[k] = plan_approach_list(inp, tucked_q())
        except CCP.PlanRefused as e:                     # a1 11-22 (performance only): the refusal is memoized in the SAME dict (cleared with it), re-raised with the same message + info
            _APPROACH[k] = CCP.RefusedMemo(str(e), dict(e.info))
            raise
    if isinstance(_APPROACH[k], CCP.RefusedMemo):
        raise CCP.PlanRefused(_APPROACH[k].msg, **_APPROACH[k].info)
    return _APPROACH[k]
