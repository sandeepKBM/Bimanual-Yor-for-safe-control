"""planners/closed_chain.py -- ClosedChainPlanner for the contents carry tasks (box, tray2/4/6).  SIMULATION ONLY.   (stack plan step 4, 11-05)

Plan once, then track (planner decisions D1-D7, 11-03):  object path from the TASK GOAL -> both claws by analytic SRS IK (stack/kin/srs_ik.py), the arm
angle psi and the IK branch chosen per path sample by a DP for joint-limit margin and continuity -> TOPP-RA timing -> the joint references (q, qd, qdd at
the 5 ms control period) that FL-MPC tracks.  No continuation IK at execution time: an unreachable goal is REFUSED (PlanRefused: sample, arm, miss).

Object path (translation only, orientation fixed = level; the claws are rigidly welded to the object, so each claw TCP pose = start pose + the object offset):
  lift   S -> C1 = S + (0, dy, z_c)       straight up to the clearance height, with a lateral offset dy chosen by the planner (below)
  carry  C1 -> C2 = (goal xy, z_c)        above the goal, straight line (this also removes dy)
  place  C2 -> G  = (goal xy, goal z)     straight down onto the goal support
  z_c  = (highest support top the object passes over + CLEAR_M[task]) - start support top;   G.z = goal support top - start support top.
  dy   = the smallest |dy| on the DY_GRID whose bottleneck joint margin (screening poses along the lift, both arms, best psi/branch) reaches MARGIN_WANT;
         if none does, the dy with the largest bottleneck margin.  Why a lateral offset exists at all: with the NYU hold pose the right arm cannot reach
         z_c = 0.18 m straight above the start with the object level (best psi, all 8 branches: no solution; 11-05 map), the lift leans toward +y where it can.
  Candidates whose object volume would hit the shelf slab (AABB, bloated) are dropped.
Timing: TOPP-RA on the 17-D path [q_left(7), q_right(7), object offset(3)], rest to rest per segment:  joint speed <= datasheet (config.MANUAL, 180/225 deg/s),
  object acceleration |a_i| <= a_plan per axis (the box the static admission rows are certified on); NO joint acceleration limit (config.py has none: open),
  the resulting max |qdd| is reported.
Backups (same structure as carry.py today): stop, retrace to the segment start (and on through the earlier segments) along the PLANNED joint path in reverse
  (rest to rest per segment, a = carry.A_BACKUP), let go in place, retreat.  Retreat = a planned 5 cm claw translation, smoothstep 0.8 s (legacy), stretched if
  a joint speed limit binds.

Labels (AGENTS.md bounds rule):  ASSUMED = CLEAR_M, TK.GOAL_DXY (user-confirmed 11-02 plans; stack/tasks.py), LAT_CLEAR, DY_GRID, MARGIN_WANT (= carry.PATH_MARGIN_MIN), M_GOOD, DS, PSI_STEP_DEG,
DQ_MAX, N_GRID, FK_TOL;  MODEL = SRS kinematics from the compiled MJCF, FK validation by MuJoCo, TOPP-RA constraints from config.MANUAL (datasheet speeds).
"""
from __future__ import annotations

import dataclasses
import functools
import hashlib
import json
import os
import pathlib

import numpy as np

from world_model.v2.robots.nero_arm import config as C
from world_model.v2.core import tasks as TK
from world_model.v2.robots.nero_arm.srs_ik import SRSArm
from world_model.v2.backends import base_route as BR
from world_model.v2.core import base_box as BX
from world_model.v2.core import types as TY
from world_model.v2.core.types import DT, SIDES, BimanualPlan, PlanRefused, Segment, SkillCall, TaskSpec  # noqa: F401  (DT, PlanRefused: re-exported names)
from world_model.v2.robots.nero_arm.chain_kin import fk_check as _fk_check, tcp_pose as _tcp_pose  # noqa: F401  (re-exported names)
from world_model.v2.core.config import config

NAME = "closed_chain"
SEGS = ("lift", "carry", "place", "release")
MOVES = ("lift", "carry", "place")

# ---- ASSUMED planner numbers (each listed in plan.assumptions)
CLEAR_M = {"tray": 0.05, "box": 0.03, "pot": 0.05}       # ASSUMED [m]: object underside clearance above the highest support it passes over (the clearances implied by the user-confirmed 11-02 plans: tray lift 5 cm, box 18 cm = shelf 15 cm + 3 cm)
LAT_CLEAR = 0.005                           # ASSUMED [m]: lateral bloat of the object volume in the shelf collision test.  USER 11-17: kept at 5 mm (the 10 mm try added no clearance: the box starts exactly 10 mm from the shelf edge; the shelf contact that prompted it was a test-setup error, belief not set)
DY_GRID = tuple(np.round(np.arange(-0.04, 0.0601, 0.005), 4))   # ASSUMED search grid of the lateral lift offset [m]
MARGIN_WANT = 0.05                          # ASSUMED [rad] (= carry.PATH_MARGIN_MIN): joint-limit distance wanted at every path sample
M_GOOD = 0.15                               # ASSUMED [rad]: above this a joint margin is not traded against smoothness in the DP
DS = 0.01                                   # ASSUMED [m]: path sample spacing
PSI_STEP_DEG = 3.0                          # ASSUMED: arm-angle grid step
DQ_MAX = 0.12                               # ASSUMED [rad]: largest joint change (inf-norm) between consecutive path samples (continuity)
SMOOTH_SIGMAS = (4.0, 3.0, 2.0, 1.0)        # ASSUMED [samples]: Gaussian widths tried when smoothing psi(s) after the DP
SMOOTH_MARGIN_LOSS = 0.003                  # ASSUMED [rad]: how much joint margin below the DP bottleneck the smoothed chain may lose
N_GRID = 160                                # TOPP-RA grid points per piece
FK_TOL_M, FK_TOL_RAD = 1e-6, 1e-6           # MODEL checks of the chosen configurations against MuJoCo FK
RETREAT_T = 0.8                             # s, legacy release retreat time (carry.run_phases)
RETREAT_M = 0.05                            # ASSUMED m, = carry.RETREAT
QDD_MAX = 6.0    # ASSUMED (USER confirmed 11-17) [rad/s^2]: joint acceleration limit of all 14 arm joints in TOPP-RA (config.py has none; the datasheet publishes none).
CLOSE_T_S = 1.0          # ASSUMED [s]: time the executor gives the claw nut to close on the tabs (phase ("claw", frac, T))
RAMP_T_S = 0.15     # ASSUMED (USER confirmed 11-17) [s]: the TOPP-RA path acceleration s-ddot(t) is smoothed with a box filter of this width (jerk-limited ramps at piece start/end and at the accel->decel flip); +RAMP_T_S to every piece.
BIG_VEL = 1e3                               # sentinel for the object-offset dimensions' speed (no object speed limit)
CACHE_DIR = config().plan_cache


@dataclasses.dataclass(frozen=True)
class WaypointPlan:
    """11-05 entry point: the OBJECT-LEVEL plan written by the proposer (stack/proposer/compile.py), in place of the fixed GOAL_DXY / lift-carry-place shape.
    One move per step; each move is a straight object translation, orientation fixed (level).  Everything else (IK, psi / branch DP, the lateral lift offset
    dy, TOPP-RA timing, backups) is still this module's.
      names    segment name per move (the plan's segments follow the steps)
      deltas   per move (dx, dy, dz) [m] of the object, world frame
      backups  per move: the backup kind run from inside that segment: set_down | retrace | hold | let_go  (backup_phases_for)
      lands    the last move lands ON the goal support (the shelf collision test then counts penetration only on it, as for the default plan)
    The lateral lift offset dy (see object_path) is applied to the end of move 0 when move 0 is a pure rise; every later node is the proposer's own, so a
    standard lift / carry / place request reproduces the default path."""
    names: tuple
    deltas: tuple
    backups: tuple
    lands: bool = True
    base: tuple = ()                 # table-behind (11-09): ((after, route, cmd),) -- ONE base_move after `after` arm moves (1 <= after <= len(names));
                                     # route = (("line", m) | ("turn", deg), ...); cmd = the base command (float, an element of base_box.CARD_GRID; does not enter the arm geometry key).
                                     # deltas are ARM-SPACE offsets in the BASE frame (start-aligned): the object keeps its base-frame offset across the base move.
    grasp: tuple = ()                # grasp tasks (schema.GRASP_TASKS, 11-20 B3): ((side, roll_deg | None, pitch_deg),) -- the plan STARTS with the grasp step (the claws are open, the object
                                     # stands on its support); () = today's welded start.  The hold pose the carry geometry starts from is the solver's pose for this grasp.
    pre_base: tuple = ()             # ((route, cmd, arms),) -- at most one base_move BEFORE the grasp (needs `grasp`); route as in `base`; cmd = the base command; arms in
                                     # ("pregrasp", "tucked") = the arm pose held while the base drives.  The object stays on its support (a static obstacle for the sweep).

    def __post_init__(self):
        if not (len(self.names) == len(self.deltas) == len(self.backups) >= 1):
            raise ValueError("WaypointPlan: names, deltas, backups must have the same length >= 1")
        if len(self.grasp) > 1 or len(self.pre_base) > 1:
            raise ValueError("WaypointPlan: at most one grasp and one pre-grasp base_move")
        if self.pre_base and not self.grasp:
            raise ValueError("WaypointPlan: a pre-grasp base_move needs the grasp step")
        for a, r, cmd in self.base:
            if not (isinstance(a, int) and 1 <= a <= len(self.names)):
                raise ValueError(f"WaypointPlan.base: 'after' {a!r} must be an int in 1..{len(self.names)}")

    def nodes(self):
        return np.vstack([np.zeros(3), np.cumsum(np.asarray(self.deltas, float), axis=0)])

    @property
    def pure_rise_first(self):
        d = self.deltas[0]
        return abs(d[0]) < 1e-9 and abs(d[1]) < 1e-9 and d[2] > 0

    def key_data(self, level=False):
        """cache-key / JSON data.  The base route enters the geometry key (it is checked in geometry_for); the command only with level=True (JSON round trip)."""
        d = dict(names=list(self.names), deltas=[[round(float(x), 9) for x in d] for d in self.deltas], backups=list(self.backups), lands=bool(self.lands))
        if self.base:                                                   # fixed-base keys (and cache files) are unchanged
            d["base"] = [[int(a), [[k, float(v)] for k, v in r]] + ([_cmd_or_none(cmd)] if level else []) for a, r, cmd in self.base]
        if self.grasp:                                                  # default (welded start) keys are unchanged: the new fields enter only when set
            d["grasp"] = [[str(g[0]), None if g[1] is None else int(g[1]), float(g[2])] for g in self.grasp]
        if self.pre_base:
            d["pre_base"] = [[[[k, float(v)] for k, v in r], str(arms)] + ([_cmd_or_none(cmd)] if level else []) for r, cmd, arms in self.pre_base]
        return d

    @classmethod
    def from_data(cls, w):
        base = tuple((int(b[0]), tuple((str(k), float(v)) for k, v in b[1]), _cmd_or_none(b[2]) if len(b) > 2 else None) for b in w.get("base", ()))
        grasp = tuple((str(g[0]), None if g[1] is None else int(g[1]), float(g[2])) for g in w.get("grasp", ()))
        pre = tuple((tuple((str(k), float(v)) for k, v in b[0]), _cmd_or_none(b[2]) if len(b) > 2 else None, str(b[1])) for b in w.get("pre_base", ()))
        return cls(tuple(w["names"]), tuple(tuple(x) for x in w["deltas"]), tuple(w["backups"]), bool(w["lands"]), base, grasp, pre)


kind_of, is_base_task = TK.kind_of, TK.is_base_task      # the task table owns them


def vlim():
    return np.radians(np.asarray(C.MANUAL["joint_speed_deg_s"], float))          # datasheet speeds [rad/s] (SPEC)


# ----------------------------------------------------------------------------------------------------------------------- inputs
class PlanInputs:
    """everything the path planner needs, independent of the episode object: model (for the SRS constants), hold q per arm, the world."""

    def __init__(self, m, world, q0, task, wp=None):
        self.m, self.world, self.task = m, world, kind_of(task)
        self.task_name = str(task)
        default_sel = wp is None and is_base_task(task)
        self.route_form = None
        if default_sel:                                                                # a table-behind task has no GOAL_DXY plan: its default is lift -> base_move (route from the geometry) -> place
            self.route_form, wp = default_waypoint_form(task, world)
        self.wp = wp                                                                   # WaypointPlan | None (None = the default GOAL_DXY lift / carry / place)
        self.q0 = {s: np.asarray(q0[s], float) for s in SIDES}
        self.arms = {s: SRSArm(m, s) for s in SIDES}
        self.T0 = {s: self.arms[s].fk(self.q0[s]) for s in SIDES}                      # claw TCP pose at the hold = rigidly fixed relative to the object
        if default_sel:                                                                # the default route is accepted only if the WHOLE route passes the planned-geometry check (geometry_for -> base_route.check); else the next form
            def _try(form, wp):
                self.route_form, self.wp = form, wp
                geometry_for(self)
            self.route_form, self.wp = search_default(task, world, _try)

    def key(self):
        sk = getattr(self.world, "set_key_data", None)
        if callable(sk):                                                               # M6 (11-20): a set world (adapters/geom_world.GeomWorld): the key is over the SET, never a true value
            return self._key_set(sk())
        from world_model.v2.backends.scenes import contents as SC
        w = self.world
        tops = SC.support_tops(w)
        d = dict(task=self.task, obj_xy=list(w.obj_xy), tops={k: dict(top=v["top"], x=list(v["x"]), y=list(v["y"])) for k, v in tops.items()},
                 box=list(w.box_outer) if self.task == "box" else None, shelf_t=getattr(w, "shelf_t", None),
                 q0={s: [round(float(x), 9) for x in self.q0[s]] for s in SIDES}, lim=[SRSArm_limits(self.arms[s]) for s in SIDES],
                 params=dict(CLEAR_M=CLEAR_M[self.task], GOAL=TK.GOAL_DXY[self.task], LAT=LAT_CLEAR, DY=list(map(float, DY_GRID)), MW=MARGIN_WANT, MG=M_GOOD,
                             DS=DS, PSI=PSI_STEP_DEG, DQ=DQ_MAX, SS=list(SMOOTH_SIGMAS), SL=SMOOTH_MARGIN_LOSS, LAT_LEG=True, SM_LEG=False), v=4)
        if is_base_task(self.task_name):                                               # every geometry field of the world (cache key), from the geometry backend
            be = BR.default_backend()
            d["geo"] = dict(obj_xy=list(w.obj_xy), obj_yaw=float(getattr(w, "obj_yaw", 0.0)), box_outer=list(getattr(w, "box_outer", ()) or ()),
                            counter_top=float(w.counter_top), bc_dxy=list(getattr(w, "bc_dxy", ())), bc_yaw=float(getattr(w, "bc_yaw", 0.0)), bc_l1_h=getattr(w, "bc_l1_h", None),
                            c2_dxy=list(getattr(w, "c2_dxy", ())), goal=be.goal(w),
                            supports={k: {kk: (list(vv) if isinstance(vv, (tuple, list)) else vv) for kk, vv in v.items()} for k, v in be.supports(w).items()})
        if tuple(float(v) for v in getattr(w, "base_dpose", (0.0, 0.0, 0.0))) != (0.0, 0.0, 0.0):      # a moved base (the planning world after a pre-grasp base_move): only then a key field
            d["base_dpose"] = [round(float(v), 9) for v in w.base_dpose]
        if self.wp is not None:                                                        # only a waypoint plan adds a key: default-plan keys (and cache files) are unchanged
            d["wp"] = self.wp.key_data()
        return hashlib.sha256(json.dumps(d, sort_keys=True, default=float).encode()).hexdigest()[:20]

    def _key_set(self, set_data):
        """PlanInputs.key of a set world: the world enters only through GeomWorld.set_key_data() (readings' intersections, roles, kinds, geom map, base_dpose, task-structure flags).  No backend
        lookup (R5: the key is the same inside and outside BR.use_backend), no true value (R4).  v = "set1" keeps the set keys disjoint from the truth keys.  q0 / lim / params as the truth body."""
        d = dict(v="set1", task=self.task, task_name=self.task_name, set=set_data,
                 q0={s: [round(float(x), 9) for x in self.q0[s]] for s in SIDES}, lim=[SRSArm_limits(self.arms[s]) for s in SIDES], params=_key_params(self.task),
                 wp=None if self.wp is None else self.wp.key_data())
        return hashlib.sha256(json.dumps(d, sort_keys=True, default=float).encode()).hexdigest()[:20]


def _key_params(task):
    return dict(CLEAR_M=CLEAR_M[task], GOAL=TK.GOAL_DXY[task], LAT=LAT_CLEAR, DY=list(map(float, DY_GRID)), MW=MARGIN_WANT, MG=M_GOOD,
                DS=DS, PSI=PSI_STEP_DEG, DQ=DQ_MAX, SS=list(SMOOTH_SIGMAS), SL=SMOOTH_MARGIN_LOSS, LAT_LEG=True, SM_LEG=False)


def _plan_point(w):
    """the world the planner may read coordinates from: a set world's point (midpoint) world, else w itself (R4: a planner input never reads a true value in geometry mode)."""
    p = getattr(w, "point", None)
    return p() if callable(p) else w


def SRSArm_limits(arm):
    return [[round(float(a), 6), round(float(b), 6)] for a, b in zip(arm.lo, arm.hi)]


def inputs_from_episode(ep):
    wp = getattr(ep, "wp", None)
    if wp is not None and getattr(wp, "grasp", ()) and hasattr(ep, "plan_inputs"):      # 11-20 B4: a plan with a grasp step is keyed on the PLANNING world + the nominal hold (before and after the grasp), as compile / Rule 1 key it
        return ep.plan_inputs()
    tn = ep.task_name() if callable(getattr(ep, "task_name", None)) else ep.task       # 11-21: the FULL task name (box_bookcase), as inputs_for_world / compile key it: base_route.check reads the loaded card key `loaded:<task>/<cmd:g>` from it (ep.task is the object kind)
    return PlanInputs(ep.m, ep.world, ep.q0, tn, wp=getattr(ep, "wp", None))




def _cmd_or_none(c):
    """a plan's base command (float) or None: a default plan carries None (the arm geometry does not depend on it); timing it needs a command."""
    return None if c is None else float(c)


def _require_cmd(cmd, c0, where):
    c = cmd if cmd is not None else c0
    if c is None:
        raise ValueError(f"{where}: the base command is required (no default): pass plan(cmd=...) or a plan whose base move carries one")
    return float(c)

BASE_STOP_MAX_S = 4.0          # ASSUMED s: base_stop timeout (= CarryEpisode.BASE_STOP_MAX_S; 11-13 F2)
def first_passing_route(task, world, try_plan, backend=None, lift_extra_m=0.0, standoff_m=0.0):
    """-> (form, WaypointPlan): the first default plan (default_waypoint_form, forms in route_forms order) for which try_plan(form, wp) does not raise.  try_plan runs the WHOLE-route
    check (planned geometry + base_route.check); a PlanRefused with reason "base_sweep" skips that form, any other refusal is raised; no form left = PlanRefused (reason base_route_form)."""
    skip, why = [], []
    while True:
        try:
            form, wp = default_waypoint_form(task, world, backend, tuple(skip), lift_extra_m=lift_extra_m, standoff_m=standoff_m)
        except PlanRefused as e:
            if not why:
                raise
            raise PlanRefused("no default base route passes the whole-route check: " + " | ".join(why + [str(e)]), reason="base_route_form") from e
        try:
            try_plan(form, wp)
            return form, wp
        except PlanRefused as e:
            if e.info.get("reason") != "base_sweep":
                raise
            why.append(f"{form}: {e}")
            skip.append(form)


LIFT_SEARCH_M = (0.0, 0.01, 0.02, 0.03, 0.04, 0.05)   # USER 2026-12-04 ("Search per world (Rec.)": extra lift 0-5 cm, 1 cm steps): tried for an insert task's default plan, smallest first
STANDOFF_SEARCH_M = (0.0, 0.01, 0.02, 0.03)          # USER 2026-12-04 ("Search per world (Rec.)": stand-off 0-3 cm, 1 cm steps): the route ends this far back along its end heading, the arm insert grows by it
SEARCH_PRUNE_REASONS = ("no in-limit solution at the sample", "unreachable", "roof_clearance")   # refusals that end a lift's stand-off row (and the search at stand-off 0): ASSUMED
                                                                                                  # monotone (a longer insert / a higher lift does not regain arm reach or roof room)


def search_default(task, world, try_plan, backend=None, lift_extra_m=0.0):
    """-> (form, WaypointPlan): the default plan of a table-behind task that passes try_plan (the WHOLE-route check).  A task without an arm insert: first_passing_route at lift_extra_m.
    An insert task (box_bookcase, USER 2026-12-04 "Search per world"): extra lift (LIFT_SEARCH_M, on top of lift_extra_m) x base stand-off (STANDOFF_SEARCH_M), lift outer, smallest first;
    the first pair whose plan passes wins.  A pair refused by the whole-route check (reason base_route_form) goes to the next stand-off; a SEARCH_PRUNE_REASONS refusal skips the larger
    stand-offs of that lift and, at stand-off 0, ends the search.  Any refusal of the first pair other than base_route_form is raised unchanged (grasp_unreachable, a reach refusal of the
    plain default plan, ...), and so is any other refusal.  No pair left -> PlanRefused(reason base_route_form) naming each pair."""
    if TK.task(str(task)).insert_m <= 0:
        return first_passing_route(task, world, try_plan, backend, lift_extra_m)
    why = []
    for i, dl in enumerate(LIFT_SEARCH_M):
        for j, so in enumerate(STANDOFF_SEARCH_M):
            try:
                return first_passing_route(task, world, try_plan, backend, float(lift_extra_m) + dl, standoff_m=so)
            except PlanRefused as e:
                r = (getattr(e, "info", None) or {}).get("reason")
                if i == 0 and j == 0 and r != "base_route_form":
                    raise
                why.append(f"lift +{dl * 100:g} cm / stand-off {so * 100:g} cm: {r}")
                if r == "base_route_form":
                    continue
                if r in SEARCH_PRUNE_REASONS:
                    break
                raise
        else:
            continue
        if j == 0:
            break
    raise PlanRefused(f"{task}: no default base route passes the whole-route check at any searched extra lift / stand-off: " + " | ".join(why), reason="base_route_form", searched=why)


def default_waypoint(task, world, backend=None, lift_extra_m=0.0):
    """the default plan of a table-behind task whose route passes the WHOLE-route check (planned geometry + base_route.check) in `world` (search_default).  lift_extra_m: added
    to the default lift height (the mock oracle's lift), so the check sees the lift that runs.  With a caller-supplied backend (tests) only the route ranges apply (no geometry)."""
    if backend is not None:
        return default_waypoint_form(task, world, backend, lift_extra_m=lift_extra_m)[1]
    return search_default(task, world, lambda form, wp: geometry_for(inputs_for_world(task, world, wp)), lift_extra_m=lift_extra_m)[1]


def roof_room_worst(be, world, goal_support, zc):
    """M2 (proof under MODEL over the measured set): the gap between the crate top and the compartment roof at lift height zc, at the WORST end: the crate at its UPPER height standing on the
    HIGHEST start top, the roof at its LOWEST.  = z_roof - (t0 + zc + crate height) for a point world (the truth backend)."""
    gb = BR.geo_bounds(be, world)
    gbs = gb["supports"]
    crate = gb.get("crate")
    hz = float(crate["size_hi"][2]) if crate else float(be.object_box(world)["half"][2]) * 2
    zr = gbs[goal_support].get("z_roof")
    roof_lo = float(zr[0]) if zr is not None else float(be.supports(world)[goal_support]["z_roof"])
    return roof_lo - (float(gbs["counter"]["top"][1]) + zc + hz)


def route_select_cmd() -> float:
    """the base command the default plan's route is SELECTED at (the whole-route check needs one; admission picks the command later): core/base_box.ROUTE_CMD (USER 2026-12-04 "Always 0.1"),
    which must be a usable command of the MEASURED acceleration card.  Not an admission: every driven plan is compiled again at the admitted command
    (proposer/compile.compile_plan(cmd=)), and the route check runs again there; admission is capped at the same command.  No usable card command, or ROUTE_CMD not usable -> PlanRefused (missing_card)."""
    from world_model.v2.core import results as RES
    from world_model.v2.core.card import read_card, usable_commands
    try:
        u = usable_commands(read_card(RES.BASE_ACCEL_CARD)) if RES.BASE_ACCEL_CARD else ()
    except (OSError, ValueError):
        u = ()
    if not u:
        raise PlanRefused("route selection: no usable command in the base acceleration card (core/results.BASE_ACCEL_CARD)", reason="missing_card")
    from world_model.v2.core import base_box as BX
    if not any(abs(float(c) - BX.ROUTE_CMD) < 1e-9 for c in u):
        raise PlanRefused(f"route selection: command {BX.ROUTE_CMD:g} (core/base_box.ROUTE_CMD, USER 2026-12-04) is not a usable command of the base acceleration card "
                          f"(core/results.BASE_ACCEL_CARD; usable {sorted(u)})", reason="missing_card")
    return float(BX.ROUTE_CMD)


def default_waypoint_form(task, world, backend=None, skip_forms=(), lift_extra_m=0.0, standoff_m=0.0):
    """-> (route form, WaypointPlan).  skip_forms: route forms the caller found to fail the whole-route check.  The default plan of a table-behind task (ASSUMED shape, design section 2): lift CLEAR_M -> base_move (TaskDef route R1) -> straight down onto the goal support
    (the route puts the place pose of the object at the pick pose in the robot frame: scene.place_pose_xy), then release.  Arm-space deltas, base frame."""
    td = TK.task(str(task))
    be = backend or BR.default_backend()
    sup = be.supports(world)
    gs = sup[td.goal_support]
    t0 = float(sup["counter"]["top"])
    gb = BR.geo_bounds(be, world)                                      # M2: the measured set's bounds (the truth backend: degenerate, every number below is then the point number)
    gbs = gb["supports"]
    t0_lo, t0_hi = (float(v) for v in gbs["counter"]["top"])
    gs_hi = float(gbs[td.goal_support]["top"][1])
    zc = max(gs_hi, t0_hi) + CLEAR_M[td.kind] - t0_lo + float(lift_extra_m)   # lift_extra_m: a caller's extra lift (mock oracle), 0 = the default plan.  The lift clears the highest support on the path by CLEAR_M at the WORST end (= max(goal top, t0) + CLEAR_M - t0 for a point world)
    dz = float(gs["top"]) - (t0 + zc)
    g = be.goal(world)
    ins = float(g["insert_m"])
    if td.insert_m > 0 and "z_roof" in gs:                            # the crate (carried at lift height) must fit under the compartment roof during the insert
        room = roof_room_worst(be, world, td.goal_support, zc)
        if room < float(getattr(be, "CLEARANCE_MIN", 0.005)):
            raise PlanRefused(f"{td.name}: the crate top at lift height is {room * 1e3:.1f} mm below the compartment roof (needs >= {float(getattr(be, 'CLEARANCE_MIN', 0.005)) * 1e3:.1f} mm)",
                              reason="roof_clearance", room_m=float(room))
    be.hold_q(world)                                                   # the default grasp must exist in this world: GraspUnreachable (a PlanRefused, reason grasp_unreachable) fails closed here, before a route is picked
    if standoff_m and td.insert_m <= 0:
        raise ValueError(f"{td.name}: a base stand-off needs an arm insert to take it up (TaskDef.insert_m = {td.insert_m})")
    form, route, _ = BR.default_route_form(td, world, be, skip=skip_forms, standoff_m=standoff_m)      # stand-off: the route ends standoff_m back; the insert below grows by it
    sel = route_select_cmd()
    if td.insert_m > 0:        # box_bookcase (USER 11-16): lift -> base route (+ turn) -> insert straight into the compartment at lift height (base-frame +x = toward the bookcase after the turn) -> lower -> release
        # backups (USER 11-17): set_down for every step (landing on the plinth).
        bk = ("set_down", "set_down", "set_down")
        return form, WaypointPlan(("s0_lift", "s1_insert", "s2_place"), ((0.0, 0.0, zc), (round(ins + float(standoff_m), 9), 0.0, 0.0), (0.0, 0.0, round(dz, 9))), bk, True,
                                  ((1, route, sel),))
    return form, WaypointPlan(("s0_lift", "s2_place"), ((0.0, 0.0, zc), (0.0, 0.0, round(dz, 9))), ("set_down", "hold"), True,
                              ((1, route, sel),))


_WORLD_INPUTS = {}


def _hold_or_refuse(world, grasp=None):
    """claw hold pose of the world's own tabs (nyu_hold.hold_pose, MODEL, 11-19); no pose -> PlanRefused(reason="grasp_unreachable").
    grasp = None (today's grasp) | a WaypointPlan.grasp entry (side, roll_deg, pitch_deg)."""
    be = BR.default_backend()
    hq = be.hold_q(world) if grasp is None else be.hold_q(world, TY.GraspSpec(str(grasp[0]), None if grasp[1] is None else int(grasp[1]), float(grasp[2])))
    return {s: np.asarray(q).tolist() for s, q in hq.items()}      # backend.hold_q = nyu_hold.hold_pose; GraspUnreachable is a PlanRefused (reason "grasp_unreachable")


def planning_world(world, wp, backend=None):
    """the world the grasp and the carry are planned in (11-20 B3): `world` (the run world, base at its scene pose) with its base moved to the COMMANDED end pose of the pre-grasp
    base_move (Common.base_dpose = end pose - the scene's start pose; yaw wrapped to [-180, 180) deg, rounded 1e-9).  No pre-grasp move: `world` itself.  The measured end-pose error
    box is not modelled (B5: the commanded pose is used, ASSUMED)."""
    if wp is None or not wp.pre_base:
        return world
    return planning_world_route(world, wp.pre_base[0][0], backend)


def planning_world_route(world, route, backend=None):
    """planning_world for a pre-grasp route (normalized): `world` with its base at the end pose of `route` driven from the scene's start pose."""
    be = backend or BR.default_backend()
    w0 = dataclasses.replace(world, base_dpose=(0.0, 0.0, 0.0))
    p0 = be.start_pose(w0)
    pe = BR.route_end(p0, route)
    dyaw = (np.degrees(pe[2] - p0[2]) + 180.0) % 360.0 - 180.0
    return dataclasses.replace(w0, base_dpose=(round(float(pe[0] - p0[0]), 9), round(float(pe[1] - p0[1]), 9), round(float(dyaw), 9)))


def _compose_fixed(world):
    """the scene of a fixed-base task's world: a sim world composes as the contents builder does; a measured set world (it has .point(), see _plan_point) composes through the active backend
    as the grown set scene (geom_world.compose, base "fixed"), as proposer/compile._inputs does (the truth backend refuses a set world)."""
    from world_model.v2.backends.scenes import contents as SC
    if callable(getattr(world, "point", None)):
        return BR.default_backend().compose(world)
    return SC.compose(world)


def inputs_for_world(task, world, wp=None):
    """PlanInputs of `task` in the RUN world (its geometry), hold pose of contents/capture_nyu.json.  Table-behind: the compiled swerve scene of the world (geometry backend);
    other tasks: SC.compose(world).  Cached per (task, world, wp)."""
    from world_model.v2.backends.carry import envelope as E
    from world_model.v2.backends.scenes import contents as SC
    be = BR.default_backend()                                         # M3: a set backend's compose() is the GROWN scene (the collision rows then run on it)
    k = (str(task), repr(world), wp, getattr(be, "__name__", repr(be)), BR._base_clr(be))      # the effective clearance: base_route.check reads it (CLEARANCE_MIN / the REVIEW override)
    if k not in _WORLD_INPUTS:
        wpl = planning_world(world, wp)                                                # a pre-grasp base_move: the planning world has the base at its end pose
        m = be.compose(wpl) if is_base_task(task) else _compose_fixed(wpl)
        hq = _hold_or_refuse(wpl) if (wp is None or not wp.grasp) else _hold_or_refuse(wpl, wp.grasp[0])
        _WORLD_INPUTS[k] = PlanInputs(m, wpl, hq, task, wp=wp)
    return _WORLD_INPUTS[k]


@functools.lru_cache(maxsize=None)
def _nominal_inputs(task, wp=None):
    """default world of the task + the hold pose of contents/capture_nyu.json (what the static admission uses)."""
    from world_model.v2.backends.carry import envelope as E
    from world_model.v2.backends.scenes import contents as SC
    k = kind_of(task)
    if is_base_task(task):                                                         # table-behind: the task's own world (n_cups, world_kw) and the two-table swerve scene
        be = BR.default_backend()
        w = be.world_default(task)
        w = planning_world(w, wp)
        m = be.compose(w)
    else:
        w = (SC.TrayWorld(n_cups=int(task[4:]) if task.startswith("tray") and task[4:].isdigit() else 2) if k == "tray"
             else (SC.PotWorld() if k == "pot" else SC.BoxWorld()))
        m = SC.compose(w)
    return PlanInputs(m, w, _hold_or_refuse(w) if (wp is None or not wp.grasp) else _hold_or_refuse(w, wp.grasp[0]), task, wp=wp)


# ----------------------------------------------------------------------------------------------------------------------- object path
def _tops(inp):
    """support tops of the plan's world: the geometry backend for a table-behind task (a set backend's world is not a sim-world dataclass), contents.scenes.support_tops otherwise."""
    from world_model.v2.backends.scenes import contents as SC
    if is_base_task(inp.task_name):
        return BR.default_backend().supports(inp.world)
    return SC.support_tops(_plan_point(inp.world))                                  # a fixed-base set world: the tops of its point (midpoint) world; a sim world: itself


def object_path(inp: PlanInputs, dy):
    """-> (nodes (4,3) object offsets S, C1, C2, G; info).  Offsets from the start pose of obj_ref."""
    from world_model.v2.backends.scenes import contents as SC
    w, task = inp.world, inp.task
    tops = _tops(inp)
    t0 = tops["counter"]["top"]
    if inp.wp is not None:                                  # proposer's waypoints (WaypointPlan): its own nodes; dy only on the end of a pure rise
        nodes = inp.wp.nodes()
        if inp.wp.pure_rise_first:
            nodes[1, 1] += dy
        gxy = BR.default_backend().goal(w)["goal_xy"] if is_base_task(inp.task_name) else [float(_plan_point(w).obj_xy[0] + nodes[-1, 0]), float(_plan_point(w).obj_xy[1] + nodes[-1, 1])]
        return nodes, dict(z_c=float(nodes[:, 2].max()), goal_dz=float(nodes[-1, 2]), goal_xy=[float(gxy[0]), float(gxy[1])])
    goal_top = tops["shelf"]["top"] if (task == "box" and "shelf" in tops) else t0
    z_c = max(goal_top, t0) + CLEAR_M[task] - t0
    gx, gy = TK.GOAL_DXY[task]
    nodes = np.array([[0, 0, 0], [0, dy, z_c], [gx, gy, z_c], [gx, gy, goal_top - t0]], float)
    return nodes, dict(z_c=float(z_c), goal_dz=float(goal_top - t0), goal_xy=[float(_plan_point(w).obj_xy[0] + gx), float(_plan_point(w).obj_xy[1] + gy)])


def _collides(inp: PlanInputs, nodes, n=400):
    """object volume (AABB of the box, bloated LAT_CLEAR laterally; CLEAR_M[task] above the slab except on the landing move) vs the shelf slab along the polyline.  -> first colliding offset or None."""
    from world_model.v2.backends.scenes import contents as SC
    w = inp.world
    tops = _tops(inp)
    if inp.task != "box" or "shelf" not in tops:
        return None
    w = _plan_point(w)
    hx, hy, H = w.box_outer[0] / 2, w.box_outer[1] / 2, w.box_outer[2]
    yw = float(getattr(w, "obj_yaw", 0.0))                                           # AABB of the yawed crate (identical at yaw 0)
    hx, hy = abs(np.cos(yw)) * hx + abs(np.sin(yw)) * hy, abs(np.sin(yw)) * hx + abs(np.cos(yw)) * hy
    sx, sy, top, t = tops["shelf"]["x"], tops["shelf"]["y"], tops["shelf"]["top"], w.shelf_t
    z0 = tops["counter"]["top"]
    for k, (a, b) in enumerate(zip(nodes[:-1], nodes[1:])):
        for f in np.linspace(0, 1, n):
            o = a + (b - a) * f
            cx, cy, cz = w.obj_xy[0] + o[0], w.obj_xy[1] + o[1], z0 + o[2]
            xo = (cx + hx + LAT_CLEAR > sx[0]) and (cx - hx - LAT_CLEAR < sx[1])
            yo = (cy + hy + LAT_CLEAR > sy[0]) and (cy - hy - LAT_CLEAR < sy[1])
            landing = (k == len(nodes) - 2) if (inp.wp is None or inp.wp.lands) else False      # default plan: k == 2 of 3 moves
            zmin = top - 1e-6 if landing else top + CLEAR_M[inp.task] - 1e-9        # the last move lands ON the support: only penetration counts
            zo = (cz < zmin) and (cz + H > top - t)
            if xo and yo and zo:
                return o.tolist()
    return None


def _samples(nodes, ds=DS, names=MOVES):
    """polyline -> (offsets (N,3), seg index per sample (N,), {seg: (i0, i1)}); consecutive segments share their boundary sample."""
    pts, seg, bounds = [nodes[0]], [0], {}
    for k, (a, b) in enumerate(zip(nodes[:-1], nodes[1:])):
        n = max(3, int(np.ceil(np.linalg.norm(b - a) / ds - 1e-9)))
        i0 = len(pts) - 1
        for f in np.linspace(0, 1, n + 1)[1:]:
            pts.append(a + (b - a) * f)
            seg.append(k)
        bounds[names[k]] = (i0, len(pts) - 1)
    return np.array(pts), np.array(seg), bounds


# ----------------------------------------------------------------------------------------------------------------------- SRS candidate nodes + DP
def _margin(arm, q):
    return float(np.min(np.minimum(q - arm.lo, arm.hi - q)))


def _psi_grid(arm, q0):
    psi0 = arm.arm_angle(q0)
    if not np.isfinite(psi0):
        psi0 = 0.0
    n = int(round(360.0 / PSI_STEP_DEG))
    return psi0 + np.arange(n) * (2 * np.pi / n), float(psi0)


def _nodes(arm, T, psis):
    """all in-limit SRS solutions of pose T over the psi grid and both elbow roots: Q (n,7), PSI (n,), M (n,) margin."""
    pr = arm._prep(T)
    Q, P, M = [], [], []
    if pr is None:
        return np.zeros((0, 7)), np.zeros(0), np.zeros(0)
    for s4 in (0, 1):
        for psi in psis:
            for q in arm._solve(pr, psi, s4).values():
                if arm.in_limits(q):
                    Q.append(q)
                    P.append(psi)
                    M.append(_margin(arm, q))
    return (np.array(Q).reshape(-1, 7), np.array(P), np.array(M))


REACH_STEP_M = 0.01      # resolution of reach_summary's scan (a grid step, not a bound)
REACH_MAX_M = 0.40       # scan range of reach_summary
_REACH_MEMO = {}


def reach_summary(inp, z=0.0):
    """MODEL (USER 11-16, option b: the planner's refusal states the arms' reach).  Per robot axis (+x forward, -x back toward the robot, +y robot's left,
    -y robot's right; the hold frame), the largest crate offset from the grasp pose, scanned outward in REACH_STEP_M steps at height z, up to which BOTH
    arms have an in-limit SRS pose (any arm angle on the psi grid, any branch).  One axis at a time, lateral lift offset dy = 0; joint continuity and
    combined offsets are not checked.  -> dict(axis -> metres)."""
    key = (inp.key(), round(float(z), 3))
    if key in _REACH_MEMO:
        return _REACH_MEMO[key]
    psis = {s: _psi_grid(inp.arms[s], inp.q0[s])[0] for s in SIDES}
    out = {}
    for name, d in (("forward", (1.0, 0.0, 0.0)), ("back", (-1.0, 0.0, 0.0)), ("left", (0.0, 1.0, 0.0)), ("right", (0.0, -1.0, 0.0))):
        d, last = np.asarray(d), 0.0
        for k in range(1, int(round(REACH_MAX_M / REACH_STEP_M)) + 1):
            o = k * REACH_STEP_M * d + np.array([0.0, 0.0, float(z)])
            if not all(len(_nodes(inp.arms[s], _tcp_pose(inp.T0[s], o), psis[s])[0]) for s in SIDES):
                break
            last = k * REACH_STEP_M
        out[name] = round(last, 3)
    _REACH_MEMO[key] = out
    return out


def reach_text(inp, z=0.0):
    r = reach_summary(inp, z)
    return (f"arm reach (MODEL, planner): with the object {z:.2f} m above its grasp height, both arms have an in-limit pose for object offsets from the grasp pose, "
            f"along one robot axis at a time, up to: forward {r['forward']:.2f} m, back toward the robot {r['back']:.2f} m, robot's left {r['left']:.2f} m, "
            f"robot's right {r['right']:.2f} m ({REACH_STEP_M * 100:.0f} cm steps; combined offsets and joint continuity not checked).  "
            f"These offsets are relative to the robot; a base move carries the object with the robot and does not use arm reach.")


def _limit_violation(arm, T, psis):
    """the smallest joint-limit excess [rad] over all (psi, branch) solutions of pose T (inf if the pose is out of the arm's reach): how far outside its joint limits the closest solution is."""
    pr = arm._prep(T)
    if pr is None:
        return float("inf")
    best = float("inf")
    for s4 in (0, 1):
        for psi in psis:
            for q in arm._solve(pr, psi, s4).values():
                best = min(best, float(np.max(np.maximum(arm.lo - q, q - arm.hi))))
    return best


def _best_margin(arm, T, psis):
    """largest joint margin over all (psi, branch) solutions of pose T (-inf if none)."""
    q, p, m = _nodes(arm, T, psis)
    return float(m.max()) if m.size else -np.inf


def _reach_forward(Q, M, q0, mu, dq_max):
    """boolean reachability through the samples using only nodes with margin >= mu (sample 0 = the pinned hold q0).  -> list of boolean arrays or None."""
    alive = [np.array([True])]
    prev = q0[None, :]
    for i in range(1, len(Q)):
        ok = M[i] >= mu
        if not ok.any():
            return None
        d = np.max(np.abs(Q[i][None, :, :] - prev[:, None, :]), axis=2)               # (n_prev, n_i)
        a = ((d <= dq_max) & alive[-1][:, None]).any(axis=0) & ok
        if not a.any():
            return None
        alive.append(a)
        prev = Q[i]
    return alive


def _dp_chain(arm, T0, offs, q0, psis, corners=()):
    """-> dict(q (N,7), psi (N,), margin (N,), mu_star, mu_used, ...) or raises PlanRefused with the first sample that has no continuation."""
    N = len(offs)
    nodes = [(_nodes(arm, _tcp_pose(T0, offs[i]), psis)) for i in range(N)]
    Q = [np.asarray(q0, float)[None, :]] + [n[0] for n in nodes[1:]]
    PSI = [np.array([arm.arm_angle(q0)])] + [n[1] for n in nodes[1:]]
    M = [np.array([_margin(arm, q0)])] + [n[2] for n in nodes[1:]]
    for i in range(1, N):
        if len(Q[i]) == 0:
            miss = _limit_violation(arm, _tcp_pose(T0, offs[i]), psis[::2])
            raise PlanRefused(f"{arm.side}: no SRS solution inside the joint limits at path sample {i}/{N - 1} (object offset {offs[i].round(4).tolist()}); the closest "
                              f"configuration (best arm angle, all branches) is {miss:.3f} rad outside a joint limit (inf = pose out of reach)",
                              arm=arm.side, sample=i, offset=offs[i].tolist(), miss_rad=miss, reason="no in-limit solution at the sample")
    if _reach_forward(Q, M, Q[0][0], 0.0, DQ_MAX) is None:                           # which sample breaks the chain (for the message)
        alive_last, prev = np.array([True]), Q[0]
        for i in range(1, N):
            d = np.max(np.abs(Q[i][None, :, :] - prev[:, None, :]), axis=2)
            a = ((d <= DQ_MAX) & alive_last[:, None]).any(axis=0)
            if not a.any():
                raise PlanRefused(f"{arm.side}: no joint-continuous chain (|dq|_inf <= {DQ_MAX} rad per {DS * 100:.0f} cm) reaches path sample {i}/{N - 1} "
                                  f"(object offset {offs[i].round(4).tolist()}); the in-limit solutions there are disconnected from the hold pose",
                                  arm=arm.side, sample=i, offset=offs[i].tolist(), reason="disconnected")
            alive_last, prev = a, Q[i]
    lo, hi = 0.0, float(max(m.max() for m in M[1:]))
    for _ in range(18):                                                              # bottleneck margin: largest mu with a feasible chain
        mu = 0.5 * (lo + hi)
        if _reach_forward(Q, M, Q[0][0], mu, DQ_MAX) is None:
            hi = mu
        else:
            lo = mu
    mu_star = lo
    mu_use = min(mu_star, M_GOOD)
    alive = _reach_forward(Q, M, Q[0][0], mu_use, DQ_MAX)
    # min-cost chain (sum of squared joint steps = smoothest) among nodes with margin >= mu_use
    cost = [np.zeros(1)]
    par = [None]
    for i in range(1, N):
        d = Q[i][None, :, :] - Q[i - 1][:, None, :]
        dd = np.max(np.abs(d), axis=2)
        c = np.sum(d * d, axis=2) + np.where((dd <= DQ_MAX) & alive[i - 1][:, None], 0.0, np.inf) + np.where(alive[i][None, :], 0.0, np.inf)
        c = c + cost[-1][:, None]
        par.append(np.argmin(c, axis=0))
        cost.append(np.min(c, axis=0))
    j = int(np.argmin(cost[-1]))
    idx = [j]
    for i in range(N - 1, 0, -1):
        j = int(par[i][j])
        idx.append(j)
    idx = idx[::-1]
    q = np.array([Q[i][idx[i]] for i in range(N)])
    psi = np.array([PSI[i][idx[i]] for i in range(N)])
    mg = np.array([M[i][idx[i]] for i in range(N)])
    sm = _smooth_chain(arm, T0, offs, q, psi, mg, mu_use, corners)
    return dict(q=sm["q"], psi=sm["psi"], margin=sm["margin"], mu_star=float(mu_star), mu_used=float(mu_use), n_nodes=[int(len(x)) for x in Q],
                smooth=dict(sigma=sm["sigma"], max_d2_raw=sm["d2_raw"], max_d2=sm["d2"]))


def _max_d2(q, corners=()):
    """largest second difference of q(s) [rad].  `corners` = sample indices where two rest-to-rest pieces join (a corner of the object polyline): the joint path
    has a real kink there and each piece starts/ends at rest, so those samples are left out (USER 11-17 fix: the corner used to dominate the metric, so the
    smoothing never 'improved' it and was dropped for the right arm, sigma 0.0)."""
    if len(q) <= 2:
        return 0.0
    d2 = np.abs(q[2:] - 2 * q[1:-1] + q[:-2]).max(1)
    if corners:
        keep = np.ones(len(d2), bool)
        for c in corners:
            if 1 <= c <= len(q) - 2:
                keep[c - 1] = False
        d2 = d2[keep] if keep.any() else d2
    return float(d2.max())


def _smooth_chain(arm, T0, offs, q, psi, mg, mu_use, corners=()):
    """the DP chain sits on a psi GRID (PSI_STEP_DEG), which makes q(s) a staircase.  Smooth psi(s) (Gaussian over SMOOTH_SIGMAS samples, first sample pinned = the hold pose),
    re-solve the IK exactly at the smoothed psi on the branch nearest the previous sample, and keep the smoothest candidate (smallest max second difference of q) that
    stays inside the joint limits with margin >= mu_use - SMOOTH_MARGIN_LOSS and |dq| <= DQ_MAX.  Falls back to the DP chain."""
    from scipy.ndimage import gaussian_filter1d
    best = dict(q=q, psi=psi, margin=mg, sigma=0.0, d2_raw=_max_d2(q, corners), d2=_max_d2(q, corners))
    pu = np.unwrap(psi)
    for sig in SMOOTH_SIGMAS:
        ps = gaussian_filter1d(pu, sig, mode="nearest")
        ps[0] = pu[0]
        qn, mn = [q[0]], [mg[0]]
        ok = True
        for i in range(1, len(offs)):
            pr = arm._prep(_tcp_pose(T0, offs[i]))
            if pr is None:
                ok = False
                break
            cands = [x for s4 in (0, 1) for x in arm._solve(pr, ps[i], s4).values() if arm.in_limits(x)]
            if not cands:
                ok = False
                break
            d = [float(np.max(np.abs(x - qn[-1]))) for x in cands]
            j = int(np.argmin(d))
            m_ = _margin(arm, cands[j])
            if d[j] > DQ_MAX or m_ < mu_use - SMOOTH_MARGIN_LOSS:
                ok = False
                break
            qn.append(cands[j])
            mn.append(m_)
        if not ok:
            continue
        qn = np.array(qn)
        d2 = _max_d2(qn, corners)
        if d2 < best["d2"]:
            best = dict(q=qn, psi=ps.copy(), margin=np.array(mn), sigma=float(sig), d2_raw=best["d2_raw"], d2=d2)
    return best


# ----------------------------------------------------------------------------------------------------------------------- the geometry (a_plan independent)
class Geometry:
    """planned object path + both arms' joint configurations at the samples.  Pure data (JSON-able via to_json)."""

    def __init__(self, task, nodes, offs, seg, bounds, q, margin, psi, fk_pos, fk_rot, info):
        self.task, self.nodes, self.offs, self.seg, self.bounds = task, nodes, offs, seg, bounds
        self.q, self.margin, self.psi, self.fk_pos, self.fk_rot, self.info = q, margin, psi, fk_pos, fk_rot, info

    def to_json(self):
        L = lambda x: np.asarray(x).tolist()
        return dict(task=self.task, nodes=L(self.nodes), offs=L(self.offs), seg=L(self.seg), bounds={k: list(v) for k, v in self.bounds.items()},
                    q={s: L(v) for s, v in self.q.items()}, margin={s: L(v) for s, v in self.margin.items()}, psi={s: L(v) for s, v in self.psi.items()},
                    fk_pos={s: L(v) for s, v in self.fk_pos.items()}, fk_rot={s: L(v) for s, v in self.fk_rot.items()}, info=self.info)

    @classmethod
    def from_json(cls, d):
        A = lambda x: np.asarray(x, float)
        return cls(d["task"], A(d["nodes"]), A(d["offs"]), np.asarray(d["seg"], int), {k: tuple(v) for k, v in d["bounds"].items()},
                   {s: A(v) for s, v in d["q"].items()}, {s: A(v) for s, v in d["margin"].items()}, {s: A(v) for s, v in d["psi"].items()},
                   {s: A(v) for s, v in d["fk_pos"].items()}, {s: A(v) for s, v in d["fk_rot"].items()}, d["info"])


def _dys(inp: PlanInputs):
    """lateral lift offsets tried: DY_GRID (default plan, or a waypoint plan whose first move is a pure rise), else only 0 (dy would change nothing)."""
    return DY_GRID if (inp.wp is None or inp.wp.pure_rise_first) else (0.0,)


def _screen_dy(inp: PlanInputs, psis):
    """-> list of (dy, bottleneck margin) over DY_GRID: best (psi, branch) margin of both arms at screening poses along the lift and the start of the carry."""
    out = []
    for dy in _dys(inp):
        nodes, _ = object_path(inp, float(dy))
        if _collides(inp, nodes) is not None:
            continue
        pts = [nodes[1] * f for f in (0.5, 0.75, 1.0)] + [nodes[1] + (nodes[2] - nodes[1]) * 0.25 if len(nodes) > 2 else nodes[1]]
        b = np.inf
        for s in SIDES:
            for o in pts:
                b = min(b, _best_margin(inp.arms[s], _tcp_pose(inp.T0[s], o), psis[s][0][::2]))
            if b <= 0:
                break
        out.append((float(dy), float(b)))
    return out


def plan_geometry(inp: PlanInputs, use_cache=True):
    key = inp.key()
    f = CACHE_DIR / f"geo_{inp.task}_{key}.json"
    if use_cache and f.exists():
        try:
            return Geometry.from_json(json.loads(f.read_text()))
        except Exception:
            pass
    psis = {s: _psi_grid(inp.arms[s], inp.q0[s]) for s in SIDES}
    scr = _screen_dy(inp, psis)
    if not scr:
        raise PlanRefused("every lateral lift offset collides with the shelf", reason="collision")
    good = sorted([x for x in scr if x[1] >= MARGIN_WANT], key=lambda x: (abs(x[0]), -x[1]))
    order = good + sorted([x for x in scr if x[1] < MARGIN_WANT], key=lambda x: -x[1])
    last_err = None
    for dy, bscr in order:
        if bscr <= 0:
            continue
        nodes, oi = object_path(inp, dy)
        offs, seg, bounds = _samples(nodes, names=(inp.wp.names if inp.wp is not None else MOVES))
        try:
            ch = {s: _dp_chain(inp.arms[s], inp.T0[s], offs, inp.q0[s], psis[s][0], corners=tuple(sorted({b[0] for b in bounds.values()} - {0}))) for s in SIDES}
        except PlanRefused as e:
            last_err = e
            continue
        fk = {s: _fk_check(inp.arms[s], inp.T0[s], offs, ch[s]["q"]) for s in SIDES}
        bad = [(s, i, float(fk[s][0][i])) for s in SIDES for i in range(len(offs)) if fk[s][0][i] > FK_TOL_M or fk[s][1][i] > FK_TOL_RAD]
        if bad:
            last_err = PlanRefused(f"FK validation failed (arm, sample, miss m): {bad[:3]}", reason="fk")
            continue
        info = dict(dy=float(dy), screen=scr, screen_bottleneck=float(bscr), **oi, n_samples=int(len(offs)), mu_star={s: ch[s]["mu_star"] for s in SIDES},
                    mu_used={s: ch[s]["mu_used"] for s in SIDES}, n_nodes_max={s: max(ch[s]["n_nodes"]) for s in SIDES},
                    margin_min={s: float(ch[s]["margin"].min()) for s in SIDES}, psi0={s: psis[s][1] for s in SIDES},
                    smooth={s: ch[s]["smooth"] for s in SIDES})
        g = Geometry(inp.task, nodes, offs, seg, bounds, {s: ch[s]["q"] for s in SIDES}, {s: ch[s]["margin"] for s in SIDES}, {s: ch[s]["psi"] for s in SIDES},
                     {s: fk[s][0] for s in SIDES}, {s: fk[s][1] for s in SIDES}, info)
        if use_cache:
            try:
                CACHE_DIR.mkdir(parents=True, exist_ok=True)
                tmp = f.with_suffix(f".tmp{os.getpid()}")
                tmp.write_text(json.dumps(g.to_json(), default=float))
                tmp.replace(f)
            except OSError:
                pass
        return g
    if last_err is not None:
        raise last_err
    nodes0, _ = object_path(inp, 0.0)                                             # name the arm and the miss at the top of the lift (dy = 0)
    miss = {s: _limit_violation(inp.arms[s], _tcp_pose(inp.T0[s], nodes0[1]), psis[s][0][::2]) for s in SIDES}
    arm_w = max(miss, key=miss.get)
    raise PlanRefused(f"no lateral lift offset on the grid has an in-limit configuration for both arms along the lift/carry start (bottleneck margin <= 0); at the lift top "
                      f"(object offset {nodes0[1].round(4).tolist()}, dy = 0) the {arm_w} arm's closest configuration is {miss[arm_w]:.3f} rad outside a joint limit "
                      f"(inf = out of reach)", reason="unreachable", arm=arm_w, offset=nodes0[1].tolist(), miss_rad=miss, screen=scr)


# ----------------------------------------------------------------------------------------------------------------------- TOPP-RA timing
class Piece:
    """one rest-to-rest piece: arrays at the control period (n+1 rows): q {side}, qd, qdd, object offset p (n+1,3), and the summary numbers."""

    def __init__(self, T, q, qd, qdd, p, pdd, qd_ratio, **meta):
        self.T, self.q, self.qd, self.qdd, self.p, self.pdd, self.qd_ratio, self.meta = T, q, qd, qdd, p, pdd, qd_ratio, meta

    @property
    def n(self):
        return self.p.shape[0] - 1

    def summary(self):
        return dict(T=round(float(self.T), 4), a_obj_max=np.abs(self.pdd).max(0).round(5).tolist(), qd_ratio_max=round(float(self.qd_ratio), 4),
                    qdd_max=round(float(max(np.abs(self.qdd[s]).max() for s in SIDES)), 3), **self.meta)


def _toppra(QL, QR, P, a_cap):
    """rest-to-rest TOPP-RA through the knots.  -> Piece."""
    import toppra as ta
    import toppra.algorithm as alg
    import toppra.constraint as tc
    P = np.asarray(P, float)
    Pstart = P[0].copy()
    P = P - Pstart
    Y = np.hstack([QL, QR, P])
    ds = np.sqrt(np.sum(np.diff(Y[:, :14], axis=0) ** 2, axis=1) + np.sum(np.diff(P, axis=0) ** 2, axis=1))
    keep = np.r_[True, ds > 1e-6]
    Y, P = Y[keep], P[keep]
    dp = np.linalg.norm(np.diff(Y[:, 14:], axis=0), axis=1)
    if dp.min() > 1e-9:                                  # the object moves between every pair of knots: parametrize by its arc length (the straight-line object offset is then exactly linear in s)
        ds = dp
    else:                                                # retrace start (the commanded q is off the path): combined joint + object metric
        ds = np.sqrt(np.sum(np.diff(Y[:, :14], axis=0) ** 2, axis=1) + dp ** 2)
    s = np.r_[0.0, np.cumsum(ds)]
    s /= s[-1]
    if len(s) < 3:                                                                   # spline needs >= 3 knots: add the midpoint
        Y = np.vstack([Y[0], 0.5 * (Y[0] + Y[-1]), Y[-1]])
        s = np.array([0.0, 0.5, 1.0])
    path = ta.SplineInterpolator(s, Y)
    v = vlim()
    vl = np.r_[v, v, np.full(3, BIG_VEL)]
    al = np.r_[np.full(14, float(QDD_MAX)), np.full(3, float(a_cap))]
    cons = [tc.JointVelocityConstraint(np.vstack([-vl, vl]).T), tc.JointAccelerationConstraint(np.vstack([-al, al]).T)]
    inst = alg.TOPPRA(cons, path, gridpoints=np.linspace(0, 1, N_GRID), parametrizer="ParametrizeConstAccel")
    jc = inst.compute_trajectory(0, 0)
    if jc is None:
        raise PlanRefused("TOPP-RA found no feasible time parametrization", reason="toppra")
    T = float(jc.duration)
    if RAMP_T_S > 0 and T > 0:
        ramp = _ramp_profile(jc, RAMP_T_S)
        T = ramp["T"]
        n = max(int(np.ceil(T / DT - 1e-9)), 1)
        ts = np.minimum(np.arange(n + 1) * DT, T)
        sv, vv, uv = (np.interp(ts, ramp["t"], ramp[k]) for k in ("s", "v", "u"))
        P_ = jc._path
        y = P_(sv)
        yd = P_(sv, 1) * vv[:, None]
        ydd = P_(sv, 2) * (vv ** 2)[:, None] + P_(sv, 1) * uv[:, None]
    else:
        n = max(int(np.ceil(T / DT - 1e-9)), 1)
        ts = np.minimum(np.arange(n + 1) * DT, T)
        y, yd, ydd = jc(ts, 0), jc(ts, 1), jc(ts, 2)
    q = {"left": y[:, :7], "right": y[:, 7:14]}
    qd = {"left": yd[:, :7], "right": yd[:, 7:14]}
    qdd = {"left": ydd[:, :7], "right": ydd[:, 7:14]}
    ratio = max(float(np.max(np.abs(qd[s]) / v)) for s in SIDES)
    p = y[:, 14:] + Pstart                                                           # object offset from the path start S (absolute)
    return Piece(n * DT, q, qd, qdd, p, ydd[:, 14:], ratio)


def _ramp_profile(jc, tr, dtf=0.00025):
    """TOPP-RA's s-ddot(t) is piecewise constant (bang-bang).  Box-filter it (causal, width tr) on a fine time grid and integrate: s-ddot becomes continuous (ramps of
    duration tr; jerk <= a/tr), s-dot returns exactly to 0 at the end (unit-area kernel), the final path position is unchanged (convolution preserves the integral of
    s-dot), |p-ddot| <= the cap (averaging), duration + tr.  -> dict(t, s, v, u, T).  Joint speed/accel limits are only approximately kept (the profile is shifted by tr/2 in
    time against the limit curves): the caller reports the qd ratio and max |qdd|."""
    T0 = float(jc.duration)
    tf = np.arange(0.0, T0 + dtf, dtf)
    uf = jc._us[np.clip(np.searchsorted(jc._ts, tf, side="right") - 1, 0, len(jc._us) - 1)]
    k = max(int(round(tr / dtf)), 1)
    L = len(uf) + k
    cs = np.r_[0.0, np.cumsum(np.r_[np.zeros(k), uf, np.zeros(k)])]
    u = (cs[k + 1:k + 1 + L] - cs[1:1 + L]) / k                                     # causal moving average: u[j] = mean(uf[j-k+1 .. j]), zeros outside
    t = np.arange(len(u)) * dtf
    v = np.r_[0.0, np.cumsum(0.5 * (u[1:] + u[:-1]) * dtf)]
    s = np.r_[0.0, np.cumsum(0.5 * (v[1:] + v[:-1]) * dtf)]
    s_end = float(jc._ss[-1])
    s *= s_end / s[-1]                                                              # remove the O(dtf^2) quadrature drift (relative 1e-6)
    v[-1] = 0.0
    return dict(t=t, s=s, v=v, u=u, T=float(t[-1]))


def _joint_only_piece(KL, KR, p0, t_min=0.1):
    """a tiny rest-to-rest joint move from the first to the last knot with the object not moving (smoothstep, duration >= t_min and long enough for the datasheet speeds)."""
    q0 = {"left": KL[0], "right": KR[0]}
    dq = {"left": KL[-1] - KL[0], "right": KR[-1] - KR[0]}
    v = vlim()
    T = max(t_min, 1.5 * max(float(np.max(np.abs(dq[s]) / v)) for s in SIDES) * 1.05)
    n = int(np.ceil(T / DT - 1e-9))
    T = n * DT
    a = np.arange(n + 1) * DT / T
    u, ud, udd = a * a * (3 - 2 * a), 6 * a * (1 - a) / T, (6 - 12 * a) / T ** 2
    q = {s: q0[s] + u[:, None] * dq[s] for s in SIDES}
    qd = {s: ud[:, None] * dq[s] for s in SIDES}
    qdd = {s: udd[:, None] * dq[s] for s in SIDES}
    p = np.repeat(np.asarray(p0, float)[None, :], n + 1, axis=0)
    return Piece(T, q, qd, qdd, p, np.zeros((n + 1, 3)), max(float(np.max(np.abs(qd[s]) / v)) for s in SIDES))


def _smooth_piece(Q, dur):
    """smoothstep timing (legacy retreat) through knots Q (k,7) of ONE arm over `dur` s, stretched if a joint speed limit binds.  -> (q (n+1,7), qd, T)."""
    from scipy.interpolate import CubicSpline
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]
    s /= s[-1]
    cs = CubicSpline(s, Q)
    v = vlim()
    T = dur
    for _ in range(30):
        n = int(np.ceil(T / DT - 1e-9))
        t = np.minimum(np.arange(n + 1) * DT, T)
        a = t / T
        u = a * a * (3 - 2 * a)
        du = 6 * a * (1 - a) / T
        q = cs(u)
        qd = cs(u, 1) * du[:, None]
        r = float(np.max(np.abs(qd) / v))
        if r <= 1.0:
            return q, qd, n * DT
        T *= r * 1.02
    raise PlanRefused("retreat cannot satisfy the joint speed limits", reason="retreat_speed")


# ----------------------------------------------------------------------------------------------------------------------- the plan object (what the episode tracks)
class ClosedChainPlan:
    """geometry + timing.  Immutable after construction except the lazily built retreat paths; `ep.cc` points to one of these."""

    def __init__(self, geo: Geometry, inp: PlanInputs, a_plan):
        self.geo, self.inp, self.a_plan = geo, inp, float(a_plan)
        self.pieces = {}
        for sg in geo.bounds:                                  # MOVES for the default plan, the waypoint plan's names otherwise
            i0, i1 = geo.bounds[sg]
            self.pieces[sg] = _toppra(geo.q["left"][i0:i1 + 1], geo.q["right"][i0:i1 + 1], geo.offs[i0:i1 + 1], self.a_plan)
        self._retreat = {}
        self._retrace_cache = {}

    # ---- nominal
    def segment(self, seg):
        return self.pieces[seg]

    def seg_margin_min(self, seg):
        i0, i1 = self.geo.bounds[seg]
        return float(min(self.geo.margin[s][i0:i1 + 1].min() for s in SIDES))

    def seg_fk_max(self, seg):
        i0, i1 = self.geo.bounds[seg]
        return float(max(self.geo.fk_pos[s][i0:i1 + 1].max() for s in SIDES))

    def accel_record(self, seg):
        pc = self.pieces[seg]
        a = float(np.abs(pc.pdd).max())
        return dict(T=round(pc.T, 4), a_plan=self.a_plan, a_cmd_peak=round(a, 5), clamped=False)

    # ---- retrace (backups): rest to rest per segment, planned joint path in reverse, a = a_backup
    def _nearest(self, seg, q_now):
        """continuous index u* in [0, n-1] on the sampled path of `seg` closest (sum of both arms, joint 2-norm) to the commanded q.  Uses the knots refined by linear interpolation."""
        i0, i1 = self.geo.bounds[seg]
        K = np.hstack([self.geo.q["left"][i0:i1 + 1], self.geo.q["right"][i0:i1 + 1]])
        qn = np.concatenate([q_now["left"], q_now["right"]])
        best = (np.inf, 0.0)
        for k in range(len(K) - 1):
            a, b = K[k], K[k + 1]
            ab = b - a
            f = float(np.clip((qn - a) @ ab / max(ab @ ab, 1e-18), 0, 1))
            d = float(np.linalg.norm(a + f * ab - qn))
            if d < best[0]:
                best = (d, k + f)
        return best[1], best[0]

    def retrace(self, q_now, segs, a_backup):
        """pieces (list of Piece) from the commanded q back to the start of segs[0], then each following segment of `segs` reversed.  Each piece rest to rest."""
        out = []
        qn = {s: np.asarray(q_now[s], float) for s in SIDES}
        for j, sg in enumerate(segs):
            i0, i1 = self.geo.bounds[sg]
            if j == 0:
                u, dist = self._nearest(sg, qn)
                k = int(np.floor(u))
                f = u - k
                if f < 1e-3:                                                          # snap to a knot (1e-3 of a 1 cm step) so TOPP-RA never sees two almost equal knots
                    f = 0.0
                elif f > 1 - 1e-3:
                    k, f = k + 1, 0.0
                # the piece STARTS at the commanded q (no reference jump); the object offset there is the projection u* on the planned path
                P0 = self.geo.offs[i0 + k] * (1 - f) + self.geo.offs[i0 + k + 1] * f if f > 0 else self.geo.offs[i0 + k]
                idx = list(range(k, -1, -1)) if (f > 0 or k == 0) else list(range(k - 1, -1, -1))     # f == 0: knot k is replaced by the commanded q
                knots_L = [qn["left"]] + [self.geo.q["left"][i0 + i] for i in idx]
                knots_R = [qn["right"]] + [self.geo.q["right"][i0 + i] for i in idx]
                P = [P0] + [self.geo.offs[i0 + i] for i in idx]
            else:
                knots_L = list(self.geo.q["left"][i0:i1 + 1][::-1])
                knots_R = list(self.geo.q["right"][i0:i1 + 1][::-1])
                P = list(self.geo.offs[i0:i1 + 1][::-1])
            KL, KR, PP = np.array(knots_L), np.array(knots_R), np.array(P)
            if np.max(np.linalg.norm(np.diff(np.hstack([KL, KR]), axis=0), axis=1), initial=0.0) < 1e-4 and len(KL) <= 2:      # already at the start (< 1e-4 rad)
                continue
            if np.linalg.norm(PP[-1] - PP[0]) < 1e-9:                                   # no object motion (the commanded q is already at the segment start): joint-only smoothstep
                out.append(_joint_only_piece(KL, KR, PP[0]))
            else:
                out.append(_toppra(KL, KR, PP, a_backup))
        return out

    def advance(self, q_now, segs, a_backup):
        """11-13 (F1): pieces (list of Piece) from the commanded q FORWARD along the planned path to the end of segs[0], then each following segment of `segs` forward
        (the backup of a place step after the base move continues down onto the goal support).  Each piece rest to rest, a = a_backup (carry.A_BACKUP, ASSUMED)."""
        out = []
        qn = {s: np.asarray(q_now[s], float) for s in SIDES}
        for j, sg in enumerate(segs):
            i0, i1 = self.geo.bounds[sg]
            n = i1 - i0 + 1
            if j == 0:
                u, dist = self._nearest(sg, qn)
                k = int(np.floor(u))
                f = u - k
                if f < 1e-3:
                    f = 0.0
                elif f > 1 - 1e-3:
                    k, f = k + 1, 0.0
                if k >= n - 1:                                                        # already at the segment end
                    continue
                P0 = self.geo.offs[i0 + k] * (1 - f) + self.geo.offs[i0 + k + 1] * f if f > 0 else self.geo.offs[i0 + k]
                idx = list(range(k + 1, n))                                           # f > 0: the knot k+1 is next; f == 0: knot k is replaced by the commanded q
                KL = np.array([qn["left"]] + [self.geo.q["left"][i0 + i] for i in idx])
                KR = np.array([qn["right"]] + [self.geo.q["right"][i0 + i] for i in idx])
                PP = np.array([P0] + [self.geo.offs[i0 + i] for i in idx])
            else:
                KL, KR, PP = np.array(self.geo.q["left"][i0:i1 + 1]), np.array(self.geo.q["right"][i0:i1 + 1]), np.array(self.geo.offs[i0:i1 + 1])
            if np.linalg.norm(PP[-1] - PP[0]) < 1e-9:
                out.append(_joint_only_piece(KL, KR, PP[0]))
            else:
                out.append(_toppra(KL, KR, PP, a_backup))
        return out

    # ---- retreat after release (weld off): claws move +-y by RETREAT_M, orientation fixed
    def retreat(self, where):
        """where in ("goal", "start").  Each claw translates outward (left +y, right -y) with the orientation fixed, as far as RETREAT_M allows: the largest distance
        (0.5 cm steps) whose SRS chain exists (checked by the best-psi margin, then the DP).  -> dict(q {side} (n+1,7), T, d {side} achieved retreat [m], qd_ratio)."""
        if where in self._retreat:
            return self._retreat[where]
        inp, geo = self.inp, self.geo
        i = -1 if where == "goal" else 0
        qs, dd = {}, {}
        for s in SIDES:
            sign = 1.0 if s == "left" else -1.0
            arm = inp.arms[s]
            psis, _ = _psi_grid(arm, geo.q[s][i])
            d = RETREAT_M
            while d > 1e-9 and _best_margin(arm, _tcp_pose(inp.T0[s], geo.offs[i] + np.array([0.0, sign * d, 0.0])), psis[::2]) <= 0:
                d = round(d - 0.005, 6)
            if d <= 1e-9:
                raise PlanRefused(f"{s}: no retreat of the claw is reachable from the {where} pose", arm=s, reason="retreat")
            while True:
                o = np.array([geo.offs[i] + np.array([0.0, sign * d * f, 0.0]) for f in np.linspace(0, 1, 7)])
                try:
                    ch = _dp_chain(arm, inp.T0[s], o, geo.q[s][i], psis)
                    break
                except PlanRefused:
                    d = round(d - 0.005, 6)
                    if d <= 1e-9:
                        raise
            pe, re = _fk_check(arm, inp.T0[s], o, ch["q"])
            if pe.max() > FK_TOL_M or re.max() > FK_TOL_RAD:
                raise PlanRefused(f"retreat FK validation failed on the {s} arm", arm=s, reason="fk")
            qs[s], dd[s] = ch["q"], d
        res = {s: _smooth_piece(qs[s], RETREAT_T) for s in SIDES}                      # legacy time, both claws; stretched if a joint speed limit binds
        T = max(r[2] for r in res.values())
        if abs(T - RETREAT_T) > 1e-9:
            res = {s: _smooth_piece(qs[s], T) for s in SIDES}
            T = max(r[2] for r in res.values())
        n = int(round(T / DT))
        rec = dict(q={s: _pad(res[s][0], n + 1) for s in SIDES}, T=n * DT, d=dd, qd_ratio=max(float(np.max(np.abs(res[s][1]) / vlim())) for s in SIDES))
        self._retreat[where] = rec
        return rec

    # ---- summary numbers per segment
    def summary(self):
        geo = self.geo
        out = {}
        for sg in geo.bounds:
            i0, i1 = geo.bounds[sg]
            pc = self.pieces[sg]
            out[sg] = dict(pc.summary(), fk_pos_max_m={s: float(geo.fk_pos[s][i0:i1 + 1].max()) for s in SIDES},
                           fk_rot_max_rad={s: float(geo.fk_rot[s][i0:i1 + 1].max()) for s in SIDES},
                           margin_min={s: round(float(geo.margin[s][i0:i1 + 1].min()), 4) for s in SIDES}, n_samples=int(i1 - i0 + 1))
        return out


def _pad(a, n):
    if len(a) >= n:
        return a[:n]
    return np.vstack([a, np.repeat(a[-1:], n - len(a), axis=0)])


# ----------------------------------------------------------------------------------------------------------------------- planner
_GEO = {}
_PLANS = {}


class RefusedMemo:
    """a1 11-22 (performance only): a memoized PlanRefused (message + info), stored in the same memo dict as the successes so clearing the dict clears it."""
    __slots__ = ("msg", "info")

    def __init__(self, msg, info):
        self.msg, self.info = msg, info


def _route_memo_extra(inp):
    """what BR.check / check_pre read besides inp.key(): the effective base clearance (backend CLEARANCE_MIN or the REVIEW override) and the base-move commands (carry_tracking_margin(cmd, ...)).
    () for a plan without a base move, so fixed-base keys are unchanged."""
    wp = inp.wp
    if wp is None or not (wp.base or wp.pre_base):
        return ()
    return (BR._base_clr(BR.default_backend()), tuple(c for _, _, c in wp.base), tuple(c for _, c, _ in wp.pre_base))


def geometry_for(inp: PlanInputs):
    k = inp.key()
    ex = _route_memo_extra(inp)
    if ex:
        k = (k, ex)
    if isinstance(_GEO.get(k), RefusedMemo):
        raise PlanRefused(_GEO[k].msg, **_GEO[k].info)
    if k not in _GEO:
      try:
        g = plan_geometry(inp)
        if inp.wp is not None and inp.wp.base:                   # base route: swept clearance, height over counter 2, table-2 reach info (base_route.check; raises PlanRefused)
            g.info = dict(g.info, base=BR.check(inp.world, inp.task_name, inp.wp, g, CLEAR_M[inp.task], backend=None))
        if inp.wp is not None and inp.wp.grasp:                  # 11-20 B3: the approach to the grasp (clearance of the arm legs) and the pre-grasp base_move sweep; raise PlanRefused
            from world_model.v2.core import registry as RG
            ap = RG.get("grasp_approach", "default")(inp)     # planners/approach.approach_for
            g.info = dict(g.info, approach=ap.info)
            if inp.wp.pre_base:
                g.info = dict(g.info, pre_base=BR.check_pre(inp.world, inp.wp, None, ap.q_arm(inp.wp.pre_base[0][2]), claw_frac=ap.claw_open))
        _GEO[k] = g
      except PlanRefused as e:
        _GEO[k] = RefusedMemo(str(e), dict(e.info))
        raise
    return _GEO[k]


def plan_for(inp: PlanInputs, a_plan):
    k = (inp.key(), round(float(a_plan), 6))
    if k not in _PLANS:
        _PLANS[k] = ClosedChainPlan(geometry_for(inp), inp, a_plan)
    return _PLANS[k]


def plan_for_episode(ep):
    return plan_for(inputs_from_episode(ep), ep.a_plan)


def phases_for(seg):
    """legacy-shaped phase lists of the planned segments (executor handlers: track / retrace / jretreat)."""
    if seg == "release":
        return [("hold", 0.2), ("weld", False), ("jretreat", "goal"), ("hold", 0.5)]
    return [("track", seg), ("hold", 0.3)]


def backup_phases_for(seg, wp=None):
    """stored backup of a move.  Default plan: stop, retrace to the lift start, let go.  wp (WaypointPlan): the kind named for that move --
    set_down  = the default (retrace this move and all earlier ones in reverse to the start of the first, let go there)
    retrace   = stop, back along this move to its start, hold (claws keep the object)
    hold      = stop, hold
    let_go    = stop, let go in place (weld off, legacy 5 cm retreat)"""
    if wp is not None:
        if seg not in wp.names:
            return None
        j = wp.names.index(seg)
        kind = wp.backups[j]
        if kind == "retrace":
            return [("stop", TY.STOP_T_S), ("retrace", (seg,)), ("hold", 0.6)]
        if kind == "hold":
            return [("stop", TY.STOP_T_S), ("hold", 1.0)]
        if kind == "let_go":
            return [("stop", TY.STOP_T_S), ("hold", 0.3), ("weld", False), ("retreat", RETREAT_M, RETREAT_T), ("hold", 0.6)]
        if kind != "set_down":
            raise ValueError(f"unknown backup kind {kind!r}")
        post_base = bool(wp.base and j >= wp.base[0][0])
        if post_base:                     # 11-13 (F1, USER-approved 11-12): after the base move the object is NOT near counter 1; continue the plan down onto the goal support, let go, retreat from the goal
            return [("stop", TY.STOP_T_S), ("advance", tuple(wp.names[j:])), ("hold", 0.3), ("weld", False), ("jretreat", "goal"), ("hold", 0.6)]
        back = list(wp.names[:j + 1])[::-1]
    else:
        back = {"lift": ["lift"], "carry": ["carry", "lift"], "place": ["place", "carry", "lift"]}.get(seg)
    if back is None:
        return None
    ph = [("stop", TY.STOP_T_S), ("retrace", tuple(back)), ("hold", 0.3), ("weld", False), ("jretreat", "start"), ("hold", 0.6)]
    check_start_retreat(ph, wp)
    return ph


def check_start_retreat(phases, wp):
    """11-13 guard: a retreat to knot 0 ("jretreat"/"retreat" "start") is rejected (ValueError at compile) when the commanded q there is not knot 0, i.e. the last retrace
    before it does not end at the start of the plan's first move (names[0])."""
    if wp is None:
        return
    end = None
    for p in phases:
        if p[0] == "retrace":
            end = p[1][-1]
        elif p[0] in ("jretreat", "retreat") and len(p) > 1 and p[1] == "start" and end != wp.names[0]:
            raise ValueError(f"backup: {p[0]}('start') after a retrace that ends at {end!r}, not knot 0 (start of {wp.names[0]!r}): the commanded q is not the plan's start")
        elif p[0] == "advance":
            end = None


def _duration(phases, plan):
    t = 0.0
    for ph in phases:
        if ph[0] == "track":
            t += plan.pieces[ph[1]].T
        elif ph[0] == "jretreat":
            t += plan.retreat(ph[1])["T"]
        elif ph[0] == "hold":
            t += float(ph[1])
    return t


class ClosedChainPlanner:
    """types.Planner for the contents carry tasks.  plan(ws, task, sim): task = SkillCall(args={"task": ..., "a_plan": ...}) or TaskSpec; sim.episode = a CarryEpisode
    (its model, world and hold pose are used).  Raises PlanRefused for an unreachable goal."""
    name = NAME

    def capabilities(self):                                              # target-state design (core.types.GoalPlanner): planners/closed_chain_goal_planner.py
        from world_model.v2.planners import closed_chain_goal_planner as GP
        return GP.capabilities()

    def plan_goals(self, ws, goals, sim, theta, opts):
        from world_model.v2.planners import closed_chain_goal_planner as GP
        return GP.plan_goals(self, ws, goals, sim, theta, opts)

    def plan_recovery(self, ws, plan, branch, goal, sim, theta, opts):
        from world_model.v2.planners import closed_chain_goal_planner as GP
        return GP.plan_recovery(self, ws, plan, branch, goal, sim, theta, opts)

    def plan(self, ws, task, sim=None, theta=None, a_plan=None, inputs=None):
        ep = getattr(sim, "episode", None) if sim is not None else None
        args = task.args if isinstance(task, SkillCall) else {}
        name = args.get("task") or (task.name if isinstance(task, TaskSpec) else None) or getattr(ep, "task", None)
        if name is None:
            raise ValueError("ClosedChainPlanner: task name missing")
        a = args.get("a_plan", a_plan)
        a = float(a if a is not None else getattr(ep, "a_plan", 0.5))
        inp = inputs if inputs is not None else (inputs_from_episode(ep) if ep is not None else _nominal_inputs(name))
        cc = plan_for(inp, a)
        segs, t = [], 0.0
        if inp.wp is not None and inp.wp.grasp:                          # 11-20 B3: [pre-grasp base_move (mode "approach")] -> grasp (mode "grasp") -> the carry segments
            from world_model.v2.core import registry as RG
            ap = RG.get("grasp_approach", "default")(inp)     # planners/approach.approach_for
            if inp.wp.pre_base:
                sg0 = _pre_base_segment(inp, ap, args.get("cmd_pre"), t)
                segs.append(sg0)
                t = sg0.t1
            sg1 = _grasp_segment(inp, ap, t)
            segs.append(sg1)
            t = sg1.t1
        base = inp.wp.base[0] if (inp.wp is not None and inp.wp.base) else None
        names = list(cc.geo.bounds)
        for ix, sg in enumerate(names + ["release"]):
            if base is not None and ix == base[0]:                     # the base move between arm move base[0]-1 and base[0]
                bseg = _base_segment(inp, cc, names[ix - 1], base, args.get("cmd"), t)
                segs.append(bseg)
                t = bseg.t1
            ph = phases_for(sg)
            dur = _duration(ph, cc)
            if sg == "release":
                meta = dict(phases=ph, backup_phases=None, accel=None, cc=cc)
                x_obj, q_ref = None, None
            else:
                pc = cc.pieces[sg]
                meta = dict(phases=ph, backup_phases=backup_phases_for(sg, inp.wp), accel=cc.accel_record(sg), cc=cc, summary=pc.summary(), piece=pc)
                x_obj = _x_obj(inp, cc, sg, base is not None and ix >= base[0])
                q_ref = _q_ref(pc)
            segs.append(Segment(mode=sg, t0=t, t1=t + dur, q_ref=q_ref, x_obj=x_obj, weld={s: sg != "release" for s in SIDES}, meta=meta))
            t += dur
        return BimanualPlan(segments=segs, planner=NAME,
                            provenance=dict(legacy=False, task=kind_of(name), a_plan=a, geometry=_geo_info(cc.geo), key=inp.key(), summary=cc.summary()),
                            assumptions=assumptions())


def _obj_static(inp):
    """x_obj of a segment before the carry: the object stands on its start support at its start pose (z relative to the support 0, yaw = the start yaw)."""
    w = _plan_point(inp.world)
    yw = float(getattr(w, "obj_yaw", 0.0))
    x = np.array([w.obj_xy[0], w.obj_xy[1], 0.0, np.cos(yw / 2), 0.0, 0.0, np.sin(yw / 2)])
    return lambda t, x=x: x


def _pre_base_segment(inp, ap, cmd, t0):
    """the base_move BEFORE the grasp: Segment mode "approach", weld off, claws open.  Phases (executor, B4): [("jpath", {side: (n,7) q path}, T)] (the arms go from the start pose TUCKED_Q to
    the arms pose; absent for arms="tucked"), then [("base_move", ref)].  ref = dict(route, base_cmd, box).  meta: pre_base_ref, q_arm (the pose held during the drive), accel = base card,
    backup_phases = base_stop (11-16: always on) -> hold, end_pose = the commanded end pose (the planning world's start pose)."""
    route, c0, arms = inp.wp.pre_base[0]
    cmd = _require_cmd(cmd, c0, "pre-grasp base_move")
    be = BR.default_backend()
    box = BX.box_of(cmd)
    ref = dict(route=[[k, float(v)] for k, v in route], base_cmd=cmd, box=BX.as_dict(box))
    q_arm = ap.q_arm(arms)
    phases, t = [], 0.0
    if arms == "pregrasp" and ap.to_pre is not None:
        phases.append(("jpath", {s: ap.to_pre.q[s] for s in SIDES}, ap.to_pre.T))
        t += ap.to_pre.T
    dur_base = BR.route_horizon(route, box)
    phases.append(("base_move", ref))
    pc = ap.to_pre if (arms == "pregrasp" and ap.to_pre is not None) else None
    q_end = {s: (q_arm[s].copy(), np.zeros(7), np.zeros(7)) for s in SIDES}
    q_ref = _q_ref(pc) if pc is not None else None
    t_arm = t

    def qf(tt, pc=pc, q_end=q_end, t_arm=t_arm):
        return _q_ref(pc)(tt) if (pc is not None and tt < t_arm) else q_end
    meta = dict(phases=phases, pre_base_ref=ref, q_arm=q_arm, arms=arms, claw_open=ap.claw_open, standoff_m=ap.standoff_m, accel=dict(source="base_card", base_cmd=cmd), backup_phases=[("base_stop", BASE_STOP_MAX_S), ("hold", 0.5)],
                end_pose=list(BR.route_end(BR.route_start(tuple(be.start_pose(inp.world)), tuple(route)), tuple(route))), cc=None)
    return Segment(mode="approach", t0=t0, t1=t0 + t_arm + dur_base, q_ref=qf, x_obj=_obj_static(inp), weld={s: False for s in SIDES}, gripper={s: ap.claw_open for s in SIDES}, meta=meta)


CLAW_OPEN_FRAC = 1.0      # opening fraction of the claws before the grasp (gripper.set_opening: 1 = fully open)


def _grasp_segment(inp, ap, t0):
    """Segment mode "grasp": the arms go (travel pose ->) pre-grasp pose -> hold pose with the claws open, then the claws close on the tabs and the weld is switched on.  Phases (executor,
    B4): ("jpath", {side: (n,7) q path}, T) per leg (the first only when the arms are not already at the pre-grasp pose), ("claw", frac, T) closing, ("weld", True), ("hold", 0.3).
    No backup (nothing is held yet; a grasp segment never arms the boundary read); meta.q_hold = the hold pose the carry starts from."""
    arms = inp.wp.pre_base[0][2] if inp.wp.pre_base else "tucked"
    phases, legs = [], []
    if not (arms == "pregrasp" and inp.wp.pre_base) and ap.to_pre is not None:
        legs.append(ap.to_pre)
    legs.append(ap.final)
    for pc in legs:
        phases.append(("jpath", {s: pc.q[s] for s in SIDES}, pc.T))
    phases += [("claw", 0.0, CLOSE_T_S), ("weld", True), ("hold", 0.3)]
    T_legs = sum(pc.T for pc in legs)
    fin = {s: (ap.q_hold[s].copy(), np.zeros(7), np.zeros(7)) for s in SIDES}
    bounds = np.cumsum([0.0] + [pc.T for pc in legs])

    def qf(tt, legs=legs, bounds=bounds, fin=fin, T=T_legs):
        if tt >= T:
            return fin
        i = int(np.searchsorted(bounds, tt, side="right") - 1)
        return _q_ref(legs[i])(tt - bounds[i])
    meta = dict(phases=phases, backup_phases=None, accel=None, cc=None, claw_open=ap.claw_open, q_hold=ap.q_hold, q_pre=ap.q_pre, standoff_m=ap.standoff_m, summary={f"leg{i}": pc.summary() for i, pc in enumerate(legs)})
    dur = T_legs + CLOSE_T_S + 0.3
    return Segment(mode="grasp", t0=t0, t1=t0 + dur, q_ref=qf, x_obj=_obj_static(inp), weld={s: False for s in SIDES}, gripper={s: 0.0 for s in SIDES}, meta=meta)


def _base_segment(inp, cc, prev, base, cmd, t0):
    """the Segment of a base move: mode "carry" (no new Mode literal), phases [("base_move", ref)], arms hold the last planned q of the previous move (ASSUMED A4).
    ref = dict(route=[[kind, value], ...], base_cmd, box).  meta: base_ref, accel = dict(source="base_card", base_cmd), backup_phases = [(base_stop, BASE_STOP_MAX_S), (hold, 0.5)] by default (11-16; rows: checks/base_stop.py)."""
    after, route, c0 = base
    cmd = _require_cmd(cmd, c0, "base_move")
    box = BX.box_of(cmd)
    ref = dict(route=[[k, float(v)] for k, v in route], base_cmd=cmd, box=BX.as_dict(box))
    pc = cc.pieces[prev]
    q_end = {s: (pc.q[s][-1].copy(), np.zeros(7), np.zeros(7)) for s in SIDES}
    dur = BR.route_horizon(route, box)
    bk = [("base_stop", BASE_STOP_MAX_S), ("hold", 0.5)]     # 11-16: base_stop recovery always on
    meta = dict(phases=[("base_move", ref)], base_ref=ref, accel=dict(source="base_card", base_cmd=cmd), backup_phases=bk, cc=cc,
                end_pose=cc.geo.info.get("base", {}).get("end_pose"))
    return Segment(mode="carry", t0=t0, t1=t0 + dur, q_ref=lambda t, q=q_end: q, x_obj=None, weld={s: True for s in SIDES}, meta=meta)


def _q_ref(pc):
    def f(t):
        k = int(np.clip(round(t / DT), 0, pc.n))
        return {s: (pc.q[s][k], pc.qd[s][k], pc.qdd[s][k]) for s in SIDES}
    return f


def _x_obj(inp, cc, sg, after_base=False):
    pc = cc.pieces[sg]
    wpt = _plan_point(inp.world)
    x0 = np.array([wpt.obj_xy[0], wpt.obj_xy[1], 0.0])
    yw = float(getattr(wpt, "obj_yaw", 0.0))             # object start yaw (geometry prior; 0 = nominal: identity quaternion as before)
    if not after_base:
        q_start = np.array([np.cos(yw / 2), 0.0, 0.0, np.sin(yw / 2)])
        def f(t):
            k = int(np.clip(round(t / DT), 0, pc.n))
            return np.r_[x0 + pc.p[k], q_start]                # z relative to the support start; orientation fixed (level), yaw = the start yaw
        return f
    b = cc.geo.info["base"]                                   # after the base move: base-frame position -> world through the nominal end pose (pose of the rotation centre)
    c0, ce = np.array(b["start_pose"][:2]), np.array(b["end_pose"][:2])
    dl = b["end_pose"][2] - b["start_pose"][2]
    R = BR.rot(dl)
    qz = np.array([np.cos((dl + yw) / 2), 0.0, 0.0, np.sin((dl + yw) / 2)])

    def g(t):
        k = int(np.clip(round(t / DT), 0, pc.n))
        p = x0 + pc.p[k]
        return np.r_[np.r_[ce + R @ (p[:2] - c0), p[2]], qz]
    return g


def _geo_info(g):
    return {k: v for k, v in g.info.items() if k != "screen"} | dict(screen=g.info.get("screen"))


def assumptions():
    A = lambda v, src: dict(tag="ASSUMED", value=v, src=src)
    return dict(
        CLEAR_M=A(CLEAR_M, "object underside clearance over the highest support it passes over; implied by the user-confirmed 11-02 plans (tray 5 cm, box 3 cm over the shelf)"),
        GOAL_DXY=A(TK.GOAL_DXY, "goal xy of obj_ref relative to its start (user-confirmed 11-02; stack/tasks.py is the one copy)"),
        LAT_CLEAR=A(LAT_CLEAR, "lateral bloat of the object in the shelf collision test [m]"),
        DY_GRID=A([float(DY_GRID[0]), float(DY_GRID[-1]), 0.005], "lateral lift offset search grid [m] (min, max, step)"),
        MARGIN_WANT=A(MARGIN_WANT, "= carry.PATH_MARGIN_MIN [rad]"), M_GOOD=A(M_GOOD, "margin above which the DP prefers smoothness [rad]"),
        DS=A(DS, "path sample spacing [m]"), PSI_STEP_DEG=A(PSI_STEP_DEG, "arm angle grid step"), DQ_MAX=A(DQ_MAX, "joint continuity bound between samples [rad]"),
        object_acc=A("per-axis |a_i| <= a_plan", "the box the static rows are certified on; a_plan = admitted acceleration (envelope.A_NOM 0.5 ASSUMED, or a*)"),
        a_backup=A("carry.A_BACKUP", "ASSUMED 0.25 m/s^2"), retreat=A(dict(m=RETREAT_M, T=RETREAT_T), "legacy release retreat, smoothstep"),
        joint_speed=dict(tag="MEASURED-spec", value=list(C.MANUAL["joint_speed_deg_s"]), src="NERO datasheet, config.MANUAL (deg/s)"),
        joint_accel=A(QDD_MAX, "joint acceleration limit of the 14 arm joints in TOPP-RA [rad/s^2] (USER 11-17; config.py has none;)"),
        ramp_t_s=A(RAMP_T_S, "box-filter width of the TOPP-RA path acceleration = jerk-limited ramp at piece ends and the accel->decel flip [s] (USER 11-17)"),
        kinematics=dict(tag="MODEL", src="SRS constants read from the compiled MJCF; every chosen q FK-validated (MuJoCo)"),
        base_route=A(dict(MAX_SEGMENTS=BR.MAX_SEGMENTS, MAX_LINE_M=BR.MAX_LINE_M, MAX_TURN_DEG=BR.MAX_TURN_DEG, STEP_M=BR.STEP_M, STEP_DEG=BR.STEP_DEG, GAP_S=BR.GAP_S,
                         cmd_default=None),
                     "table-behind base_move ranges, sweep sampling (A7), rest gap, no default command (the caller passes it; design section 8); the tracking margin is MEASURED per key and reported in info (tracking_margin_m / _tag / _src of geo.info['base'] and ['pre_base'])"))


# ----------------------------------------------------------------------------------------------------------------------- static-admission hooks
def static_path(task, wp=None, world=None):
    """(offs {key: object offset}, per_seg {seg: [keys]}, cap) for carry_cert.static_cell: the planned path samples (N_STATIC per move, evenly in path
    parameter, both ends) with the planned joint configurations of both arms.  cap = capture_nyu 'pot' dict with q / tcp replaced (same layout as thresholds.capture_path)."""
    from world_model.v2.backends.carry import envelope as E
    inp = _nominal_inputs(task, wp) if world is None else inputs_for_world(task, world, wp)
    g = geometry_for(inp)
    caps = json.loads(E.CAP_FILE.read_text())["pot"]
    offs, per_seg, q, tcp = {}, {}, {}, {}
    prev_key = None
    k = 0
    for sg in g.bounds:
        i0, i1 = g.bounds[sg]
        idx = np.unique(np.round(np.linspace(i0, i1, N_STATIC + 1)).astype(int))
        keys = []
        for i in idx:
            if i == i0 and prev_key is not None:
                keys.append(prev_key)                                                # shared boundary sample
                continue
            key = f"p{k}"
            k += 1
            offs[key] = g.offs[i].copy()
            for s in SIDES:
                q.setdefault(key, {})[s] = g.q[s][i].tolist()
                tcp.setdefault(key, {})[s] = _tcp_pose(inp.T0[s], g.offs[i])[:3, 3].tolist()
            keys.append(key)
        per_seg[sg] = keys
        prev_key = keys[-1]
    return offs, per_seg, dict(caps, q=q, tcp=tcp, planner=NAME)


N_STATIC = 6                                    # path samples per move for the static rows (same count as carry_cert.N_PER_MOVE)


def goal_offset(task, wp=None, world=None):
    """total object offset S -> G of the planned path [m] (3,)."""
    return geometry_for(_nominal_inputs(task, wp) if world is None else inputs_for_world(task, world, wp)).offs[-1].copy()


def accel_records(task, a, wp=None, world=None):
    """per move: the planned object acceleration record for plan acceleration a (carry_cert.cell_accel analogue)."""
    inp = _nominal_inputs(task, wp) if world is None else inputs_for_world(task, world, wp)
    cc = plan_for(inp, a)
    return {sg: cc.accel_record(sg) for sg in cc.geo.bounds}


def main(argv=None):
    """python -m world_model.v2.planners.closed_chain --tasks box,tray6 [--a 0.5]: plan (fills the on-disk cache) and print the per-segment numbers."""
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="box,tray6")
    ap.add_argument("--a", type=float, default=0.5)
    a = ap.parse_args(argv)
    for task in a.tasks.split(","):
        inp = _nominal_inputs(task)
        try:
            cc = plan_for(inp, a.a)
        except PlanRefused as e:
            print(task, "REFUSED:", e, e.info.get("reason"), flush=True)
            continue
        g = cc.geo
        print(f"{task}: dy {g.info['dy']:+.3f} m, z_c {g.info['z_c']:.3f} m, goal xy {g.info['goal_xy']}, samples {g.info['n_samples']}, "
              f"margin min {g.info['margin_min']}", flush=True)
        print(json.dumps(cc.summary(), default=float), flush=True)


if __name__ == "__main__":
    main()
