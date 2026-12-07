"""core/types.py -- the shared interfaces of the skills + planner stack (USER-approved plan 2026-11-03,
/common/home/ss5772/.claude/plans/zesty-skipping-swing.md).  SIMULATION ONLY.

Layers (top -> bottom):  Proposer -> Planner -> Skills -> Checkers -> Executor/Tracker -> WorldState <- Producers -> Universe -> MuJoCo.
Every module talks to its neighbours ONLY through the types below.  The world state is house/ocs WorldState (re-exported here): each field
carries its Source, so "the planner never read sim truth" is checkable (WorldState.assert_honest).

Bounds rule (AGENTS.md): every number a checker/planner/certificate uses is tagged MEASURED / MODEL / ASSUMED (`Bound`).
Guarantee rule: every admission names its type: proof | sampled | refuted (`Verdict.guarantee`).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Literal, Protocol, Sequence, runtime_checkable

import numpy as np

from world_model.v2.core.object_state import (Belief, Kind, ObjectState, Producer, RobotState, Source,  # noqa: F401  (re-export)
                                            WorldState)

Tag = Literal["MEASURED", "MODEL", "ASSUMED"]
Guarantee = Literal["proof", "sampled", "refuted", "missing"]
SIDES = ("left", "right")

# One source for the stop time of a backup's ("stop", T) phase.  Lives in stack/types.py because both planners (closed_chain, scripted), Rule 1 / Rule 4 and the
# ASSUMED-value sweep import this module and it imports no nero code.  Read AT CALL TIME as `TY.STOP_T_S` (never a default argument / import-time copy) so a patch takes effect.
STOP_T_S = 0.3  # ASSUMED: duration of a backup's stop phase (Hermite stop, constant deceleration v / T)

DT = 0.005      # control period [s] of the carry stack (= nero/contents/carry.DT, the planners' sample period)


@dataclass
class Reading:
    """what a probe skill reports (stack/probing.ProbeSkill.run): the theta fields it bounds and how."""
    skill: str
    fields: dict                  # {theta field: (lo, hi)}; one-sided: (lo, inf) or (-inf, hi)
    output: str = "interval"      # one of stack/probing.OUTPUTS
    detail: dict = field(default_factory=dict)


class PlanRefused(RuntimeError):
    """the goal is not reachable under the planner's checks; .info says where.  Raised by the planners and by the rows that rebuild a plan's inputs."""

    def __init__(self, msg, **info):
        super().__init__(msg)
        self.info = info


# ----------------------------------------------------------------------------------------------------------------------- bounds / worlds
@dataclass(frozen=True)
class Bound:
    """one labelled interval.  `src` = file + n + statistic (MEASURED), formula/function (MODEL) or who chose it (ASSUMED)."""
    lo: float
    hi: float
    tag: Tag
    src: str = ""
    unit: str = ""


@dataclass(frozen=True)
class ThetaBox:
    """the prior parameter box of a universe: name -> Bound.  Worlds are points in it; certificates are stated on it."""
    fields: dict[str, Bound]

    def assumptions(self) -> dict:
        return {k: dict(lo=b.lo, hi=b.hi, tag=b.tag, src=b.src, unit=b.unit) for k, b in self.fields.items()}


@dataclass(frozen=True)
class WorldSpec:
    """one world = one point of a universe's ThetaBox + the seed of everything random in it.  (universe, world_id, seed) is the key
    that makes two methods' results comparable (AGENTS.md rule 8: same world set)."""
    universe: str
    world_id: str                 # stable, e.g. "box/cell(3.5,4.0)/i0" or a pan tag
    theta: dict                   # universe-native parameters (JSON-able)
    seed: int
    native: Any = None            # the universe's own world object (TrayWorld / BoxWorld / pan dict / DemoCParams / ...), not serialized


@dataclass
class Sim:
    """a built world: MuJoCo model + data + named handles the universe exposes (body/site/equality ids, actuator ids)."""
    m: Any
    d: Any
    world: WorldSpec
    handles: dict = field(default_factory=dict)
    episode: Any = None           # legacy episode object (CarryEpisode / pan Episode) while the migration is in progress


@dataclass(frozen=True)
class TaskSpec:
    """what to achieve, never how: object, goal region, constraints.  Goals are poses/regions in the world frame."""
    name: str                                  # e.g. "carry", "serve", "turnover"
    obj: str                                   # object id in WorldState
    goal: dict                                 # e.g. {"pose": [x,y,z,qw,qx,qy,qz], "tol_m": 0.03} or {"region": ...}
    limits: dict = field(default_factory=dict) # name -> Bound (tilt, speed, torque, ...)


@dataclass(frozen=True)
class GraspSpec:
    """how the object is grasped (a request, no physics): which arm side takes it, the gripper roll about the approach axis, the pitch.
    side "same" = the arm on the object's side, "swap" = the other arm; roll_deg None = the planner picks ("auto"), else 0 or 180; pitch_deg in degrees."""
    side: str = "same"
    roll_deg: float | None = None
    pitch_deg: float = 0.0

    def __post_init__(self):
        if self.side not in ("same", "swap"):
            raise ValueError(f"GraspSpec.side {self.side!r} not in ('same', 'swap')")
        if self.roll_deg not in (None, 0, 180):
            raise ValueError(f"GraspSpec.roll_deg {self.roll_deg!r} not in (None, 0, 180)")

    def is_default(self) -> bool:
        return self == GraspSpec()

    def key(self) -> str:
        """"default" for the default spec, else side:roll:pitch, e.g. "swap:auto:0", "same:180:-10"."""
        if self.is_default():
            return "default"
        roll = "auto" if self.roll_deg is None else f"{self.roll_deg:g}"
        return f"{self.side}:{roll}:{self.pitch_deg:g}"


# ----------------------------------------------------------------------------------------------------------------------- plans
Mode = Literal["approach", "pregrasp", "grasp", "lift", "carry", "place", "release", "retreat", "probe", "observe", "backup", "hold"]


@dataclass
class Segment:
    """one mode of a plan.  q_ref(t) -> {side: (q, qd, qdd)} for t in [t0, t1] (seconds from the segment start);
    x_obj(t) -> object pose (7,) for carry-type modes; tau_ff(t) optional feedforward; weld = which sides are welded during it."""
    mode: Mode
    t0: float
    t1: float
    q_ref: Callable[[float], dict] | None = None
    x_obj: Callable[[float], np.ndarray] | None = None
    tau_ff: Callable[[float], dict] | None = None
    weld: dict = field(default_factory=lambda: {s: False for s in SIDES})
    gripper: dict = field(default_factory=dict)           # side -> opening fraction target (gripper.py convention)
    meta: dict = field(default_factory=dict)               # planner-specific (legacy phases list, IK errors, margins)


@dataclass
class BimanualPlan:
    segments: list[Segment]
    planner: str                                           # registry name
    provenance: dict = field(default_factory=dict)         # planner params, proposer model + reasoning level, seeds
    assumptions: dict = field(default_factory=dict)        # name -> Bound-like dict (labelled)


@dataclass
class Verdict:
    """a checker's answer on a plan."""
    checker: str
    admit: bool
    guarantee: Guarantee
    margins: dict = field(default_factory=dict)            # name -> float (>0 = inside)
    assumptions: dict = field(default_factory=dict)
    why: str = ""


@dataclass
class SkillCall:
    """one node of a task graph (what a proposer emits): skill name + goal-level arguments.  No waypoints."""
    skill: str
    args: dict = field(default_factory=dict)
    sides: tuple = SIDES


# ----------------------------------------------------------------------------------------------------------------------- protocols
@runtime_checkable
class Universe(Protocol):
    name: str

    def theta_box(self, task: str | None = None) -> ThetaBox: ...      # per-task box when a universe holds several tasks (contents)
    def worlds(self, set_name: str, n: int | None = None, seed: int = 0) -> list[WorldSpec]: ...
    def build(self, world: WorldSpec) -> Sim: ...
    def tasks(self, world: WorldSpec) -> list[TaskSpec]: ...
    def producers(self, mode: str = "truth") -> list[Producer]: ...
    def success(self, sim: Sim, task: TaskSpec) -> dict: ...          # {"ok": bool, ...metrics}
    def assumptions(self) -> dict: ...


@runtime_checkable
class Skill(Protocol):
    name: str

    def pre(self, ws: WorldState, call: SkillCall) -> tuple[bool, str]: ...
    def plan(self, ws: WorldState, call: SkillCall, planner: "Planner", sim: Sim) -> BimanualPlan: ...
    def post(self, ws: WorldState, call: SkillCall) -> tuple[bool, str]: ...


@runtime_checkable
class Planner(Protocol):
    name: str

    def plan(self, ws: WorldState, task: TaskSpec | SkillCall, sim: Sim, theta: ThetaBox | None = None) -> BimanualPlan: ...


@runtime_checkable
class Checker(Protocol):
    name: str

    def check(self, plan: BimanualPlan, ws: WorldState, sim: Sim, theta: ThetaBox | None = None) -> Verdict: ...


@runtime_checkable
class Executor(Protocol):
    def run(self, plan: BimanualPlan, sim: Sim, monitors: Sequence[Any] = ()) -> dict: ...   # -> record (segments, viol, truth_end, ...)


# ----------------------------------------------------------------------------------------------------------------- target-state contract
# Design: docs/design/vlm_target_states_2026-12-06.md §3-7.  CONTRACT_VERSION is bumped by the owner only; work packages never edit
# this section (they stop and report when they need a change).  User answers 2026-12-06 that this contract encodes:
#   - the VLM picks only among candidate ids the grounding tools return ("IDs only"); it writes no numbers.  Every number in a
#     GoalSpec comes from a tool answer (with its guarantee and tags), a planner, admission or a probe;
#   - the planner list is per task, in its YAML (`planners:`), a run config may override it; the VLM never names a planner;
#   - a query batch holds at most MAX_QUERIES_PER_BATCH queries and costs one planning request;
#   - recoveries are targets the VLM writes; the planner's plan_recovery makes the motion (no recovery motion templates).
# CONTRACT_VERSION 2 (owner, 2026-12-07):
#   - grasp: USER 2026-12-07 "could these tilts and those stuff be calculated from target instead of these choices delete them completely
#     if not to delete explain why".  The grasp is computed by the planner from the `holding` target and the rest of the path; the VLM no
#     longer chooses it.  Target.grasp and GoalSpec.grasp_mode are removed (and the `grasp_modes` query with them);
#   - placement numbers approved, USER 2026-12-07 "Approve": PLACEMENT_SHIFT_FRAC = 0.5, PLACEMENT_REGION_HALF_M = 0.01 (backends/grounder.py);
#   - FORWARD_KINDS = the kinds a step may name; hold_still and back_to are recovery / fallback targets only.
CONTRACT_VERSION = 2
MAX_QUERIES_PER_BATCH = 6     # USER 2026-12-06 ("6 queries per batch")

TargetKind = Literal["holding", "on", "in", "base_at", "base_facing", "observed", "released", "hold_still", "back_to"]
TARGET_KINDS: tuple = ("holding", "on", "in", "base_at", "base_facing", "observed", "released", "hold_still", "back_to")
KEEP_CONSTRAINTS: tuple = ("level",)
FORWARD_KINDS: tuple = ("holding", "on", "in", "base_at", "base_facing", "observed", "released")   # target kinds a step may name
RECOVERY_KINDS: tuple = ("on", "in", "hold_still", "back_to")   # target kinds a recovery may name


@dataclass(frozen=True)
class Target:
    """one target state as the validated reply states it (design §3).  Every field is an id: a role name ('carried', 'goal_support')
    or an id a tool returned (support, region, viewpoint, step).  No numbers."""
    kind: TargetKind
    obj: str | None = None          # holding / on / in / released / observed(entity) : role or entity id
    support: str | None = None      # on: support role or id;  in: compartment id
    region: str | None = None       # on / in / base_at: a region id from a `placements` / `regions` answer
    entity: str | None = None       # base_facing / observed
    view: str | None = None         # observed: a viewpoint id from a `viewpoints` answer
    step: str | None = None         # back_to: the step id whose start state to return to
    keep: tuple = ()                # path constraints, subset of KEEP_CONSTRAINTS

    def __post_init__(self):
        if self.kind not in TARGET_KINDS:
            raise ValueError(f"target kind {self.kind!r} not in {TARGET_KINDS}")
        bad = [k for k in self.keep if k not in KEEP_CONSTRAINTS]
        if bad:
            raise ValueError(f"keep {bad} not in {KEEP_CONSTRAINTS}")


@dataclass(frozen=True)
class PoseRegion:
    """a pose set on the MEASURED set world (never the truth world): position box + yaw interval in `frame`.
    For an object goal: the object centre region; for a base region: base x, y and yaw (z unused)."""
    frame: str                      # "world"
    lo: tuple                       # (x, y, z)
    hi: tuple                       # (x, y, z)
    yaw: tuple = (0.0, 0.0)         # (lo, hi) rad

    def contains(self, p, yaw: float | None = None, tol: float = 0.0) -> bool:
        ok = all(self.lo[i] - tol <= float(p[i]) <= self.hi[i] + tol for i in range(len(p)))
        return ok and (yaw is None or self.yaw[0] - tol <= yaw <= self.yaw[1] + tol)


@dataclass(frozen=True)
class GoalSpec:
    """one grounded target (design §4 `resolve(target, world_set)`).  `provenance` holds the query, its answer, the guarantee type
    and the tag (MEASURED / MODEL / ASSUMED / USER <date>) of every number used.  An empty region is never a GoalSpec: the grounder
    raises PlanRefused with the reason instead (grounding is a check)."""
    target: Target
    obj_region: PoseRegion | None = None    # holding: the hold pose region of the object (None = where it stands); on/in: goal region
    support_id: str | None = None           # resolved support / compartment entity id
    support_top: float | None = None        # its surface height on the measured set [m]
    base_region: PoseRegion | None = None   # None = the planner chooses the base
    viewpoint: dict | None = None           # observed: {"base": PoseRegion, "lift": float, "camera": str}
    keep: tuple = ()
    guarantee: Guarantee = "missing"
    provenance: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Capabilities:
    """what a planner plans (design §5).  `covers` is the router's first test; a planner that does not cover a goal is skipped with
    the returned reason (recorded), never silently substituted."""
    planner: str
    targets: frozenset              # target kinds it plans as forward steps
    recovery_targets: frozenset     # target kinds it plans from a branch point (plan_recovery)
    keep: frozenset                 # path constraints it honours
    base: Literal["fixed", "held_per_segment", "free"]

    def covers(self, goals: Sequence[GoalSpec], recovery: bool = False) -> tuple[bool, str]:
        kinds = self.recovery_targets if recovery else self.targets
        for g in goals:
            if g.target.kind not in kinds:
                return False, f"{self.planner}: target kind {g.target.kind!r} not planned ({'recovery' if recovery else 'step'})"
            miss = [k for k in g.keep if k not in self.keep]
            if miss:
                return False, f"{self.planner}: constraint {miss} not honoured"
            if g.base_region is not None and self.base == "fixed":
                return False, f"{self.planner}: base_at given but the planner keeps the base fixed"
        return True, ""


@dataclass(frozen=True)
class BranchPoint:
    """a point on a planned path where a recovery must be admitted before motion (Rule 1).  `key` indexes PathData's grid."""
    seg: int
    key: int
    t: float


@dataclass
class PathData:
    """the planner-independent timed path of one segment, on a uniform grid of `dt` (design §5).  The checkers (static rows, Rule 1,
    planned-path rows) read only this.  Arrays have N rows; q holds 14 arm joints (left 7, right 7)."""
    dt: float
    t: np.ndarray                   # (N,) seconds from the segment start
    s: np.ndarray                   # (N,) path parameter in [0, 1]
    base: np.ndarray                # (N, 3) x, y, yaw
    lift: np.ndarray                # (N,)
    q: np.ndarray                   # (N, 14)
    obj_pose: np.ndarray            # (N, 7) x y z qw qx qy qz
    obj_vel: np.ndarray             # (N, 6) linear, angular
    limits: dict                    # planned limits used to time it, each a Bound-like dict with its tag
    branch_keys: tuple = ()         # grid indices of branch points
    stop_end_keys: tuple = ()       # grid indices where a stop from the matching branch key ends
    plan_key: str = ""              # hash of the plan inputs + solution bytes

    def validate(self) -> None:
        n = len(self.t)
        shapes = {"s": (n,), "base": (n, 3), "lift": (n,), "q": (n, 14), "obj_pose": (n, 7), "obj_vel": (n, 6)}
        for k, sh in shapes.items():
            if np.shape(getattr(self, k)) != sh:
                raise ValueError(f"PathData.{k} has shape {np.shape(getattr(self, k))}, expected {sh}")
        if n and not np.allclose(np.diff(self.t), self.dt, atol=1e-9):
            raise ValueError("PathData.t is not a uniform grid of dt")
        if len(self.branch_keys) != len(self.stop_end_keys):
            raise ValueError("branch_keys and stop_end_keys differ in length")
        for k in (*self.branch_keys, *self.stop_end_keys):
            if not 0 <= k < n:
                raise ValueError(f"key {k} outside the grid (N={n})")
        if not self.plan_key:
            raise ValueError("PathData.plan_key is empty")


@runtime_checkable
class GoalPlanner(Protocol):
    """the planner interface of the target-state design (§5).  plan_goals plans forward steps; plan_recovery plans from a branch point
    of an existing plan to a recovery goal.  Each emitted Segment carries its PathData in segment.meta["path"].  A refusal is a
    PlanRefused with its reason; never a fallback."""
    name: str

    def capabilities(self) -> Capabilities: ...

    def plan_goals(self, ws: WorldState, goals: Sequence[GoalSpec], sim: Sim, theta: ThetaBox | None, opts: dict) -> BimanualPlan: ...

    def plan_recovery(self, ws: WorldState, plan: BimanualPlan, branch: BranchPoint, goal: GoalSpec, sim: Sim,
                      theta: ThetaBox | None, opts: dict) -> BimanualPlan: ...
