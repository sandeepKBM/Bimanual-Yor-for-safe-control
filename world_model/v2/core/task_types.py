"""core/task_types.py -- the types of the task table (stack/tasks.py): Rect, Disc, Lim (a Bound with the old comparator), ub / lb and
TaskDef.  Pure data; the checkers read these types, the table of tasks stays with the tasks.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from world_model.v2.core.types import Bound

INF = math.inf


@dataclass(frozen=True)
class Rect:
    lx: float
    ly: float


@dataclass(frozen=True)
class Disc:
    r: float


@dataclass(frozen=True)
class Lim(Bound):
    """a Bound with the old code's comparator: strict=True -> inside iff lo < v < hi (the bound itself is OUTSIDE)."""
    strict: bool = False


def ub(x, tag, src, unit="", strict=False):
    """upper limit: inside iff v <= x (v < x when strict)."""
    return Lim(-INF, float(x), tag, src, unit, strict)


def lb(x, tag, src, unit="", strict=False):
    """lower limit: inside iff v >= x (v > x when strict)."""
    return Lim(float(x), INF, tag, src, unit, strict)


@dataclass(frozen=True)
class TaskDef:
    name: str
    kind: str                              # "tray" | "box" | "pot" | "pan" | "coffee_tray"  (replaces plan_key / closed_chain.kind_of)
    backend: str                           # sim backend: "carry" | "pan" | "embodichain"
    world_ref: str = ""                    # "module:Class" of the carry world (lazy import via build_world)
    world_kw: tuple = ()                   # ((field, value), ...) passed to the world class (box_behind: shelf=False)
    n_cups: int = 0                        # tray: number of mugs (visible, ASSUMED)
    spec_ref: str = ""                     # "module:callable" building the ObjectSpec (contents set) -- see checks/admit.spec_for
    start_support: str = ""
    goal_support: str = ""
    goal_dxy: tuple | None = None          # goal xy relative to the start xy [m]
    goal_frame: str = "world"              # "world": goal = world.obj_xy + goal_dxy;  "start": state reader gives xy relative to the start
    goal_terms: tuple = ()                 # ((quantity, Bound), ...) evaluated by goal.check_goal
    shape: Rect | Disc | None = None       # support footprint of the object (contact shape on the goal support); carry tasks only
    geom_tags: tuple = ()                  # ((fact, tag, src), ...) for shape / empty_mass / empty_com (AGENTS.md bounds rule)
    empty_mass: float | None = None        # kg; None = resolved from the scene (pot): see empty_props
    empty_com: tuple | None = None         # object frame [m]
    prior: Bound | None = None             # contents prior (ONE copy); unit in prior.unit
    variant_priors: tuple = ()             # ((variant, Bound), ...): scene variants of the same task with their own prior (coffee tray0: "known" | "unknown"); prior = the default
    rows: tuple = ()                       # admission row names applicable to this task
    U: tuple = ()                          # ((quantity, Bound), ...) evaluated on StepState.worst, in monitor order
    R: tuple = ()                          # ((quantity, Bound), ...) evaluated on StepState.now
    R_v2: tuple = ()                       # pan only: the R_V2 table (no rim / yaw; adds stable_margin_m, reach); R above is R_V1
    r_includes_U: bool = True              # R also fails when the episode entered U (carry.in_R does, pan Episode.in_R does not)
    reader: tuple = ()                     # ((name, Bound), ...) thresholds a state reader needs (adapters read them from here)
    moves: tuple = ()                      # scripted (legacy carry.PLANS) moves: ((segment, (dx, dy, dz)), ...)
    segments: tuple = ()                   # pan: segment names in order
    base: str = ""                         # "" = fixed base (every task before 11-09); "swerve" = the base drives (nero/base: swerve wheels, two-table scene)
    lift_extra_m: float | None = None      # extra lift [m] the task's plans carry the object at, on top of the planner's lift zc (mock oracle plan; the loaded end-error drive); None = the mock default ORACLE_LIFT_EXTRA_M for the oracle, none for the drive
    insert_m: float = 0.0                  # > 0: the default plan has an "s1_insert" move of this length [m] along the base-frame +x between lift and place (box_bookcase)
    routes: tuple = ()                     # base routes as data: ((name, ((kind, arg), ...)), ...); kind "line" [m] or "turn" [deg]
    obj: str = ""                          # object name in the scene
    note: str = ""
    phenomena: tuple = ()                  # PHI(task): the checker's own list of hidden-contents phenomena that must be measured or on an approved fallback (ids of skills/catalog.PHENOMENA)
    # target-state design: ordered planner list
    planners: tuple = ()                   # names in core/registry.PLANNERS, tried in order by planners/select.plan_with (USER 2026-12-06: per task here; a run config may override; the VLM never names one)
    # step 3.2 fields (the task-name tuples of the library become fields; envs/<task>/task.yaml sets them)
    grasp: bool = False                    # the plan STARTS with the grasp step (the crate stands on its start support, the claws open); False = starts welded
    fixed_of: str | None = None            # a base task: the fixed-base task with the same object and hidden parameters (None = this task is itself fixed-base)
    seed_id: int | None = None             # integer that seeds this task's world draws (carry_cert.cell_seed, probe seeds); None = no seeded draws
    sets: tuple = ()                       # named task sets this task belongs to ("proposer", "contents", "rule1", "grasp_search"; any string; core.tasks.in_set / task_set)

    # step 3.4 fields
    prompt: tuple = ()                     # proposer prompt wording as data: ((key, value), ...); keys object_name, grasp, instruction, goal_text, support_aliases, base_block (core/task_load.py; read by proposer/prompt.py)

    # step 3.3 fields
    scene: tuple = ()                      # the environment as data (YAML `scene:`): (("supports", (<support mapping as pairs>, ...)), ("draws", ((name, Bound), ...)), ("groups", ((group, (name, ...)), ...))); core/worlds/base_scene.py reads it

    # step 3.6 fields
    truth_classes: tuple = ()              # Run 3 scoring classes as data: (("default_ok", (world, ...)), ("base_move", (world, ...)), ("tag", t), ("src", s)); () = none measured (core/task_load.py)
    mock: tuple = ()                       # mock proposer data: (("fixture_dir", "<path under world_model/v2>"), ("oracle_premove", (("tag", t), ("src", s), ("table", ((world, (dx, dy, dyaw)), ...)))))

    def truth_class_sets(self):
        """(default_ok, base_move) as frozensets of world indices, or None when the task has no truth classes."""
        if not self.truth_classes:
            return None
        d = dict(self.truth_classes)
        return frozenset(d["default_ok"]), frozenset(d["base_move"])

    def mock_fixture_dir(self):
        """the fixture folder named by the YAML (relative to world_model/v2), or None = the default proposer/fixtures/geo_boxes_<task>."""
        return dict(self.mock).get("fixture_dir")

    def oracle_premove(self):
        """{world: (dx m, dy m, dyaw deg)} pre-grasp base offsets of the mock oracle; {} = none."""
        t = dict(dict(self.mock).get("oracle_premove") or ())
        return {int(w): tuple(v) for w, v in t.get("table", ())}

    def U_dict(self):
        return dict(self.U)

    def R_dict(self):
        return dict(self.R)

    def reader_dict(self):
        return dict(self.reader)

    def R_table(self, version="v1"):
        if version == "v1":
            return self.R
        if version == "v2" and self.R_v2:
            return self.R_v2
        raise ValueError(f"{self.name}: no R version {version!r}")

    def goal_end_dxy(self):
        """sum of the scripted moves in xy (must equal goal_dxy for the carry tasks)."""
        return (sum(d[0] for _, d in self.moves), sum(d[1] for _, d in self.moves))
