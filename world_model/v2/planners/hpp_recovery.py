"""planners/hpp_recovery.py -- recovery motions of an HPP carry plan (hpp_recovery_plan_2026-11-30 build step 3, scope change USER 2026-12-06:
"the recovery is what the VLM decides, no more motion skill template movements").  SIMULATION ONLY.

HppPlan holds the timed carry parts P1, P2, P3 (planners/hpp_plan.TimedPart, spline kept) and answers one question:

    plan_recovery(branch_state, goal) -> RecoveryPath

branch_state = where the path-clock stop ended (part, s: the part's own path parameter in [0, 1]); goal = a target (a support id and an optional place region).
Following the planned spline BACK to the start support, or FORWARD to the goal support, is how a target ON the path is reached: each piece is
hpp_plan.retime_slice of the part's own spline, rest to rest, so the reference stays on the planned curve.  Any other target raises
PlanRefused("not covered", reason="hpp_recovery_not_covered"); no new HPP solve here.

The goal is a small placeholder (`RecoveryGoal`); the owner replaces it with core GoalSpec.  Phases are plain JSON: ("wb_recover", goal.to_json()) is the one
executor phase that stops on the path clock and follows the returned path (executor/executor.py).

Numbers: nothing new is chosen here.  The acceleration of a recovery motion (`a_recovery`) is passed by the caller (carry.A_BACKUP, ASSUMED there), the
crate-axis limit is a_recovery / sqrt 2 (MODEL: a per-axis world-frame bound gives at most sqrt 2 times it in a robot-frame axis; as hpp_wb_smoke).
"""
from __future__ import annotations

import dataclasses
import hashlib
import json

import numpy as np

from world_model.v2.core import base_box as BX
from world_model.v2.core.types import PlanRefused
from world_model.v2.planners import hpp_plan as HP

MOTION_KEY_S = 0.05      # USER 2026-12-06 (approved in session): spacing of the Rule 1 motion keys [s of planned time] (backends/rule1_hpp reads it from the path data of runs/recovery_truth)
BOUNDARY_HOLD_S = 0.4    # USER 2026-12-06 (approved in session): the hold that ends the lift and carry parts when the boundary read is armed (segments(boundary_hold=True))
FF_RAMP_S = 0.3          # USER 2026-12-06 (approved in session): the payload feedforward ramp after a valid read (not used by this module)
S_EDGE = 1e-6            # MODEL: a path parameter this close to a part end counts as AT the end (no piece for a zero-length slice)
PART_OF_SKILL = dict(lift="P1", place="P3")        # a step's HPP carry part: lift -> P1, place -> P3, every other motion step (move, base_move) -> P2 (MODEL: the HPP parts are lift / carry / place)


def part_of_step(st):
    """the HPP carry part (P1 / P2 / P3) of a compiled step dict (skill, phase), or None for a step of the grasp phase (pre-grasp base move, grasp: the free parts hold nothing, no HPP recovery)."""
    if st.get("phase") in ("pre_grasp", "grasp") or st["skill"] in ("grasp",):
        return None
    return PART_OF_SKILL.get(st["skill"], "P2")


def recovery_conflicts(steps):
    """the carry parts whose steps name different recovery skills (an HPP plan stores ONE backup per part; the one rule of runs/carry/hpp_carry.recovery_backups and of the compile checks).
    steps = compiled step dicts (index, skill, backup, phase).  -> [dict(part, steps=[(index, skill, backup), ...], backups=[distinct recovery skills in step order])] in part order; [] = no conflict."""
    per = {}
    for st in steps:
        part = part_of_step(st)
        if part is not None:
            per.setdefault(part, []).append((st.get("index"), st["skill"], st["backup"]))
    out = []
    for part in sorted(per):
        backups = list(dict.fromkeys(b for _, _, b in per[part]))
        if len(backups) > 1:
            out.append(dict(part=part, steps=per[part], backups=backups))
    return out


STOP_ONLY_SKILLS = ("hold", "let_go")              # recovery skills that are the path-clock stop alone (then hold, or release in place): no RecoveryGoal, no recovery piece


def skill_goal(skill, part, start_support, goal_support):
    """the RecoveryGoal of a proposer recovery skill (proposer/schema.RECOVERY_SKILLS) stored on carry part `part`: retrace -> the start support; set_down -> the start
    support from P1 / P2, the goal support from P3; hold / let_go -> None (STOP_ONLY_SKILLS: the stop on the path clock, no piece).  The rule of
    runs/carry/hpp_carry.recovery_backups (tests/fast/test_rule1_hpp.py checks that they agree).  Any other skill raises PlanRefused(reason="hpp_recovery_not_covered")."""
    if skill in STOP_ONLY_SKILLS:
        return None
    if skill == "retrace":
        return RecoveryGoal(str(start_support))
    if skill == "set_down":
        return RecoveryGoal(str(start_support) if part in ("P1", "P2") else str(goal_support))
    raise PlanRefused(f"hpp_recovery: the recovery skill {skill!r} is not covered by an HPP plan", reason="hpp_recovery_not_covered", skill=skill, part=part)


@dataclasses.dataclass(frozen=True)
class RecoveryGoal:
    """a recovery target: a support id (`HppPlan.start_support` or `.goal_support`) and an optional place region (xmin, ymin, xmax, ymax) [m, world xy] the crate
    must end in.  Placeholder: the owner replaces it with core GoalSpec."""
    support: str
    region: tuple | None = None

    def to_json(self):
        return dict(support=self.support, region=None if self.region is None else [float(v) for v in self.region])

    @staticmethod
    def from_json(d):
        return RecoveryGoal(support=str(d["support"]), region=None if d.get("region") is None else tuple(float(v) for v in d["region"]))


@dataclasses.dataclass(frozen=True)
class BranchState:
    """where a path-clock stop ended: `part` in P1 / P2 / P3 and `s` its path parameter in [0, 1] (executor ep._wb_rest)."""
    part: str
    s: float


@dataclasses.dataclass
class RecoveryPiece:
    part: str
    s0: float
    s1: float
    tp: HP.TimedPart
    refs: dict               # the ("wb_track", refs, T) payload of this piece (hpp_plan.wb_refs + "box")
    T: float


@dataclasses.dataclass
class RecoveryPath:
    pieces: list
    goal: RecoveryGoal
    end: str                 # "start" (retrace) | "goal" (advance)
    a_recovery: float

    @property
    def T(self):
        return float(sum(p.T for p in self.pieces))

    def summary(self):
        return dict(goal=self.goal.to_json(), end=self.end, a_recovery=self.a_recovery, T=round(self.T, 4),
                    pieces=[dict(part=p.part, s0=p.s0, s1=p.s1, T=round(p.T, 4)) for p in self.pieces])


class HppPlan:
    """the recovery side of one timed HPP carry plan.
    parts: {"P1": TimedPart, "P2": ..., "P3": ...} from hpp_plan.time_part (spline kept); base_limits / cmd as hpp_plan.segments; a_plan = the crate acceleration
    the plan was timed with; a_recovery = the robot-frame acceleration of a recovery motion (the caller's carry.A_BACKUP); start_support / goal_support = support ids;
    crate_rest_xy / crate_end_xy = the crate's xy at the start and end of the plan (for a goal region); solution_bytes = the bytes of the solution.json the plan came from;
    recheck = the timed recheck record (JSON-able) or None."""

    def __init__(self, parts, base_limits, cmd, a_plan, *, a_recovery, start_support, goal_support, crate_rest_xy=None, crate_end_xy=None, solution_bytes, recheck=None):
        missing = [n for n in HP.CARRY_PARTS if n not in parts]
        if missing:
            raise ValueError(f"HppPlan: carry parts missing: {missing}")
        self.parts, self.base_limits, self.cmd, self.a_plan = dict(parts), tuple(float(x) for x in base_limits), cmd, a_plan
        self.a_recovery = float(a_recovery)
        self.start_support, self.goal_support = str(start_support), str(goal_support)
        self.crate_rest_xy = None if crate_rest_xy is None else tuple(float(v) for v in crate_rest_xy)
        self.crate_end_xy = None if crate_end_xy is None else tuple(float(v) for v in crate_end_xy)
        self.solution_bytes, self.recheck = bytes(solution_bytes), recheck
        v_b, a_b, w_b, al_b = self.base_limits
        self.box = BX.as_dict(BX.CommandBox(v=v_b, a=a_b, w=w_b, alpha=al_b, src=f"hpp base_limits (base command {cmd})"))

    # ---- identity ----
    def plan_key(self):
        """dict(hpp_key = sha256 of the solution.json bytes + the timing summaries + the recheck record, a_plan).  Changes when any of them changes."""
        h = hashlib.sha256()
        h.update(self.solution_bytes)
        h.update(json.dumps({n: self.parts[n].summary for n in sorted(self.parts)}, sort_keys=True, default=_jd).encode())
        h.update(json.dumps(self.recheck, sort_keys=True, default=_jd).encode())
        return dict(hpp_key=h.hexdigest(), a_plan=round(float(self.a_plan), 6))

    # ---- recovery ----
    def _direction(self, goal):
        if goal.support == self.start_support:
            end, xy = "start", self.crate_rest_xy
        elif goal.support == self.goal_support:
            end, xy = "goal", self.crate_end_xy
        else:
            raise PlanRefused(f"hpp_recovery: target support {goal.support!r} is not on the planned path (start {self.start_support!r}, goal {self.goal_support!r}): not covered",
                              reason="hpp_recovery_not_covered", support=goal.support)
        if goal.region is not None:
            x0, y0, x1, y1 = goal.region
            if xy is None or not (x0 <= xy[0] <= x1 and y0 <= xy[1] <= y1):
                raise PlanRefused(f"hpp_recovery: the planned {end} point {xy} is not inside the region {goal.region}: not covered",
                                  reason="hpp_recovery_not_covered", support=goal.support, region=list(goal.region))
        return end

    def plan_recovery(self, branch_state, goal):
        """-> RecoveryPath from the stop's rest point to the target (rest to rest per piece).  Raises PlanRefused("not covered") for a target off the path."""
        end = self._direction(goal)
        part, s = branch_state.part, float(branch_state.s)
        if part not in HP.CARRY_PARTS:
            raise PlanRefused(f"hpp_recovery: the stop is in {part!r}, not a carry part", reason="hpp_recovery_not_covered", part=part)
        if not -S_EDGE <= s <= 1.0 + S_EDGE:
            raise ValueError(f"plan_recovery: s = {s} outside [0, 1]")
        s = min(max(s, 0.0), 1.0)
        i = HP.CARRY_PARTS.index(part)
        a_axis = self.a_recovery / np.sqrt(2.0)
        todo = []
        if end == "start":
            todo = [(part, s, 0.0)] + [(n, 1.0, 0.0) for n in reversed(HP.CARRY_PARTS[:i])]
        else:
            todo = [(part, s, 1.0)] + [(n, 0.0, 1.0) for n in HP.CARRY_PARTS[i + 1:]]
        pieces = []
        for n, s0, s1 in todo:
            if abs(s1 - s0) <= S_EDGE:
                continue                                               # already at that end of the part
            tp = self.parts[n]
            sl = HP.retime_slice(tp, s0, s1, a_axis, self.base_limits, cmd=self.cmd)
            refs = dict(HP.wb_refs(sl), box=self.box)
            pieces.append(RecoveryPiece(part=n, s0=s0, s1=s1, tp=sl, refs=refs, T=float(sl.T)))
        return RecoveryPath(pieces=pieces, goal=goal, end=end, a_recovery=self.a_recovery)

    # ---- segments ----
    def segments(self, sol, *, backups=None, boundary_hold=False):
        """hpp_plan.segments of the solution `sol` (the parts this plan was built from), the carry segments carrying meta["hpp"] = this plan, meta["plan_key"], meta["t_end"] = T.
        backups = {part: phase list} replaces that part's meta["backup_phases"] (e.g. [("wb_recover", goal.to_json()), ("hold", ..), ("weld", False), ("hold", ..)]; the caller
        chooses the holds).  boundary_hold=True ends the P1 and P2 phases with ("hold", BOUNDARY_HOLD_S) (the boundary read, USER 2026-12-06); default False = the nominal run unchanged."""
        segs, summ = HP.segments(sol, self.base_limits, a_plan=self.a_plan, cmd=self.cmd)
        key = self.plan_key()
        for sg in segs:
            n = sg.meta.get("part")
            if n in HP.CARRY_PARTS:
                sg.meta.update(hpp=self, plan_key=key, t_end=sg.t1 - sg.t0)
                if backups is not None and n in backups:
                    sg.meta["backup_phases"] = [tuple(p) for p in backups[n]]
                if boundary_hold and n in ("P1", "P2"):
                    sg.meta["phases"] = list(sg.meta["phases"]) + [("hold", BOUNDARY_HOLD_S)]
        return segs, summ


def _jd(o):
    """json default for the plan key: numpy values and anything else by repr (stable for the summaries' scalars)."""
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    return repr(o)
