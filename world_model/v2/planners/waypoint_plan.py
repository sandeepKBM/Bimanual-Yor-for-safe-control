"""planners/waypoint_plan.py -- the object-level plan the proposer writes (WaypointPlan) and the world its carry is planned in.  SIMULATION ONLY.

WaypointPlan           one move per step, object translations in the base frame, the base route, the grasp, the pre-grasp base move (written by proposer/compile.py)
CLEAR_M                object underside clearance above the highest support it passes over, per object kind
planning_world(_route) the world with its base at the end pose of the pre-grasp base move
HPP uses the plan's goal, not its moves (proposer/compile.build_hpp).
"""
from __future__ import annotations

import dataclasses

import numpy as np

from world_model.v2.backends import base_route as BR
from world_model.v2.core import types as TY

CLEAR_M = {"tray": 0.05, "box": 0.03, "pot": 0.05}       # ASSUMED [m]: object underside clearance above the highest support it passes over (the clearances implied by the user-confirmed 11-02 plans: tray lift 5 cm, box 18 cm = shelf 15 cm + 3 cm)


def _cmd_or_none(c):
    """a plan's base command (float) or None: a default plan carries None (the arm geometry does not depend on it); timing it needs a command."""
    return None if c is None else float(c)


@dataclasses.dataclass(frozen=True)
class WaypointPlan:
    """The object-level plan written by the proposer (proposer/compile.py).  One move per step; each move is a straight object translation, orientation fixed (level).
      names    segment name per move (the plan's segments follow the steps)
      deltas   per move (dx, dy, dz) [m] of the object, world frame
      backups  per move: the backup kind run from inside that segment: set_down | retrace | hold | let_go 
      lands    the last move lands ON the goal support"""
    names: tuple
    deltas: tuple
    backups: tuple
    lands: bool = True
    base: tuple = ()                 # table-behind (11-09): ((after, route, cmd),) -- ONE base_move after `after` arm moves (1 <= after <= len(names));
                                     # route = (("line", m) | ("turn", deg), ...); cmd = the base command (float, an element of base_box.CARD_GRID).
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
        """cache-key / JSON data. The command enters only with level=True (JSON round trip)."""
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


def hold_or_refuse(world, grasp=None):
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
