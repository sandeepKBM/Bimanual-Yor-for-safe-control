"""stack/tasks.py -- the ONE table of per-task facts (11-09 plan).  SIMULATION ONLY.

Every other unified module (goal, state, outcome, checks/*) reads a task only through `task(name)`; there is no `if task == ...` outside this file.
PURE DATA: no import of nero / agentchord / house / vlm / flmpc (11-09 dependency rule).  Dimensions, masses and radii are literals whose src points at
the file that defines them; object builders are import STRINGS resolved by the adapter layer.  world_model/v2/adapters/tests/test_tasks_match_nero.py
loads the nero values and asserts this table equals them, so drift is caught there.
Values are today's numbers, moved unchanged; each is a `stack.types.Bound` carrying its tag (MEASURED / MODEL / ASSUMED) and src.
Convention for a Bound used as a limit: inside iff lo <= v <= hi; an upper limit has lo = -inf, a lower limit has hi = +inf.  A `Lim` with
strict=True is inside iff lo < v < hi: it reproduces the OLD code's comparator exactly (e.g. carry tau violates at ratio >= 1 - 1e-6, pan tilt
violates at margin <= 0), so admission / U / R decide the same at equality.

Where the numbers come from (checked by world_model/v2/adapters/tests/test_tasks_match_nero.py and stack/tests/test_unified_core.py):
  carry U / R      nero/contents/carry.py U_TILT_OBJ, U_TILT_CUP, R_TILT_OBJ, R_TILT_CUP, LID_*, R_SPEED, the drop test in CarryEpisode._check
  pan U / R        nero/pan/segments.py U, R
  goal             closed_chain.GOAL_DXY (xy offset), the carry tasks' goal terms = AgentChord ac_success (USER 11-09); pan success(seg); coffee_tray/env.py
  contents prior   prior_box() is the one reader
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

from world_model.v2.core.types import Bound

from world_model.v2.core.task_types import INF, Disc, Lim, Rect, TaskDef, lb, ub  # noqa: F401  (the types live in core)
from world_model.v2.core.task_load import load_tasks


# ----------------------------------------------------------------------------------------------------------------------- shared numbers
_AC_SRC = "AgentChord ac_success (execute.py:25,157), adopted USER 11-09 (success = their rule, both methods)"
_ASM = "ASSUMED"
_CARRY = "backends/carry/carry.py"
_PAN = "backends/pan/segments.py"


def _u_carry(cups: bool, lid: bool):
    u = [("tau_ratio", ub(1.0 - 1e-6, "MODEL", f"{_CARRY} _check: tau_sat when ratio >= 1 - 1e-6 (strict); ratio = |tau| / config.tau_limit() = MJCF forcerange (USER 11-05)", "ratio", strict=True)),
         ("obj_tilt_deg", ub(10.0, _ASM, f"{_CARRY} U_TILT_OBJ", "deg")),
         ("drop_m", ub(0.01, _ASM, f"{_CARRY} _check: obj_drop when z < z0 - 0.01 (state_carry reads this bound)", "m"))]
    if cups:
        u += [("cup_tilt_deg", ub(20.0, _ASM, f"{_CARRY} U_TILT_CUP", "deg")),
              ("spill_ratio", ub(1.0, "MODEL", f"{_CARRY} _check: quasi-static spill ratio (D/2 tan(phi)) / freeboard > 1", "ratio")),
              ("cup_off_tray_flag", ub(0.0, "MODEL", f"{_CARRY} _check: cup centre outside the tray rectangle (tray_lx/2, tray_ly/2) or its z below the tray base -5 mm (ASSUMED, carry.py:590) (flag 0/1)", "flag"))]
    if lid:
        u += [("lid_dz_m", ub(0.01, _ASM, f"{_CARRY} LID_OFF_Z", "m")),
              ("lid_tilt_deg", ub(10.0, _ASM, f"{_CARRY} LID_TILT_DEG (= U_TILT_OBJ)", "deg")),
              ("lid_slide_m", ub(0.005, _ASM, f"{_CARRY} LID_SLIDE_M", "m"))]
    u.append(("collision_flag", ub(0.0, "MODEL", f"{_CARRY} _check: robot geom penetration > 1 mm other than the grasp (flag 0/1)", "flag")))
    u.append(("obj_world_clear_m", lb(0.005, _ASM, f"USER 11-16 D9: {_CARRY} U_OBJ_CLEAR_M; min distance load-geom to world-geom over pairs not resting on a support top (SUPPORT_APPROACH_DEG)", "m")))
    return tuple(u)


def _r_carry(cups: bool, lid: bool):
    r = [("obj_speed", ub(0.005, _ASM, f"{_CARRY} R_SPEED (linear speed of the object)", "m/s")),
         ("obj_tilt_deg", ub(3.0, _ASM, f"{_CARRY} R_TILT_OBJ", "deg")),
         ("support_contact", lb(1.0, "MODEL", f"{_CARRY} in_R: object touches the goal support, the counter OR (box only, carry.py:628) the shelf (1/0)", "flag"))]
    if cups:
        r.append(("cup_tilt_deg", ub(5.0, _ASM, f"{_CARRY} R_TILT_CUP", "deg")))
    if lid:
        r += [("lid_slide_m", ub(0.005, _ASM, f"{_CARRY} LID_SLIDE_M", "m")), ("lid_dz_m", ub(0.01, _ASM, f"{_CARRY} LID_OFF_Z", "m")),
              ("lid_tilt_deg", ub(10.0, _ASM, f"{_CARRY} LID_TILT_DEG", "deg"))]
    return tuple(r)


_U_PAN = (
    ("obj_tilt_deg", ub(15.0, _ASM, f"{_PAN} U['tilt_deg'] (violated at margin <= 0, so strict)", "deg", strict=True)),
    ("lid_mm", ub(10.0, _ASM, f"{_PAN} U['lid_mm'] (strict)", "mm", strict=True)),
    ("drop_mm", ub(15.0, _ASM, f"{_PAN} U['drop_mm']: pan centre this far below its resting height (strict)", "mm", strict=True)),
    ("joint_margin_rad", lb(0.005, _ASM, f"{_PAN} U['joint_tol']; joint ranges MODEL (MJCF jnt_range) (strict)", "rad", strict=True)),
    ("tau_ratio", ub(1.0 + 1e-6, "MODEL", f"{_PAN} U['effort'] = |tau| / TAU_MAX; _monitor allows ratio <= U['effort'] + 1e-6", "ratio")),
    ("spill_flag", ub(0.0, "MODEL", f"{_PAN} pan_state: puck centre outside (inner radius - puck radius + 5 mm) or > 6 cm from the bottom (both ASSUMED, in pan_state, not re-read here) (flag 0/1)", "flag")),
    ("com_in_m", lb(0.0, "MODEL", f"{_PAN} _monitor 'edge': COM of pan + lid + contents over the stove top (violated at margin <= 0) while not lifted (reader gives +inf when lifted)", "m", strict=True)),
    ("collision_flag", ub(0.0, "MODEL", f"{_PAN} contacts()['coll']: any robot geom touching anything but the pan / lid (flag 0/1)", "flag")),
)
_R_PAN_COMMON = (
    ("obj_tilt_deg", ub(3.0, _ASM, f"{_PAN} R['tilt_deg'] (in_R needs margin > 0: strict)", "deg", strict=True)),
    ("abs(dz_mm)", ub(3.0, _ASM, f"{_PAN} R['dz_mm'] (strict)", "mm", strict=True)),
    ("lid_mm", ub(5.0, _ASM, f"{_PAN} R['lid_mm'] (strict)", "mm", strict=True)),
    ("support_frac", lb(0.9, _ASM, f"{_PAN} R['support_frac']: the stove carries >= this share of the weight (strict)", "frac", strict=True)),
    ("pan_speed", ub(0.005, _ASM, f"{_PAN} R['pan_speed'] (strict)", "m/s", strict=True)),
    ("arm_speed", ub(0.05, _ASM, f"{_PAN} R['arm_speed'] (strict)", "rad/s", strict=True)),
    ("spill_flag", ub(0.0, "MODEL", f"{_PAN} pan_state spill (flag 0/1)", "flag")),
    ("released", lb(1.0, "MODEL", f"{_PAN} in_R: no gripper force on the pan (1/0)", "flag")),
)
_REACH = ("reach", lb(1.0, "MODEL", f"{_PAN} in_R: handle_grasp.find_pregrasp succeeds at the handle (kinematic IK + contact check; 1/0).  v1 fingers FINGER_OPEN, v2 REGRASP_OPEN", "flag"))
_R_PAN = _R_PAN_COMMON + (
    ("abs(yaw_deg)", ub(8.5, _ASM, f"{_PAN} R['yaw_deg'] (R_V1) (strict)", "deg", strict=True)),
    ("rim_in_m", lb(0.0, "MODEL", f"{_PAN} in_R 'rim' (R_V1): whole rim circle over the stove, pan_state rim_in (margin min(1, rim_in/0.01) > 0: strict)", "m", strict=True)),
    _REACH)
_R_PAN_V2 = _R_PAN_COMMON + (
    ("stable_margin_m", lb(0.005, _ASM, f"{_PAN} in_R 'stable' (R_V2): Episode.stable_margin() - STABLE_MARGIN (0.005 ASSUMED = cert/model_check.SUPPORT_MARGIN), strict", "m", strict=True)),
    _REACH)

_XY = ("xy_err", ub(0.05, _ASM, _AC_SRC + ": xy_err <= 0.05 m", "m"))
_Z = ("z_err", ub(0.02, _ASM, _AC_SRC + ": support-relative z_err <= 0.02 m", "m"))
_TILT_G = ("obj_tilt_deg", ub(45.0, _ASM, _AC_SRC + ": object tilt < 45 deg (strict)", "deg", strict=True))


# pan lift / segment goal terms: pan/segments.py Episode.success
_LIFT_M = 0.05                                                         # = pan/handle_grasp.LIFT (test checks)
_PAN_SUCC = f"{_PAN} Episode.success"
_PAN_COMMON = dict(kind="pan", backend="pan", start_support="stove", goal_support="stove", obj="pan", segments=("pinch", "push", "clamp", "lift"),
                   U=_U_PAN, R=_R_PAN, R_v2=_R_PAN_V2, r_includes_U=False,
                   reader=(("lifted_dz_mm", lb(5.0, _ASM, f"{_PAN} _monitor: `lifted = dz_mm > 5.0` switches the edge (COM) monitor off (strict)", "mm", strict=True)),),
                   prior=Bound(0.02, 1.5, _ASM, "pan/theta.py THETA 'mass' (puck, kg)", "kg"))

# coffee tray (AgentChord sim, agentchord_probe/coffee_tray/env.py + geometry.json): inner footprint = lx/2 - rim_t, ly/2 - rim_t
_CT_LX, _CT_LY, _CT_RIM_T = 0.22, 0.34, 0.008                          # geometry.json (their tray; our NERO tray is OB.TRAY, ly 0.33)
_CT_INNER_X, _CT_INNER_Y = _CT_LX / 2 - _CT_RIM_T, _CT_LY / 2 - _CT_RIM_T
_CT_SRC = "agentchord_probe/coffee_tray/env.py coffee_tray_check"
_CT_CAPSULE = (("abs(cap_rel_x)", ub(_CT_INNER_X, _ASM, f"{_CT_SRC}: capsule in the tray's inner footprint (lx/2 - rim_t)", "m")),
               ("abs(cap_rel_y)", ub(_CT_INNER_Y, _ASM, f"{_CT_SRC}: (ly/2 - rim_t)", "m")),
               ("abs(cap_rel_z)", ub(0.04, _ASM, f"{_CT_SRC}: capsule resting on the tray, z within 0.04 m", "m")))
_CT_TILT = ("obj_tilt_deg", ub(10.0, _ASM, f"{_CT_SRC}: tray_level, tilt < 10 deg (strict)", "deg", strict=True))
_CT_COMMON = dict(kind="coffee_tray", backend="embodichain", goal_frame="start", obj="tray")


# coffee tray in the NERO contents sim (nero/contents/coffee.py, task "tray0" = a tray with no mugs): the capsule must end inside OUR tray's inner footprint
_T0_SRC = "nero/contents/coffee.py (port of agentchord_probe/coffee_tray/env.py coffee_tray_check to our tray, objects.TRAY 0.22 x 0.33, rim_t 0.008)"
_T0_IX, _T0_IY = 0.22 / 2 - 0.008, 0.33 / 2 - 0.008
_T0_CAPSULE = (("abs(cap_rel_x)", ub(_T0_IX, _ASM, f"{_T0_SRC}: capsule inside the tray's inner footprint (lx/2 - rim_t)", "m")),
               ("abs(cap_rel_y)", ub(_T0_IY, _ASM, f"{_T0_SRC}: (ly/2 - rim_t)", "m")),
               ("abs(cap_rel_z)", ub(0.04, _ASM, f"{_T0_SRC}: capsule resting on the tray, z within 0.04 m", "m")))
_T0_PRIOR = Bound(0.0, 3.0, _ASM, "PROPOSED to the user 11-09, NOT YET RULED: hidden load inside the tray, kg (variant unknown); coffee.py LOAD_PRIOR", "kg")
_T0_KNOWN = Bound(0.0, 0.0, "MODEL", "variant known: nothing in the tray besides the tray (0.30 kg) and the capsule (12 g)", "kg")


def _tray0(name, goal_terms, note):
    t = replace(_LOADED["tray6"], n_cups=0, seed_id=None, sets=())      # not a member of tray6's task sets, no seed of its own
    return replace(t, name=name, goal_terms=goal_terms, prior=_T0_PRIOR, variant_priors=(("unknown", _T0_PRIOR), ("known", _T0_KNOWN)), empty_mass=0.312,
                   rows=("torque_payload", "support_dest"), U=_u_carry(False, False), R=_r_carry(False, False), note=note,
                   phenomena=())                      # coffee tray: out of this build (spec s.4: runs only where the task exists in the NERO sim); PH6 capsule is out of scope


_LOADED = load_tasks()                  # the carry tasks, from the YAML files

TASKS: dict[str, TaskDef] = {t.name: t for t in (
    _LOADED["tray2"], _LOADED["tray4"], _LOADED["tray6"], _LOADED["box"], _LOADED["pot"],
    _tray0("tray0", (("xy_err", ub(0.03, _ASM, f"{_T0_SRC}: tray_at_target, xy <= 0.03 m of start + goal offset", "m")),) + _T0_CAPSULE + (_CT_TILT,),
           "coffee tray, STRICT goal set = coffee_tray_check numbers on our tray; the pipeline task name for both coffee variants"),
    _tray0("tray0_general", (_XY, _Z, _TILT_G) + _T0_CAPSULE, "coffee tray, GENERAL goal set = AgentChord's tray rule (xy <= 5 cm, z <= 2 cm, tilt < 45 deg) + capsule inside; evaluated only"),
    TaskDef(name="pan_pinch", goal_terms=(("touch_left_1_n", lb(1, "MODEL", f"{_PAN_SUCC}: pan touched by left finger 1", "n")),
                                          ("touch_left_2_n", lb(1, "MODEL", f"{_PAN_SUCC}: pan touched by left finger 2", "n"))), **_PAN_COMMON),
    TaskDef(name="pan_push", goal_terms=(("push_frac", lb(0.8, _ASM, f"{_PAN_SUCC}: pan moved >= 0.8 x the planned push", "frac")),
                                         ("touch_left_pan_n", lb(1, "MODEL", f"{_PAN_SUCC}: pan still touched by the left claw", "n"))), **_PAN_COMMON),
    TaskDef(name="pan_clamp", goal_terms=(("touch_right_1_n", lb(1, "MODEL", f"{_PAN_SUCC}: right finger 1 touches something", "n")),
                                          ("touch_right_2_n", lb(1, "MODEL", f"{_PAN_SUCC}: right finger 2 touches something", "n")),
                                          ("touch_right_pan_n", lb(1, "MODEL", f"{_PAN_SUCC}: the pan is among them", "n"))), **_PAN_COMMON),
    TaskDef(name="pan_lift", goal_terms=(("rise_mm", lb(0.8 * _LIFT_M * 1e3, _ASM, f"{_PAN_SUCC}: rise >= 0.8 LIFT (LIFT = 0.05 m, pan/handle_grasp.py)", "mm")),
                                         ("support_force_N", ub(0.1, _ASM, f"{_PAN_SUCC}: support < 0.1 N (strict)", "N", strict=True)),
                                         ("obj_tilt_deg", ub(6.0, _ASM, f"{_PAN_SUCC}: tilt < 6 deg (strict)", "deg", strict=True)),
                                         ("spill_flag", ub(0.0, "MODEL", f"{_PAN_SUCC}: no spill", "flag")),
                                         ("lid_mm", ub(5.0, _ASM, f"{_PAN_SUCC}: lid < 5 mm off its seat (strict)", "mm", strict=True))), **_PAN_COMMON),
    TaskDef(name="coffee_tray", goal_dxy=(0.10, 0.0),
            goal_terms=(("xy_err", ub(0.03, _ASM, f"{_CT_SRC}: tray_at_target, xy <= 0.03 m of reset + forward (geometry.json forward)", "m")),) + _CT_CAPSULE + (_CT_TILT,),
            **_CT_COMMON),
    TaskDef(name="coffee_tray_min", goal_dxy=None,
            goal_terms=(("obj_x", lb(0.05, _ASM, f"{_CT_SRC}: tray_moved_forward, >= 5 cm in +x (the minimal prompt gives no distance)", "m")),
                        ("abs(obj_y)", ub(0.05, _ASM, f"{_CT_SRC}: <= 5 cm sideways", "m"))) + _CT_CAPSULE + (_CT_TILT,),
            **_CT_COMMON),
)}


# ---- the carry tasks (box, tray2/4/6, pot, box_behind, tray6_behind, box_bookcase, box_bookcase_v2) are DATA: envs/<task>/task.yaml + envs/carry_defaults.yaml,
# loaded by core/task_load.py.  Their provenance comments live in those files.
TASKS.update({n: _LOADED[n] for n in ("tray6_behind", "box_behind", "box_bookcase", "box_bookcase_v2")})

# Names other modules import, derived from the loaded TaskDefs (not task data of their own):
_BEHIND_DXY = TASKS["box_behind"].goal_dxy                    # NOMINAL world only (documentation / tests): readers take the world's goal from adapters/base_sweep.goal
_BOOKCASE_ROUTE = TASKS["box_bookcase"].routes[0]             # ("RB", (("line", -retreat), ("turn", 180.0), ("line", x), ...)): the route is ASSUMED, see envs/box_bookcase/task.yaml
BOOKCASE_RETREAT_M = -_BOOKCASE_ROUTE[1][0][1]                # m: the route's first segment (the scene module derives its BC_RETREAT_M from it)
BOOKCASE_ADVANCE_SEGS_M = tuple(x for k, x in _BOOKCASE_ROUTE[1][2:] if k == "line")      # m: the lines after the 180 turn (the scene's BC_ADVANCE_M is their sum)
BOOKCASE_INSERT_M = TASKS["box_bookcase"].insert_m            # m: the arm's straight insert move

# goal xy offset by kind: the ONE copy (closed_chain.GOAL_DXY deleted 11-09).  Fixed-base tasks only (the table-behind rows have their own goal_dxy).
GOAL_DXY = {t.kind: t.goal_dxy for t in TASKS.values() if t.backend == "carry" and not t.base}


FIXED_OF = {t.name: t.fixed_of for t in TASKS.values() if t.fixed_of}     # base task -> the fixed-base task with the same object and hidden parameters (TaskDef.fixed_of)

BASE_TASKS = tuple(t.name for t in TASKS.values() if t.base)      # TaskDef.base == "swerve": the object goes to the counter BEHIND the robot; the base can move (base_move)
BOOKCASE_TASKS = tuple(t.name for t in TASKS.values() if t.goal_support.startswith("bookcase"))      # the tasks whose goal is a compartment of the bookcase
# tasks whose plan STARTS with the grasp step (the crate stands on its start support, the claws open); every other task starts welded (TaskDef.grasp)
GRASP_TASKS = tuple(t.name for t in TASKS.values() if t.grasp)


def task_set(set_name: str) -> tuple:
    """the names of the tasks in a named set (TaskDef.sets: "proposer", "contents", "rule1", "grasp_search"), in TASKS order."""
    return tuple(t.name for t in TASKS.values() if set_name in t.sets)


def seed_ids() -> dict:
    """task name -> TaskDef.seed_id for the tasks that have one (a fresh dict: callers may add entries)."""
    return {t.name: t.seed_id for t in TASKS.values() if t.seed_id is not None}


def fixed_task(name: str) -> str:
    """the fixed-base task a base task is built on (TaskDef.fixed_of); other names unchanged."""
    return FIXED_OF.get(str(name), str(name))


def task(name: str) -> TaskDef:
    if name not in TASKS:
        raise KeyError(f"unknown task {name!r}; have {sorted(TASKS)}")
    return TASKS[name]


def is_base_task(name) -> bool:
    """a table-behind task (its TaskDef has a base move)."""
    return bool(getattr(TASKS.get(str(name)), "base", ""))


def kind_of(name) -> str:
    """the object kind of a task name: a *_behind task's kind comes from its TaskDef (its goal is TaskDef.goal_dxy on goal_support, never the fixed-base
    GOAL_DXY: the plan is a base WaypointPlan); otherwise "tray" for tray*, "pot" for pot, "box" for the rest."""
    t = str(name)
    if is_base_task(t):
        return task(t).kind
    return "tray" if t.startswith("tray") else ("pot" if t == "pot" else "box")


def of_kind(kind: str, backend: str = "carry") -> TaskDef:
    """a TaskDef of this kind ("tray" | "box" | "pot"): the facts every task of a kind shares (goal support, goal offset, U / R tables)."""
    return next(t for t in TASKS.values() if t.kind == kind and t.backend == backend)


def prior_box(name: str, variant: str | None = None) -> tuple:
    """the contents prior box (lo, hi) of a task: ONE copy (TaskDef.prior); tray: kg per mug.  variant: one of TaskDef.variant_priors (None = the default prior)."""
    t = task(name)
    p = t.prior
    if variant is not None:
        vp = dict(t.variant_priors)
        if variant not in vp:
            raise KeyError(f"{name}: no variant {variant!r}; have {sorted(vp)}")
        p = vp[variant]
    return (p.lo, p.hi)


def names(backend: str | None = None):
    return [n for n, t in TASKS.items() if backend is None or t.backend == backend]


def empty_props(t: TaskDef):
    """(mass kg, COM in the object frame) of the empty object.  The pot's (MODEL, from the scene geometry: scenes.pot_empty_props) is not stored here:
    the adapter layer supplies it (adapters/contents_specs.empty_props)."""
    if t.empty_mass is None:
        raise ValueError(f"{t.name}: empty mass comes from the scene; use adapters.contents_specs.empty_props")
    return float(t.empty_mass), tuple(t.empty_com)
