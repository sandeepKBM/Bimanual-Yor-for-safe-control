"""proposer/compile.py -- a validated proposer plan -> what the pipeline executes.  SIMULATION ONLY.   (11-05)

    compile_plan(plan, task, world=None, build=True) -> CompiledPlan      (raises schema.PlanRejected stage "compile" | "planner")

SET mode (world = a GeomWorld; every geometry-loop run, USER 2026-12-09 "HPP only"): the steps are checked as below, then the plan's goal (the place support and where the object ends on it) becomes a GoalSpec
(backends/grounder: a placements candidate of the goal support, nearest to the compiled end xy) and planners/select.plan_with plans it with the task's planner list (core/registry.RUN_PLANNERS: hpp) on the set's
planning point world; the BimanualPlan is CompiledPlan.hpp["plan"].  A refusal keeps its name (hpp_no_path | grasp_unreachable | missing_card | hpp_error | hpp_unsupported_scene ...).  Truth-world compiles (no set) still
build the closed-chain geometry (code kept for the inventory; no run path takes it).
The OBJECT waypoint path of the steps goes to the HPP planner as a WaypointPlan (planners/waypoint_plan.py)
shape.  Segment names follow the steps: "s<i>_<skill>" per motion step, plus "release".  The step's first recovery becomes that segment's stored backup
(set_down | retrace | hold | let_go); later alternatives are recorded in `unexecuted` (carry runs one backup per segment today).
The fallback becomes the phases run when the plan is refused (fallback_phases).

Checks done here (MODEL = scene geometry, scenes.support_tops; ASSUMED = a number we chose, listed in ASSUMPTIONS):
  * place(support): descent to the support top; the object centre must be over the support's xy extent
  * the object never goes below its start support top; horizontal motion needs CLEAR_M[kind of the task's object] clearance above it at both ends (no dragging)  [CLEAR_M ASSUMED, planners/waypoint_plan.py; USER 11-24 "CLEAR_M everywhere"]
  * every motion has length >= MIN_MOVE_M  [ASSUMED]
  * the plan ends on the task's goal support within GOAL_TOL_M (5 cm, USER 11-24 "5 cm incl. base error") of the goal xy  (prompt.task_spec); a base task adds its MEASURED base end-error
  * table-behind tasks (schema.BASE_TASKS, design 2026-11-09 section 2): lift -> optional move -> base_move -> optional move -> place(goal support) -> release.  base_move needs
    the object >= CLEAR_M above counter 1 (no dragging), a base command `cmd` (caller: backends.base_envelope.pick_command; None -> rejected "no base command passes the tip row").
    Arm numbers after the base move are WORLD translations; they are rotated into the base frame for the WaypointPlan (deltas are arm-space, base frame).  The goal check
    maps the object's base-frame position through the NOMINAL end pose of the route (sim truth end pose: no odometry error, ASSUMED A5); the goal check adds the MEASURED base end-error box of the loaded card entry (base_route.carry_end_error; USER 11-24).  The sweep / height / reach checks
    run in base_route.check.
  * build=True: the planner builds it (SRS IK, joint limits, collision, timing); PlanRefused -> plan_rejected stage "planner" with the planner's reason
Not checked here (the checker's job, not built): torque / spill / support rows for the plan (admission today = carry_cert.static_cell over the compiled segments),
and whether a recovery's claimed `covers` holds.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np

from world_model.v2.backends import base_route as BR
from world_model.v2.core.types import PlanRefused
from world_model.v2.planners import hpp_recovery as HR
from world_model.v2.planners import waypoint_plan as WP
from world_model.v2.proposer import prompt as PR
from world_model.v2.proposer import schema as S

MIN_MOVE_M = 0.005          # ASSUMED [m]: shortest motion (a shorter one is degenerate for the timing)
Z_EPS = 1e-6
ASSUMPTIONS = dict(CLEAR_M=dict(tag="ASSUMED", value=dict(WP.CLEAR_M), src="planners/waypoint_plan.py:CLEAR_M, per object kind (USER 11-24 \"CLEAR_M everywhere\"): object underside above its start support for any horizontal motion; the planner's lift height"),
                   MIN_MOVE_M=dict(tag="ASSUMED", value=MIN_MOVE_M, src="compile.py: shortest motion"),
                   GOAL_TOL_M=dict(tag="ASSUMED", value=PR.GOAL_TOL_M, src="USER 11-24 \"5 cm incl. base error\": the plan's miss + the crate set + (base tasks) the MEASURED base end-error of the final route <= this"),
                   ranges=dict(tag="ASSUMED", value=S.RANGE_TAG, src="schema.STEP_SKILLS"))


def _start_key(task):
    """the name of the support the task starts on (TaskDef.start_support): the key of the spec's / the set's supports."""
    from world_model.v2.core import tasks as TK
    return TK.task(str(task)).start_support


def clear_m(task):
    """the object-underside clearance above its start support for horizontal motion: the planner's CLEAR_M of the task's object kind (one source, USER 11-24 "CLEAR_M everywhere")."""
    from world_model.v2.core import tasks as TK
    return float(WP.CLEAR_M[TK.task(str(task)).kind])


@dataclass
class CompiledPlan:
    task: str
    wp: WP.WaypointPlan
    steps: list                                    # per motion step: dict(index, name, skill, args, delta, backup, alternatives, unexecuted)
    fallback: tuple                                # recovery skills (names) run when the plan is refused
    belief: dict                                   # B
    goal: dict                                     # task goal and where the plan ends
    plan_id: str = ""
    planner: dict = field(default_factory=dict)    # geometry summary (dy, margins) when built; set mode: planner="hpp", plan key, goal, base command
    assumptions: dict = field(default_factory=lambda: dict(ASSUMPTIONS))
    hpp: dict | None = None                        # set mode: dict(plan=BimanualPlan, parts=HPP solution parts, goal=GoalSpec, cmd, select=planner_select record); not JSON (to_json drops it)

    @property
    def names(self):
        return list(self.wp.names)

    def job_plan(self, outside_b="refuse"):
        """the dict runs/probe_run._e2e_job takes (picklable)."""
        return dict(wp=self.wp, fallback=tuple(self.fallback), belief=self.belief, outside_b=outside_b, plan_id=self.plan_id)

    def to_json(self):
        return dict(task=self.task, wp=self.wp.key_data(level=True), steps=self.steps, fallback=list(self.fallback), belief=self.belief, goal=self.goal,
                    plan_id=self.plan_id, planner=self.planner, assumptions=self.assumptions)

    @classmethod
    def from_json(cls, d):
        w = d["wp"]
        wp = WP.WaypointPlan.from_data(w)
        return cls(d["task"], wp, d["steps"], tuple(d["fallback"]), d["belief"], d["goal"], d.get("plan_id", ""), d.get("planner", {}), d.get("assumptions", {}))


def _over(s, cx, cy):
    """is (cx, cy) over the support top `s`?  A support with yaw_deg (in the spec: x / y = the AABB of the oriented rectangle) is tested as the oriented rectangle (centre = AABB centre,
    half extents solved from the AABB half extents and the yaw); a support without yaw: the axis-aligned x / y extents (identical numbers at yaw 0)."""
    yw = np.radians(float(s.get("yaw_deg", 0.0)))
    if abs(yw) > 0.0:
        c = np.cos(yw)**2 - np.sin(yw)**2
        if abs(c) > 1e-6:
            ex, ey = (s["x"][1] - s["x"][0]) / 2, (s["y"][1] - s["y"][0]) / 2
            ca, sa = abs(np.cos(yw)), abs(np.sin(yw))
            hx, hy = (ca * ex - sa * ey) / c, (ca * ey - sa * ex) / c
            dx, dy = cx - (s["x"][0] + s["x"][1]) / 2, cy - (s["y"][0] + s["y"][1]) / 2
            u, v = np.cos(yw) * dx + np.sin(yw) * dy, -np.sin(yw) * dx + np.cos(yw) * dy
            return bool(abs(u) <= hx and abs(v) <= hy)
    return bool(s["x"][0] <= cx <= s["x"][1] and s["y"][0] <= cy <= s["y"][1])


def _widths(sb):
    """does this support's bounds entry carry any width (a measured set)?  The truth backend's is degenerate: the legacy test runs."""
    return bool(sb) and (any(float(v) > 0.0 for v in sb.get("centre_hw", (0.0, 0.0))) or float(sb.get("yaw_hw", 0.0)) > 0.0 or float(sb["top"][1]) > float(sb["top"][0]))


def _over_all(s, sb, cx, cy, e_pos):
    """is (cx, cy) over the support for EVERY member of the measured set?  e_pos = world-axis half-widths of (cx, cy) (the crate's start-position error carried through the base turn).
    Exact over the yaw interval (checks/support.rect_margin): the point against the lower-size rectangle, centre +- hw, yaw +- hw.  A degenerate bounds entry: the legacy `_over`."""
    if not sb or (not _widths(sb) and not any(float(v) > 0.0 for v in e_pos)):
        return _over(s, cx, cy)
    from world_model.v2.checks import support as SUP
    e = (float(e_pos[0]) + float(sb["centre_hw"][0]), float(e_pos[1]) + float(sb["centre_hw"][1]))
    return bool(SUP.rect_margin((cx - sb["centre"][0], cy - sb["centre"][1]), e, sb["half_lo"], float(sb["yaw"]), float(sb["yaw_hw"])) >= 0.0)


def _abs_rot(hw, a):
    c, sn = abs(np.cos(a)), abs(np.sin(a))
    return (float(c * hw[0] + sn * hw[1]), float(sn * hw[0] + c * hw[1]))


def _reject(reasons):
    raise S.PlanRejected("compile", reasons)


PART_MEANS = dict(P1="the lift step", P2="the move and base_move steps after the grasp", P3="the place step")


def recovery_part_errors(steps):
    """set mode (HPP plans per carry part and stores ONE recovery per part, runs/carry/hpp_carry.recovery_backups): one reason per carry part whose steps name different recovery skills, each
    naming the steps, the part, the recoveries and what to change; [] = none.  Same rule, same part map (planners/hpp_recovery.recovery_conflicts) as the run-phase refusal, asked before HPP runs.
    The reason ends with `(reason=recovery_per_part part=<P>)` so the failure record reads the part (backends/failure_record)."""
    errs = []
    for c in HR.recovery_conflicts(steps):
        sts = c["steps"]
        names = ", ".join(f"steps[{i}] ({sk}) names recovery {b!r}" for i, sk, b in sts)
        fix = " or ".join(repr(b) for b in c["backups"])
        errs.append(f"{names}; these steps form carry part {c['part']} ({PART_MEANS[c['part']]}) and one carry part has one recovery: give them the same recovery (all {fix}), "
                    f"i.e. set {', '.join(f'recoveries[{i}]' for i, _, _ in sts)} to one skill (reason=recovery_per_part part={c['part']})")
    return errs


def grasp_side_errors(task, args, where):
    """review 2026-12-15, item 21: the reasons (a schema-kind rejection naming the field) why a grasp step's `side` is not accepted for `task`: hpp_scene ignores the grasp of the pot (one fixed 6-D grasp), so
    side "swap" would change nothing and look as if it had.  [] = accepted."""
    if args.get("side") == "swap" and S._kind(task) == "pot":
        return [f"{where}.side: 'swap' is not accepted for the pot task {task!r} (its grasp is fixed and the planner ignores the side): use 'same'"]
    return []


def compile_plan(plan, task, world=None, build=True, cmd=None, cmd_pre=None, hpp=None):
    """see _compile_plan.  11-20: a planner refusal that escapes the compile (core.types.PlanRefused, e.g. nyu_hold.GraspUnreachable: the default grasp of this world is unreachable) is a
    PlanRejected("planner") with the planner's reason and its evidence (JSON) in the reasons, never a raw exception."""
    try:
        return _compile_plan(plan, task, world, build, cmd, cmd_pre, hpp)
    except PlanRefused as e:
        ev = e.info.get("evidence")
        raise S.PlanRejected("planner", [str(e), f"reason={e.info.get('reason')}"] + ([] if ev is None else ["evidence=" + json.dumps(ev, default=str)[:1500]])) from e


def _compile_plan(plan, task, world=None, build=True, cmd=None, cmd_pre=None, hpp=None):
    """plan: a status-ok plan dict (propose()) or a schema.TaskPlan.  -> CompiledPlan.
    cmd_pre: the base command (float, an element of core/base_box.CARD_GRID) of the base_move BEFORE the grasp (grasp tasks; None = `cmd`).
    cmd: the base command of a base_move step, chosen by the caller (backends.base_envelope.pick_command(task, spec)); None with a base_move -> PlanRejected
    ("planner": no base command passes the tip row).  Ignored for fixed-base plans.
    hpp (set mode): dict(out_dir=..., timeout_s=..., a_plan=..., seed=...) options of the HPP solve (None = defaults: a temp dir under $TMPDIR, no timeout override, planners/hpp_planner.A_PLAN_DEFAULT, seed 0)."""
    if isinstance(plan, dict):
        if plan.get("status") != "ok":
            raise S.PlanRejected(plan.get("stage", "schema"), plan.get("reasons", ["not an ok plan"]))
        spec0 = PR.task_spec(task, world)
        tp = S.validate(S.reply_of(plan), task, tuple(spec0["supports"]))
        pid = plan.get("plan_id") or S.plan_id(tp.to_dict())
    else:
        tp, pid = plan, S.plan_id(plan.to_dict())
    spec = PR.task_spec(task, world)
    if task in S.BASE_TASKS:
        return _compile_behind(tp, task, world, build, cmd, pid, spec, cmd_pre, hpp)
    CLR = clear_m(task)
    sup = spec["supports"]
    start = _start_key(task)
    t0 = sup[start]["top"]                          # the object starts on its start support
    sx, sy = spec["start_xy"]
    setm = PR.is_set_world(world)                   # set mode (fixed base): FAILS CLOSED like the base tasks: the set backend, a crate and the support bounds, no point fallback
    sb, crate_hw, t0_lo = {}, (0.0, 0.0), None
    if setm:
        be = BR.default_backend()
        if getattr(be, "__name__", "").rsplit(".", 1)[-1] != "geom_world":
            _reject(["set world: the plan must be compiled with the set backend (BR.use_backend(adapters.geom_world)), the active backend is not it"])
        gb = BR.geo_bounds(be, world)
        sb = gb["supports"]
        if not gb.get("crate") or start not in sb:
            _reject(["set world: the set has no crate or no start-support bounds (a degenerate point check is not accepted in set mode)"])
        crate_hw = tuple(float(v) for v in gb["crate"]["pos_hw"])
        t0_lo = float(sb[start]["top"][0])
    pos = np.zeros(3)
    names, deltas, backups, steps = [], [], [], []
    errs = []
    n_motion = len(tp.steps) - 1                    # the last step is release (schema)
    for i, st in enumerate(tp.steps[:n_motion]):
        sk, a = st.call.skill, st.call.args
        if sk == "lift":
            d = np.array([0.0, 0.0, a["dz"]])
        elif sk == "move":
            d = np.array([a["dx"], a["dy"], a["dz"]])
        else:                                       # place
            top = sup[a["support"]]["top"]
            d = np.array([0.0, 0.0, top - (t0 + pos[2])])
            cx, cy = sx + pos[0], sy + pos[1]
            s = sup[a["support"]]
            sbk = sb.get(a["support"])
            if setm and sbk is None:
                errs.append(f"step {i} place({a['support']}): support {a['support']!r} has no set geometry (set mode does not fall back to a point check)")
            if not (_over_all(s, sbk, cx, cy, crate_hw) if setm else _over(s, cx, cy)):
                errs.append(f"step {i} place({a['support']}): the object centre ({cx:.3f}, {cy:.3f}) is not over the support (x {s['x']}, y {s['y']})"
                            + (f" for every member of the measured set (crate position +-({crate_hw[0]:.4f}, {crate_hw[1]:.4f}) m)" if setm else ""))
            if setm and sbk is not None:               # the smallest descent over the set: goal top at its highest, start top at its lowest
                dw_worst = float(sbk["top"][1]) - (t0_lo + pos[2])
                if dw_worst > -MIN_MOVE_M and d[2] <= -MIN_MOVE_M:
                    errs.append(f"step {i} place({a['support']}): over the measured set the object underside may be at most {-dw_worst:.4f} m above the support top (needs >= {MIN_MOVE_M} m to lower)")
            if d[2] > -MIN_MOVE_M:
                errs.append(f"step {i} place({a['support']}): the object underside is at {t0 + pos[2]:.3f} m, the support top at {top:.3f} m; nothing to lower (needs >= {MIN_MOVE_M} m)")
        new = pos + d
        if np.linalg.norm(d) < MIN_MOVE_M:
            errs.append(f"step {i} {sk}: motion {np.linalg.norm(d):.4f} m shorter than {MIN_MOVE_M} m")
        horiz = float(np.hypot(d[0], d[1])) > 1e-9
        if new[2] < -Z_EPS and not (sk == "place"):
            errs.append(f"step {i} {sk}: the object would go to {new[2]:.3f} m relative to its start support (below it)")
        if horiz and (pos[2] < CLR - Z_EPS or new[2] < CLR - Z_EPS):
            errs.append(f"step {i} {sk}: horizontal motion with the object {min(pos[2], new[2]):.3f} m above its start support; needs >= {CLR} m at both ends (CLEAR_M) (no dragging)")
        name = f"s{i}_{sk}"
        rc = st.recoveries
        names.append(name)
        deltas.append(tuple(round(float(x), 9) for x in d))
        backups.append(rc[0].skill)
        steps.append(dict(index=i, name=name, skill=sk, args=st.call.args, delta=[float(x) for x in d], backup=rc[0].skill, why=st.why,
                          alternatives=[dict(skill=r.skill, covers=r.covers) for r in rc], unexecuted=[dict(skill=r.skill, covers=r.covers) for r in rc[1:]]))
        pos = new
    end = [float(sx + pos[0]), float(sy + pos[1])]
    goal = dict(goal_xy=spec["goal_xy"], goal_support=spec["goal_support"], goal_tol_m=spec["goal_tol_m"], end_xy=end,
                end_support=tp.steps[n_motion - 1].call.args.get("support") if n_motion else None,
                miss_m=float(np.hypot(end[0] - spec["goal_xy"][0], end[1] - spec["goal_xy"][1])))
    e_goal = float(np.hypot(*crate_hw))              # set mode: the end xy of any member is within the crate's start-position half-width norm of the point end
    if e_goal > 0.0:
        goal["miss_worst_m"] = float(goal["miss_m"] + e_goal)
        goal["miss_worst_tag"] = "point miss + |crate start-position half-widths| (proof under MODEL over the measured set)"
    if goal["end_support"] != spec["goal_support"]:
        errs.append(f"the plan places on {goal['end_support']!r}, the task goal is on {spec['goal_support']!r}")
    if goal["miss_m"] + e_goal > spec["goal_tol_m"]:
        errs.append(f"the plan ends at xy ({end[0]:.3f}, {end[1]:.3f}), {goal['miss_m']:.3f} m from the goal ({spec['goal_xy'][0]}, {spec['goal_xy'][1]})"
                    + (f" (+{e_goal:.4f} m for the crate position set)" if e_goal > 0.0 else "") + f"; tolerance {spec['goal_tol_m']} m")
    if setm:                                        # HPP stores one recovery per carry part: refuse a mismatch here, before the solve (it would refuse in the run phase)
        errs += recovery_part_errors(steps)
    if errs:
        _reject(errs)
    wp = WP.WaypointPlan(tuple(names), tuple(deltas), tuple(backups), True)
    cp = CompiledPlan(task, wp, steps, tuple(r.skill for r in tp.fallback), tp.belief, goal, pid)
    if build:
        build_geometry(cp, world, hpp=hpp, cmd=cmd)
    return cp


def behind_rejection(errs, rec_errs, base_level):
    """the PlanRejected of a table-behind compile with errors `errs` (rec_errs = the recovery-per-part ones among them).  base_level (no base command given and the plan has base moves): a planner-stage rejection that
    lists the base-command errors first and carries `reason=base_level`, so the search over commands reads it as a base-level failure; the tag stays when recovery-per-part errors are present too, provided a
    base-command error is (review 2026-12-15, item 24); recovery-per-part errors alone are a compile-stage rejection."""
    base_errs = [e for e in errs if "base command" in e]
    if base_level and (base_errs or not rec_errs):
        return S.PlanRejected("planner", base_errs + ["reason=base_level"] + [e for e in errs if "base command" not in e])
    return S.PlanRejected("compile", errs)


def _compile_behind(tp, task, world, build, cmd, pid, spec, cmd_pre=None, hpp=None):
    be = BR.default_backend()
    w = world if world is not None else be.world_default(task)
    setm = PR.is_set_world(w)                                   # G3 11-20: set mode FAILS CLOSED: no point fallback for a support or a crate without set bounds
    if setm and getattr(be, "__name__", "").rsplit(".", 1)[-1] != "geom_world":
        _reject(["set world: the plan must be compiled with the set backend (BR.use_backend(adapters.geom_world)), the active backend is not it"])
    CLR = clear_m(task)
    sup = spec["supports"]
    start = _start_key(task)
    t0 = sup[start]["top"]
    sx, sy = spec["start_xy"]
    gb = BR.geo_bounds(be, w)                                   # M2: bounds of the scene facts (degenerate for the truth backend: every check below is then today's)
    sb = gb["supports"]
    if setm and (not gb.get("crate") or start not in sb):
        _reject(["set world: the set has no crate or no start-support bounds (a degenerate point check is not accepted in set mode)"])
    crate_hw = tuple(float(v) for v in (gb["crate"]["pos_hw"] if gb.get("crate") else (0.0, 0.0)))     # crate start-position half-widths (world axes at the start)
    t0_lo = float(sb[start]["top"][0]) if start in sb else None
    steps_all = tp.steps[:len(tp.steps) - 1]
    i0, pre_wp, grasp_wp, pre_steps = 0, (), (), []
    errs = []
    w_plan = w
    if task in S.GRASP_TASKS:                                   # 11-20 B3: [base_move(arms)]? grasp, then the carry steps; the planning world has the base at the pre-grasp end pose
        if steps_all and steps_all[0].call.skill == "base_move" and "arms" in steps_all[0].call.args:
            st, rc = steps_all[0], steps_all[0].recoveries
            route = BR.normalize_route(st.call.args["route"])
            lp = cmd_pre or cmd
            if lp is None:
                errs.append("step 0 base_move (before the grasp): no base command passes the tip row (cmd_pre=None); the planner cannot time the route")
            pre_wp = ((route, float(lp) if lp is not None else None, st.call.args["arms"]),)
            w_plan = WP.planning_world_route(w, route, be)
            pre_steps.append(dict(index=0, name="s0_pre_base_move", skill="base_move", args=dict(route=[[k, v] for k, v in route], arms=st.call.args["arms"]), delta=[0.0, 0.0, 0.0],
                                  backup=rc[0].skill, why=st.why, alternatives=[dict(skill=r.skill, covers=r.covers) for r in rc], unexecuted=[dict(skill=r.skill, covers=r.covers) for r in rc[1:]],
                                  base_end_pose=[float(x) for x in be.start_pose(w_plan)], base_cmd=lp, phase="pre_grasp"))
            i0 = 1
        if i0 < len(steps_all) and steps_all[i0].call.skill == "grasp":
            st, rc = steps_all[i0], steps_all[i0].recoveries
            a = st.call.args
            side_errs = grasp_side_errors(task, a, f"steps[{i0}].args")
            if side_errs:
                raise S.PlanRejected("schema", side_errs)
            grasp_wp = ((a["side"], a["roll_deg"], a["pitch_deg"]),)
            pre_steps.append(dict(index=i0, name=f"s{i0}_grasp", skill="grasp", args=dict(a), delta=[0.0, 0.0, 0.0], backup=rc[0].skill, why=st.why,
                                  alternatives=[dict(skill=r.skill, covers=r.covers) for r in rc], unexecuted=[dict(skill=r.skill, covers=r.covers) for r in rc[1:]], phase="grasp"))
            i0 += 1
    p0 = be.start_pose(w_plan)                                  # (x, y, yaw) of the base rotation centre at the start of the carry part (MODEL; after a pre-grasp move = its commanded end pose)
    c0, yaw0 = np.array(p0[:2], float), float(p0[2])
    pb0 = BR.rot(yaw0).T @ (np.array([sx, sy]) - c0)            # object reference in the base frame
    cur = tuple(p0)
    pos = np.zeros(3)                                           # arm-space offset (base frame, start-aligned) of the object
    names, deltas, backups, steps, bases = [], [], [], list(pre_steps), []
    wxy = lambda: cur_xy(cur, pb0, pos)
    n_motion = len(tp.steps) - 1
    for i, st in list(enumerate(tp.steps[:n_motion]))[i0:]:
        sk, a = st.call.skill, st.call.args
        rc = st.recoveries
        if sk == "base_move":
            route = BR.normalize_route(a["route"])
            if cmd is None:
                errs.append(f"step {i} base_move: no base command passes the tip row (cmd=None); the planner cannot time the route")
            if pos[2] < CLR - Z_EPS:
                errs.append(f"step {i} base_move: the object is {pos[2]:.3f} m above counter 1; the base must not move with the object closer than {CLR} m (CLEAR_M) to the support (no dragging; lift first)")
            if bases:
                errs.append(f"step {i} base_move: a second base_move (one per plan)")
            if not names:
                errs.append(f"step {i} base_move: before any arm move (lift the object first)")
            bases.append((len(names), route, float(cmd) if cmd is not None else None))
            cur = BR.route_end(cur, route)
            steps.append(dict(index=i, name=f"s{i}_base_move", skill=sk, args=dict(route=[[k, v] for k, v in route]), delta=[0.0, 0.0, 0.0], backup=rc[0].skill, why=st.why,
                              alternatives=[dict(skill=r.skill, covers=r.covers) for r in rc], unexecuted=[dict(skill=r.skill, covers=r.covers) for r in rc[1:]],
                              base_end_pose=[float(x) for x in cur], base_cmd=cmd))
            continue
        dyaw = cur[2] - yaw0                                    # body rotation since the start: world translations -> start-aligned base-frame translations
        if sk == "lift":
            dw = np.array([0.0, 0.0, a["dz"]])
        elif sk == "move":
            dw = np.array([a["dx"], a["dy"], a["dz"]])
        else:                                                   # place
            top = sup[a["support"]]["top"]
            dw = np.array([0.0, 0.0, top - (t0 + pos[2])])
            cx, cy = wxy()
            s_ = sup[a["support"]]
            e_pos = _abs_rot(crate_hw, cur[2] - yaw0)             # the crate's start-position error, turned with the base
            sbk = sb.get(a["support"])
            if setm and sbk is None:
                errs.append(f"step {i} place({a['support']}): support {a['support']!r} has no set geometry (set mode does not fall back to a point check)")
            if not _over_all(s_, sbk, cx, cy, e_pos):
                widths = _widths(sbk) or any(e_pos)
                errs.append(f"step {i} place({a['support']}): the object centre ({cx:.3f}, {cy:.3f}) is not over the support (x {s_['x']}, y {s_['y']})"
                            + (f" for every member of the measured set (crate position +-({e_pos[0]:.4f}, {e_pos[1]:.4f}) m, support centre +-{tuple(round(v, 4) for v in sbk['centre_hw'])} m, yaw +-{sbk['yaw_hw']:.4f} rad)" if widths else "")
                            + ("" if bases else "; the plan has no base_move: the goal is behind the robot"))
            dw_worst = (float(sbk["top"][1]) if sbk else top) - ((t0 if t0_lo is None else t0_lo) + pos[2])
            if dw_worst > -MIN_MOVE_M:                            # the smallest descent over the set: goal top at its highest, start top at its lowest (0 extra for the truth backend)
                errs.append(f"step {i} place({a['support']}): the object underside is at {t0 + pos[2]:.3f} m, the support top at {top:.3f} m; nothing to lower (needs >= {MIN_MOVE_M} m)")
        d = np.array([*(BR.rot(dyaw).T @ dw[:2]), dw[2]])
        new = pos + d
        if np.linalg.norm(d) < MIN_MOVE_M:
            errs.append(f"step {i} {sk}: motion {np.linalg.norm(d):.4f} m shorter than {MIN_MOVE_M} m")
        horiz = float(np.hypot(d[0], d[1])) > 1e-9
        if new[2] < -Z_EPS and not (sk == "place"):
            errs.append(f"step {i} {sk}: the object would go to {new[2]:.3f} m relative to its start support (below it)")
        if horiz and (pos[2] < CLR - Z_EPS or new[2] < CLR - Z_EPS):
            errs.append(f"step {i} {sk}: horizontal motion with the object {min(pos[2], new[2]):.3f} m above its start support; needs >= {CLR} m at both ends (CLEAR_M) (no dragging)")
        name = f"s{i}_{sk}"
        names.append(name)
        deltas.append(tuple(round(float(x), 9) for x in d))
        backups.append(rc[0].skill)
        steps.append(dict(index=i, name=name, skill=sk, args=st.call.args, delta=[float(x) for x in d], delta_world=[float(x) for x in dw], backup=rc[0].skill, why=st.why,
                          alternatives=[dict(skill=r.skill, covers=r.covers) for r in rc], unexecuted=[dict(skill=r.skill, covers=r.covers) for r in rc[1:]]))
        pos = new
    end = [float(x) for x in wxy()]
    goal = dict(goal_xy=spec["goal_xy"], goal_support=spec["goal_support"], goal_tol_m=spec["goal_tol_m"], end_xy=end,
                end_support=tp.steps[n_motion - 1].call.args.get("support") if n_motion else None,
                miss_m=float(np.hypot(end[0] - spec["goal_xy"][0], end[1] - spec["goal_xy"][1])), base_end_pose=[float(x) for x in cur],
                base_end_pose_tag="nominal route end (sim truth, no odometry error: ASSUMED A5)")
    e_goal = float(np.hypot(*crate_hw))                           # the end xy of any member is within the crate's start-position half-width norm of the point end (a rotation keeps the norm)
    if e_goal > 0.0:
        goal["miss_worst_m"] = float(goal["miss_m"] + e_goal)
        goal["miss_worst_tag"] = "point miss + |crate start-position half-widths| (proof under MODEL over the measured set)"
    e_base = 0.0
    if bases and bases[-1][1]:                                    # USER 11-24 "5 cm incl. base error": the MEASURED end-pose error box of the final (loaded) route enters the goal check; no card entry -> refuse, never zero
        e_base, e_base_tag, e_base_src = BR.carry_end_error(bases[-1][2], task, tuple(bases[-1][1]))
        if e_base is None:
            errs.append("reason=missing_card")
            errs.append(f"{task}: loaded base_move (base command {bases[-1][2]}): base end-pose error for the goal check: {e_base_tag}")
            e_base = 0.0
        else:
            goal.update(base_end_error_m=float(e_base), base_end_error_tag=e_base_tag, base_end_error_src=e_base_src)
    if e_base > 0.0:
        goal["miss_worst_m"] = float(goal["miss_m"] + e_goal + e_base)
        goal["miss_worst_tag"] = "point miss + |crate start-position half-widths| (proof under MODEL over the measured set) + MEASURED base end-error (worst xy corner of the loaded card box)"
    if goal["end_support"] != spec["goal_support"]:
        errs.append(f"the plan places on {goal['end_support']!r}, the task goal is on {spec['goal_support']!r}")
    if goal["miss_m"] + e_goal + e_base > spec["goal_tol_m"]:
        errs.append(f"the plan ends at world xy ({end[0]:.3f}, {end[1]:.3f}), {goal['miss_m']:.3f} m from the goal ({spec['goal_xy'][0]}, {spec['goal_xy'][1]})"
                    + (f" (+{e_goal:.4f} m for the crate position set)" if e_goal > 0.0 else "") + (f" (+{e_base:.4f} m MEASURED base end-error)" if e_base > 0.0 else "") + f"; tolerance {spec['goal_tol_m']} m")
    rec_errs = recovery_part_errors(steps) if setm else []      # HPP stores one recovery per carry part: refuse a mismatch here, before the solve (it would refuse in the run phase)
    errs += rec_errs
    if errs:
        raise behind_rejection(errs, rec_errs, cmd is None and bool(bases))
    wp = WP.WaypointPlan(tuple(names), tuple(deltas), tuple(backups), True, tuple(bases), grasp_wp, pre_wp)
    cp = CompiledPlan(task, wp, steps, tuple(r.skill for r in tp.fallback), tp.belief, goal, pid)
    cp.assumptions = dict(cp.assumptions, base_route=dict(tag="ASSUMED", value=dict(MAX_SEGMENTS=BR.MAX_SEGMENTS, MAX_LINE_M=BR.MAX_LINE_M, MAX_TURN_DEG=BR.MAX_TURN_DEG,
                                                                                    STEP_M=BR.STEP_M, STEP_DEG=BR.STEP_DEG, GAP_S=BR.GAP_S),
                                                          src="backends/base_route.py (design 2026-11-09 A3, A7); the tracking margin is MEASURED per key and reported in the geometry info (tracking_margin_m / _tag / _src)"))
    if build:
        build_geometry(cp, world, hpp=hpp, cmd=cmd)
    return cp


def cur_xy(cur, pb0, pos):
    """world xy of the object reference: base pose `cur` (x, y, yaw of the rotation centre) applied to its base-frame position."""
    return np.array(cur[:2], float) + BR.rot(cur[2]) @ (pb0 + pos[:2])


def build_geometry(cp, world=None, hpp=None, cmd=None):
    """plan the compiled plan with HPP on the measured set `world` (build_hpp).  HPP plans a measured set only: a sim world or no world needs build=False."""
    if world is None or not PR.is_set_world(world):
        raise ValueError("compile_plan(build=True) needs a measured set world (backends/geom_world.GeomWorld): HPP plans per set; use build=False to check the steps only")
    return build_hpp(cp, world, hpp, cmd)


# ---- HPP (set mode) ---------------------------------------------------------------------------------------------------------------
HPP_UNBUILT = (ValueError, KeyError, NotImplementedError, AttributeError, TypeError)    # what the HPP problem build raises for a scene its exporter does not cover (checked per task in the tests); named, never bare


def goal_spec_of_plan(cp, gw):
    """the GoalSpec of a compiled plan on the SET `gw`: target on(carried, goal_support) at the placements candidate of the goal support that is nearest to the compiled end xy (cp.goal["end_xy"]).
    The numbers come from the grounder's answer (MEASURED set, MODEL geometry, USER 2026-12-07 region constants); the support id is the scene's goal geom name (HPP's scene holds one goal support).
    Raises core.types.PlanRefused (reason empty_region | grounding_missing | goal_not_grounded) when the set has no placement."""
    import importlib
    from dataclasses import replace
    GW = importlib.import_module("world_model.v2.backends.geom_world")      # lazy string import (the stack engine imports no episode / adapter module, test_dependency_rules)
    from world_model.v2.backends import grounder as GRD
    from world_model.v2.core.types import PlanRefused, Target
    obj, sup = GW.carried_entity(gw), GW.goal_entity(gw)
    roles = dict(carried=obj, goal_support=sup)
    pa = GRD.placements(gw, obj, sup)
    if pa["status"] != "ok":
        raise PlanRefused(f"hpp goal: placements({obj}, {sup}): {pa['why']}", reason="empty_region" if pa["status"] == "limit" else "grounding_missing")
    end = np.asarray(cp.goal["end_xy"], float)
    cand = min(pa["candidates"], key=lambda c: float(np.hypot(c["centre_xy"][0] - end[0], c["centre_xy"][1] - end[1])))
    spec = GRD.resolve(Target("on", obj="carried", support="goal_support", region=cand["id"]), roles, gw, dict(placements=pa))
    miss = float(np.hypot(cand["centre_xy"][0] - end[0], cand["centre_xy"][1] - end[1]))
    return replace(spec, support_id=GW.goal_geom_name(gw), provenance=dict(spec.provenance, plan_end_xy=[float(end[0]), float(end[1])], candidate_miss_m=miss,
                                                                              support_entity=sup, note="region = the placements candidate nearest the compiled end xy"))


def grasp_plan_of(cp):
    """the plan's grasp choices that enter the HPP problem (2026-12-15, actor-critic) -> dict(base_pose [x, y, yaw] | None, side, roll_deg) or None when the plan states none (HPP then picks all of them).
    base_pose = the end of the pre-grasp base_move route (the step with phase "pre_grasp": the base rotation centre in the world frame); side / roll_deg = the grasp step's.  pitch_deg is not passed: the tilt is solved by HPP."""
    base_pose, side, roll = None, "same", None
    for st in cp.steps:
        if st.get("phase") == "pre_grasp" and st.get("base_end_pose") is not None:
            base_pose = [float(v) for v in st["base_end_pose"]]
        elif st.get("phase") == "grasp":
            side, roll = st["args"].get("side") or "same", st["args"].get("roll_deg")
    if base_pose is None and side == "same" and roll is None:
        return None
    return dict(base_pose=base_pose, side=side, roll_deg=roll)


def build_hpp(cp, gw, hpp=None, cmd=None):
    """set mode: plan the compiled plan's goal with the task's planner list (planners/select.plan_with; hpp) on the planning point world of the set `gw`.  -> cp (cp.hpp, cp.planner set).
    The HPP grasp mode takes a SIM world (hpp_problem.build_problem: "grasp mode needs the truth backend"), so the problem is built on geom_world.point_world(gw) (the set's midpoints, crate at its midpoint
    size): the set's widths do NOT enter the HPP clearances (MODEL gap, reported); the checks that read the set are the admission rows.  Raises schema.PlanRejected("planner", ...) carrying the planner's name
    (reason=hpp_no_path | grasp_unreachable | missing_card | hpp_error | hpp_unsupported_scene | capability | empty_region ...)."""
    import importlib
    GW = importlib.import_module("world_model.v2.backends.geom_world")
    from world_model.v2.core import base_box as BX
    from world_model.v2.core.types import PlanRefused
    from world_model.v2.planners import select as SEL
    hpp = dict(hpp or {})
    cmd = float(BX.ROUTE_CMD if cmd is None else cmd)                  # USER 2026-12-04 ("Always 0.1"): the route command (core/base_box.ROUTE_CMD)
    try:
        goal = goal_spec_of_plan(cp, gw)
        opts = dict(world=GW.point_world(gw), cmd=cmd, seed=int(hpp.get("seed", 0)), a_plan=hpp.get("a_plan"), timeout_s=hpp.get("timeout_s"), out_dir=hpp.get("out_dir"), grasp_plan=grasp_plan_of(cp),
                    clearance_world=GW.grown_scene_world(gw), load_margin_m=GW.load_margin(gw))   # USER 2026-12-15 "Both": the obstacles (HPP's problem and the tube's sweep) are the set's GROWN scene; the crate pose spread is load_margin; NO map-error scalar
        opts = {k: v for k, v in opts.items() if v is not None}
        try:
            plan, rec = SEL.plan_with(cp.task, [goal], opts=opts)
        except PlanRefused as e:                                        # keep the HPP name: the one refusal of a one-planner list is raised as itself
            rs = e.info.get("refusals") or []
            if len(rs) == 1:
                raise PlanRefused(rs[0]["reason"], **{"reason": rs[0]["stage"], **rs[0]["info"]}) from e      # a capability refusal has no info: its stage ("capability") is the name
            raise
        except HPP_UNBUILT as e:                                        # the exporter does not cover this scene yet (hpp_problem.build_problem raised)
            raise PlanRefused(f"hpp: the problem of task {cp.task!r} could not be built ({type(e).__name__}: {str(e)[:300]})", reason="hpp_unsupported_scene", detail=repr(e)[:600]) from e
        except RuntimeError as e:
            if str(e).startswith("hpp env unavailable"):
                raise PlanRefused(str(e), reason="hpp_error", detail=str(e)[:600]) from e
            raise
    except PlanRefused as e:
        raise S.PlanRejected("planner", [str(e), f"reason={e.info.get('reason')}"] + ([f"part={e.info['part']}"] if e.info.get("part") else [])) from e
    from world_model.v2.planners import hpp_planner as HPL
    pj = plan.provenance["problem"]
    parts = HPL.run(pj)                                                 # the solve just made: a cache hit (planners/hpp_planner.run); the part arrays hpp_static reads
    cp.hpp = dict(plan=plan, parts=parts, goal=goal, cmd=cmd, select=rec)
    cp.planner = dict(planner="hpp", key=(plan.provenance.get("meta") or {}).get("key"), cmd=cmd, grasp_plan=opts.get("grasp_plan"), a_plan=plan.provenance.get("a_plan"), problem=str(pj), goal_candidate=goal.provenance.get("candidate", {}).get("id"),
                      candidate_miss_m=goal.provenance.get("candidate_miss_m"), cached=(plan.provenance.get("meta") or {}).get("cached"), total_s=(plan.provenance.get("meta") or {}).get("total_s"))
    return cp


# ---- the fallback -------------------------------------------------------------------------------------------------------------------
def fallback_phases(kinds, ep):
    """phases run when the plan is refused (nothing has moved: the object is on its start support).  hold -> keep holding; let_go / set_down -> weld off + retreat of
    the claws (set_down = let_go here: already set down); retrace -> nothing to retrace.  [let_go] reproduces the default refuse phases (hold, then let go and retreat)."""
    ph, released = [("hold", 0.3)], False
    for k in kinds:
        if k in ("let_go", "set_down") and not released:
            ph += [("weld", False), ep.retreat_phase()]
            released = True
        elif k == "hold" and not released:
            ph += [("hold", 0.5)]
    return ph + [("hold", 0.5)]


# ---- Rule 2: is the probe set inside B? -------------------------------------------------------------------------------------------------
