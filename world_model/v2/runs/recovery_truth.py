"""runs/recovery_truth.py -- which recoveries of a stored HPP carry plan pass the Rule 1 rows (USER 2026-12-17: "like a service", opt-in; the CLI is the service).  SIMULATION ONLY.

    python -m world_model.v2.runs.recovery_truth --task box_stand --world N [--nominal 0|1] --solution-dir D --cmd X [--tube 0|1] [--a-plan A] [--a-recovery A]
        [--contents LO HI] [--recheck off|run|stored:PATH] --out DIR

Input: the same solution folder, world and base command as runs/hpp_wb_smoke (load_solution, _limits; --tube 1 attaches the tube as it does).  The plan is timed with hpp_plan.time_part
at a_plan, wrapped in planners/hpp_recovery.HppPlan, and handed to backends/rule1_hpp.evaluate as plain data with every recovery skill of proposer/schema.RECOVERY_SKILLS as a
candidate on every carry part (the RecoveryGoal of hpp_recovery.skill_goal).  It reads the solution folder and writes only to --out.  Nothing is chosen, armed or run in the sim.

Numbers (each recorded in the output's assumptions with its source):
  a_plan      the plan's recorded a_plan (plan_meta.json, problem.json, solution.json _meta, in that order); none recorded -> planners/hpp_planner.A_PLAN_DEFAULT (USER 2026-12-04, the
              planner's default when the task names none; s7b ran at it); --a-plan overrides
  a_recovery  carry.A_BACKUP (ASSUMED there); --a-recovery overrides
  contents    the task's prior contents interval (backends/carry/probe.prior_contents); --contents overrides [kg of contents]
  recheck     off: the collision row is MISSING (no candidate is possible); run: planners/hpp_planner.recheck on the timed parts (a LOCAL HPP server subprocess, needs the HPP env);
              stored:PATH: a recheck record written earlier for the same solution and timing (summary or raw form; not bound to the solution by hash: the caller's responsibility)
The world is taken as the one the solution was planned for (hpp_wb_smoke.check_world is not run: it needs a sim episode).
"""
from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np

STATUS_ORDER = ("pass", "missing", "fail")


def plan_a_plan(solution_dir):
    """the a_plan the plan was timed with -> (value, source): plan_meta.json, problem.json, solution.json _meta, else hpp_planner.A_PLAN_DEFAULT."""
    from world_model.v2.planners import hpp_planner as HPL
    d = pathlib.Path(solution_dir)
    for name, get in (("plan_meta.json", lambda j: j.get("a_plan")), ("problem.json", lambda j: j.get("a_plan")), ("solution.json", lambda j: (j.get("_meta") or {}).get("a_plan"))):
        f = d / name
        if f.exists():
            v = get(json.loads(f.read_text()))
            if v is not None:
                return float(v), f"{f} a_plan"
    return float(HPL.A_PLAN_DEFAULT), "planners/hpp_planner.A_PLAN_DEFAULT (USER 2026-12-04): the solution folder records no a_plan"


def path_data(hplan, sol, *, recheck, crate_rest, crate_end, base_yaw_grasp):
    """HppPathData (the plain dict backends/rule1_hpp reads) of an HppPlan: per carry part on the DT grid t, s_t, q18 (base x y yaw, lift, left 7, right 7), the clock refs
    (y_d, y_dd, lim_a, and lim_a_t on a tube part), T; static_q = the solution's own waypoint rows; crate poses; recheck; the shared numbers."""
    from world_model.v2.planners import hpp_plan as HP
    from world_model.v2.planners import hpp_recovery as HR
    parts = {}
    for n in HP.CARRY_PARTS:
        tp = hplan.parts[n]
        m = len(tp.t)
        q18 = np.hstack([np.asarray(tp.base, float), np.full((m, 1), float(tp.lift)), np.asarray(tp.left, float), np.asarray(tp.right, float)])
        rf = HP.wb_refs(tp)
        refs = dict(y_d=rf["y_d"], y_dd=rf["y_dd"], lim_a=rf["lim_a"])
        if "lim_a_t" in rf:
            refs["lim_a_t"] = rf["lim_a_t"]
        parts[n] = dict(T=float(tp.T), t=np.asarray(tp.t, float), s_t=np.asarray(tp.s_t, float), q18=q18, refs=refs)
    return dict(plan_key=hplan.plan_key(), parts=parts, static_q={n: np.asarray(sol[n]["q"], float) for n in HP.CARRY_PARTS}, crate_rest=np.asarray(crate_rest, float),
                crate_end=np.asarray(crate_end, float), base_yaw_grasp=float(base_yaw_grasp), recheck=recheck, motion_key_s=HR.MOTION_KEY_S, ratio_tol=HP.RATIO_TOL,
                a_plan=float(hplan.a_plan), a_recovery=float(hplan.a_recovery), start_support=hplan.start_support, goal_support=hplan.goal_support)


def recover_fn(hplan):
    """recover(part, s_end, goal JSON) -> the plan_recovery summary (backends/rule1_hpp's injected planner call)."""
    from world_model.v2.planners import hpp_recovery as HR

    def recover(part, s, goal):
        return hplan.plan_recovery(HR.BranchState(part, s), HR.RecoveryGoal.from_json(goal)).summary()
    return recover


def candidates(start_support, goal_support, skills=None):
    """{seg: [(skill, RecoveryGoal JSON | None)]} for every carry part and every recovery skill (proposer/schema.RECOVERY_SKILLS), plus {seg: {skill: why}} for skills not covered."""
    from world_model.v2.backends import hpp_static as HS
    from world_model.v2.core.types import PlanRefused
    from world_model.v2.planners import hpp_recovery as HR
    from world_model.v2.proposer import schema as S
    out, nc = {}, {}
    for seg, P in HS.SEGS:
        out[seg], nc[seg] = [], {}
        for sk in (skills or S.RECOVERY_SKILLS):
            try:
                g = HR.skill_goal(sk, P, start_support, goal_support)
            except PlanRefused as e:
                nc[seg][sk] = str(e)
                continue
            out[seg].append((sk, None if g is None else g.to_json()))
    return out, nc


def build(task, world, solution_dir, cmd, *, tube=False, a_plan=None, a_recovery=None, recheck="off", recheck_out=None, log=print):
    """the solution -> (Ctx inputs: static, data, recover, hplan, assumptions).  See the module doc for the numbers."""
    from world_model.v2.backends.carry import carry as CR
    from world_model.v2.core import tasks as TK
    from world_model.v2.planners import hpp_plan as HP
    from world_model.v2.planners import hpp_recovery as HR
    from world_model.v2.runs import hpp_wb_smoke as WS
    parts, src = WS.load_solution(solution_dir)
    if tube:
        from world_model.v2.backends import base_sweep as BSW
        from world_model.v2.planners import tube_attach as TA
        TA.attach_tubes(parts, BSW, world, task, WS._box(cmd, task)[0], 0.0, log=log)      # the one tube attach (as runs/hpp_wb_smoke)
    a_src = "--a-plan"
    if a_plan is None:
        a_plan, a_src = plan_a_plan(solution_dir)
    a_rec, r_src = (float(a_recovery), "--a-recovery") if a_recovery is not None else (float(CR.A_BACKUP), "carry.A_BACKUP (ASSUMED there)")
    lim = WS._limits(cmd, task)
    td = TK.task(task)
    tps = {n: HP.time_part(parts[n], n, lim, a_plan=a_plan, cmd=cmd) for n in HP.CARRY_PARTS}
    crate_rest, crate_end = np.asarray(tps["P1"].full_q[0][-7:], float), np.asarray(tps["P3"].full_q[-1][-7:], float)
    rc, rc_src = None, "off: no recheck record, the collision row is MISSING"
    if recheck == "run":
        from world_model.v2.core.types import PlanRefused
        from world_model.v2.planners import hpp_planner as HPL
        d = pathlib.Path(solution_dir)
        segs, _ = HP.segments(parts, lim, a_plan=a_plan, cmd=cmd)
        P = json.loads((d / "problem.json").read_text())
        rows = {n: v for n, v in HP.recheck_rows(segs, P["mapping"]).items() if n in HP.CARRY_PARTS}
        try:
            res = HPL.recheck(d / "problem.json", src, rows, pathlib.Path(recheck_out))
            rc = dict(ok=True, parts={n: dict(ok=v["ok"], n=v["stats"]["n_samples"], min_grown=v["stats"]["min_grown_pair_real_clearance_m"]) for n, v in res["parts"].items()})
        except PlanRefused as e:
            rc = dict(ok=False, reason=e.info.get("reason"), detail=str(e)[:600], parts=e.info.get("parts") or {})
        rc_src = f"run: planners/hpp_planner.recheck at a_plan {a_plan} -> {recheck_out}"
    elif recheck.startswith("stored:"):
        f = pathlib.Path(recheck.split(":", 1)[1])
        rc, rc_src = json.loads(f.read_text()), f"stored: {f} (not bound to the solution by hash)"
        rc = rc.get("recheck", rc) if "parts" not in rc else rc
    elif recheck != "off":
        raise ValueError(f"--recheck must be off, run or stored:PATH, got {recheck!r}")
    hplan = HR.HppPlan(tps, lim, cmd, a_plan, a_recovery=a_rec, start_support=td.start_support, goal_support=td.goal_support, crate_rest_xy=crate_rest[:2], crate_end_xy=crate_end[:2],
                       solution_bytes=pathlib.Path(src).read_bytes(), recheck=rc)
    static = dict(static_q={n: parts[n]["q"] for n in HP.CARRY_PARTS}, crate_rest=crate_rest, crate_end=crate_end, base_yaw_grasp=float(parts["G2"]["q"][-1][2]))
    data = path_data(hplan, parts, recheck=rc, crate_rest=crate_rest, crate_end=crate_end, base_yaw_grasp=static["base_yaw_grasp"])
    ass = dict(solution=str(src), base_cmd=dict(value=cmd, tag="ASSUMED", src="--cmd"), base_limits=dict(value=list(lim), tag="MEASURED", src="runs/hpp_wb_smoke._limits (base_kino_caps.plan_box)"),
               a_plan=dict(value=float(a_plan), tag="USER 2026-12-04" if a_src.startswith("planners/") else "RECORDED", src=a_src),
               a_recovery=dict(value=a_rec, tag="ASSUMED", src=r_src), recheck=rc_src, tube=bool(tube),
               world="the world the solution was planned for (hpp_wb_smoke.check_world not run)")
    return static, data, recover_fn(hplan), hplan, ass


def table(res, not_covered=None) -> str:
    lines = [f"{'part':<10} {'skill':<9} {'motion':<8} {'landing':<8} {'possible':<9} {'guarantee':<9} {'first_fail_t':>12}  first failing row"]
    for seg, p in res["parts"].items():
        for c in p["candidates"]:
            why = ""
            fb = next((b for b in c["per_branch"] if b["possible"] != "pass"), None)
            if fb is not None and fb["failing"]:
                f0 = fb["failing"][0]
                why = f"{f0.get('row') or f0.get('name')}: {(f0.get('why') or '')[:110]}"
            ft = "" if c["first_fail_t"] is None else f"{c['first_fail_t']:.2f}"
            lines.append(f"{seg + '/' + p['part']:<10} {c['skill']:<9} {c['motion']:<8} {c['landing']:<8} {c['possible']:<9} {c['guarantee']:<9} {ft:>12}  {why}")
        for sk, why in ((not_covered or {}).get(seg) or {}).items():
            lines.append(f"{seg + '/' + p['part']:<10} {sk:<9} {'-':<8} {'-':<8} {'n/c':<9} {'-':<9} {'':>12}  {why[:110]}")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--task", default="box_stand")
    ap.add_argument("--world", type=int, required=True)
    ap.add_argument("--nominal", type=int, default=0)
    ap.add_argument("--solution-dir", required=True)
    ap.add_argument("--cmd", type=float, required=True, help="base command x of core/base_box.box_of (no default)")
    ap.add_argument("--tube", type=int, default=0, help="1 = attach the STELA-style tube to G0 / P2 as runs/hpp_wb_smoke --tube 1")
    ap.add_argument("--a-plan", type=float, default=None, help="override the plan's recorded a_plan")
    ap.add_argument("--a-recovery", type=float, default=None, help="override carry.A_BACKUP for the recovery pieces")
    ap.add_argument("--contents", type=float, nargs=2, default=None, metavar=("LO", "HI"), help="contents mass interval [kg] (default: the task prior)")
    ap.add_argument("--recheck", default="off", help="off | run | stored:PATH (module doc)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    from world_model.v2.backends import rule1_hpp as R
    from world_model.v2.backends.carry import probe as PR
    from world_model.v2.core import tasks as TK
    from world_model.v2.envs.table_behind.worlds import behind_world
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    _, w = behind_world(a.task, a.world, nominal=bool(a.nominal))
    static, data, recover, hplan, ass = build(a.task, w, a.solution_dir, a.cmd, tube=bool(a.tube), a_plan=a.a_plan, a_recovery=a.a_recovery, recheck=a.recheck,
                                              recheck_out=out / f"recheck_w{a.world}.json", log=lambda t_: print(t_, flush=True))
    bt = TK.fixed_task(a.task)
    em = PR.empty_mass(bt)
    c_lo, c_hi = (float(v) for v in (a.contents if a.contents else PR.prior_contents(bt)))
    ass["contents"] = dict(value=[c_lo, c_hi], src="--contents" if a.contents else "backends/carry/probe.prior_contents (the task prior)")
    ctx = R.Ctx(a.task, w, static, data, recover)
    cands, nc = candidates(hplan.start_support, hplan.goal_support)
    res = R.evaluate(ctx, cands, (em + c_lo, em + c_hi), assumptions=ass)
    res.update(world=a.world, nominal=bool(a.nominal), not_covered_skills=nc)
    f = out / f"recovery_truth_{a.task}_w{a.world}.json"
    f.write_text(json.dumps(res, indent=1, default=lambda o: o.tolist() if isinstance(o, np.ndarray) else (o.item() if isinstance(o, np.generic) else repr(o))))
    print(f"{a.task} world {a.world}: contents [{c_lo:.3f}, {c_hi:.3f}] kg, a_plan {res['a_plan']:.3f} ({ass['a_plan']['src']}), a_recovery {res['a_recovery']:.3f}, "
          f"plan {res['plan']['action']} (a_admit {res['plan']['a_admit']}, u_nom {res['plan']['u_nom']}), still u {res['still']['u_max']:.3f}, recheck: {ass['recheck']}, "
          f"{res['n_keys']} keys, wall {res['wall_s']} s", flush=True)
    print(table(res, nc), flush=True)
    print(f"wrote {f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
