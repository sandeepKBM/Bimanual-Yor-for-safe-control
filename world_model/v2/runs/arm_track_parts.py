"""runs/arm_track_parts.py -- the arm tracking deviation per HPP part and per arm speed scale, at every control step (USER 2026-12-15 "Measure + limit").  SIMULATION ONLY, CPU (--no-video).

  python -m world_model.v2.runs.arm_track_parts --world 3 --nominal 0 --solution-dir <hpp solution dir> --scale 0.5 --out-dir <dir>

One run = one world, one arm speed scale k, the whole plan G0..P3 with the tube OFF (the plan's own box; the planner refuses P2 with the tube on, USER ruling "for measurement you may run parts with the tube off").  The scale k multiplies the arm
joint velocity limit AND the arm joint acceleration limit of TOPP-RA (planners/path_timing.vlim() and QDD_MAX, patched here for the run only; planners/hpp_plan.limits reads them) on every part.  Nothing in the planner is edited.
k = 1 is the plan as the planner times it today.  The run follows runs/hpp_wb_smoke (same world, same solution_world_mismatch guard, same episode); the deviation sampler is backends/arm_dev_sampler (every control step).
Output: <out-dir>/<tag>.json (per part summary + sampled distances) and <tag>.npz (per-step arrays).
"""
from __future__ import annotations

import argparse
import json
import pathlib
import time

import numpy as np


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="box_stand")
    ap.add_argument("--world", type=int, required=True)
    ap.add_argument("--nominal", type=int, default=0)
    ap.add_argument("--solution-dir", required=True)
    ap.add_argument("--cmd", type=float, default=0.1)
    ap.add_argument("--a-plan", type=float, default=1.0)
    ap.add_argument("--scale", type=float, default=1.0, help="k: arm joint velocity and acceleration limits of TOPP-RA x k (every part)")
    ap.add_argument("--acc-scale", type=float, default=None, help="override: the acceleration limit x this (default = --scale); the cause tests use it")
    ap.add_argument("--vel-scale", type=float, default=None, help="override: the velocity limit x this (default = --scale)")
    ap.add_argument("--stop-after", default=None)
    ap.add_argument("--dist-every", type=int, default=10, help="distances to static geoms / crate every this many control steps (plus at every running max)")
    ap.add_argument("--crate", type=int, default=0, help="1 = also log, at every control step of P1 / P2 / P3, the crate-corner deviation from the planned crate pose (backends/arm_dev_sampler.crate_dev)")
    ap.add_argument("--contents-kg", type=float, default=None, help="CAUSE TEST: replace the world's hidden contents mass [kg]")
    ap.add_argument("--weld-solref", default=None, help="CAUSE TEST: the weld equality's solref 'timeconst,dampratio' (CarryEpisode weld_solref); default the episode's own")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tag", default=None)
    a = ap.parse_args(argv)
    t_wall = time.time()
    from world_model.v2.backends import arm_dev_sampler as AS
    from world_model.v2.backends.carry import carry as CR
    from world_model.v2.core.types import PlanRefused
    from world_model.v2.envs.table_behind.worlds import behind_world
    from world_model.v2.planners import hpp_plan as HP
    from world_model.v2.planners import path_timing as PT
    from world_model.v2.robots.nero_arm import travel_pose as TP
    from world_model.v2.runs import hpp_wb_smoke as SM
    kv = a.scale if a.vel_scale is None else a.vel_scale
    ka = a.scale if a.acc_scale is None else a.acc_scale
    v0, q0 = PT.vlim, PT.QDD_MAX
    PT.vlim = lambda: v0() * kv                                    # the planner reads PT.vlim() and PT.QDD_MAX at call time (planners/hpp_plan.limits)
    PT.QDD_MAX = q0 * ka
    tag = a.tag or f"{'nom' if a.nominal else 'dr'}{a.world}_s{a.scale:g}"
    out_dir = pathlib.Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seed, w = behind_world(a.task, a.world, nominal=bool(a.nominal))
    if a.contents_kg is not None:
        from dataclasses import replace
        w = replace(w, contents_kg=float(a.contents_kg))
    parts, src = SM.load_solution(a.solution_dir)
    segs, summ = HP.segments(parts, SM._limits(a.cmd, a.task, None), a_plan=a.a_plan, cmd=a.cmd)
    kw = {} if a.weld_solref is None else dict(weld_solref=tuple(float(x) for x in a.weld_solref.split(",")))
    ep = CR.CarryEpisode(w, base="swerve", goal_support="counter2", start="free", hold_q=TP.tucked_q(), claw_open=1.0, **kw)
    out = dict(tag=tag, task=a.task, world=a.world, nominal=a.nominal, solution=src, cmd=a.cmd, scale=a.scale, vel_scale=kv, acc_scale=ka, vlim_rad_s=[float(x) for x in v0()], qdd_max=float(q0),
               jpath_speed_frac=float(PT.JPATH_SPEED_FRAC), parts={}, contents_kg=float(w.contents_kg), weld_solref=a.weld_solref)
    try:
        SM.check_world(a.solution_dir, ep, task=a.task)
    except PlanRefused as e:
        out.update(refused=e.info.get("reason"), detail=str(e)[:500])
        (out_dir / f"{tag}.json").write_text(json.dumps(out, indent=1, default=str))
        print(f"EXIT 3 REFUSED {e.info.get('reason')}", flush=True)
        return 3
    smp = AS.ArmDevSampler(ep, dist_every=a.dist_every, crate=bool(a.crate))
    ep.step_hooks.append(smp.hook)
    for sg in segs:
        part = sg.meta["part"]
        if part == "weld_on":
            jg = parts["G2"]["q"][-1]
            ep.run_phases([("claw", 0.0, None)])
            ep.set_hold({"left": jg[4:11], "right": jg[11:18]})
            continue
        if part == "release":
            ep.run_phases([("weld", False)])
            continue
        smp.part, smp.t_start = None, ep.k * CR.DT
        smp.part = part
        k0 = ep.k
        ep.run_phases(sg.meta["phases"])
        smp.part = None
        rec = dict(T_plan=float(sg.t1), steps=ep.k - k0, summary=smp.part_summary(part), crate=smp.crate_summary(part), timing={k: v for k, v in summ[part].items() if k in ("T", "n_knots", "lim_v", "lim_a", "ratio_v_max", "ratio_a_max")}, viol=ep.track["viol"])
        out["parts"][part] = rec
        s = rec["summary"]
        if s:
            print(f"{tag} {part}: T {sg.t1:.2f} s dev max {1e3 * s['dev_max_m']:.2f} mm p95 {1e3 * s['dev_p95_m']:.2f} at t {s['t_at_max']:.2f} {s['geom_at_max']}; qerr {s['qerr_max_rad']:.4f} rad ref vel {s['ref_vel_max']:.2f} acc {s['ref_acc_max']:.1f} "
                  f"tau_ratio {s['tau_ratio_max']:.2f} qd_ratio {s['qd_ratio_max']:.2f}; viol {ep.track['viol']}", flush=True)
        c = rec["crate"]
        if c:
            print(f"{tag} {part}: CRATE corner dev max {1e3 * c['dev_max_m']:.2f} mm p50 {1e3 * c['dev_p50_m']:.2f} at t {c['t_at_max']:.2f} (t0 {1e3 * c['dev_at_t0_m']:.2f}) {c['geom_at_max']} corner {c['corner_at_max']} weld {c['side_at_max']}; "
                  f"trans {1e3 * c['trans_at_max_m']:.2f} mm rot about grip axis {c['rot_axis_deg_at_max']:.3f} deg across {c['rot_perp_deg_at_max']:.3f} deg; arm geom dev there {1e3 * c['arm_dev_at_max_m']:.2f} mm; split: arm {1e3 * c['armpart_at_max_m']:.2f} weld {1e3 * c['weldpart_at_max_m']:.2f} mm", flush=True)
        if a.stop_after and part == a.stop_after:
            break
    ep.run_phases([("hold", 0.5)])
    ok, why = ep.in_R()
    out.update(in_R=bool(ok), R_fail=why, viol=ep.track["viol"], viol_all=sorted(ep.track["viol_all"]), samples=smp.samples, wall_s=round(time.time() - t_wall, 1))
    (out_dir / f"{tag}.json").write_text(json.dumps(out, indent=1, default=str))
    np.savez_compressed(out_dir / f"{tag}.npz", **smp.arrays())
    print(f"{tag} end: in_R {ok} {why}; viol {ep.track['viol']}; wall {out['wall_s']} s\nEXIT 0", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
