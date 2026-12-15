"""runs/hpp_wb_smoke.py -- H5 smoke: an HPP grasp-mode solution of a box_stand world, timed by planners/hpp_plan, run in the sim through the
executor's ("wb_track", refs, T) phases (the base follows its SE2 reference while both arms track their joint references).  SIMULATION ONLY.

    PYTHONPATH=<worktree root> python -m world_model.v2.runs.hpp_wb_smoke --world 3 --solution-dir <dir with problem.json + workers/*/solution.json>
        [--cmd X] [--a-plan 1.0] [--out result.json]

The episode starts as HPP planned it: arms at travel_pose.TUCKED_Q, claws fully open (the claw state of the HPP approach parts,
backends/hpp_export.py), crate on the counter, welds off.  At the weld-on segment the claws close and the weld goes on at the planned grasp arms (ep.set_hold).
Prints per part: duration, base tracking error (p50 / p95 / max over the steps), arm tracking error (commanded vs measured joints, max), the first
violation of the episode, and in_R at the end.  A smoke: one world, no pass rule.

--probe 1 (USER 2026-11-30 "yes add the probe to HPP runs", decision rule "Yes, static rows"): after the weld-on, with the crate still on the counter,
the probe (backends/carry/probe.make_probe, method PROBE_METHOD, its MEASURED calibration) weighs it, its rest-pose rows on the planned grasp arms
(backends/hpp_static.rest_envelope).  Decision as runs/probe_run: a probe that ends "free" gives the interval; the static rows on the HPP plan's own
samples (backends/hpp_static.admit) admit it or refuse.  Admit: payload feedforward = the interval centre, lift / carry / place re-timed with the crate
acceleration a_plan = min(--a-plan, a_admit / sqrt 2) (MODEL: a per-axis world-frame bound gives at most sqrt 2 times it on a rotated robot-frame axis;
a_admit is a robot-frame per-axis box).  Otherwise refuse: ease off, let go in place, back away.  The episode starts with payload guess 0 (m_hat = 0,
as the probe's calibration runs).  The re-timed path is the same curve (the spline of the part is fixed; only s(t) changes), so the recheck holds.
--contents-kg X: the world with its hidden contents mass replaced (geometry and contents position as drawn).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import pathlib

import numpy as np

import world_model.v2.core.base_box as BX


def _limits(cmd):
    """(v_max, a_max, w_max, alpha_max) of the command box of `cmd` (core/base_box.box_of), the base_limits argument of hpp_plan.segments."""
    b = BX.box_of(cmd)
    return (b.v, b.a, b.w, b.alpha)


def load_solution(d):
    """the first complete worker solution under d (problem.json + workers/*/solution.json) -> {part: adapter-style part dict}."""
    from world_model.v2.planners import hpp_planner as HPL
    d = pathlib.Path(d)
    P = json.loads((d / "problem.json").read_text())
    for f in sorted(glob.glob(str(d / "workers" / "*" / "solution.json"))) + [str(d / "solution.json")]:
        if not pathlib.Path(f).exists():
            continue
        sol = json.loads(pathlib.Path(f).read_text())
        if all(n in sol.get("parts", {}) for n in ("P1", "P2", "P3")):
            return {n: {**{k: v for k, v in p.items() if k != "waypoints"}, "q": HPL._to_mujoco_order(np.asarray(p["waypoints"], float), P["mapping"]),
                        "hpp_q": np.asarray(p["waypoints"], float)} for n, p in sol["parts"].items()}, f
    raise FileNotFoundError(f"no complete solution under {d}")


def _probe(ep, a, w, seed, parts, segs):
    """weigh the crate (it is on the counter, both welds on) and decide.  -> dict(decision "admit" | "refuse", why, Theta, c_admit_max, admission, a_plan,
    segs (the re-timed segments when admitted), ...).  Refuse: the feedforward ramps to 0, the welds open, the claws back away."""
    from world_model.v2.backends import hpp_static as HS
    from world_model.v2.backends.carry import carry as CR
    from world_model.v2.backends.carry import probe as PR
    from world_model.v2.planners import hpp_plan as HP
    task = "box_stand"
    from world_model.v2.core import tasks as TK
    bt = TK.fixed_task(task)
    cal = PR.load_calib(PR.default_calib(PR.PROBE_METHOD), PR.PROBE_METHOD)["eps"]
    eps_lo, eps_free = float(cal["EPS_LO"]), float(cal["EPS_FREE"])
    fq = {sg.meta["part"]: sg.meta.get("full_q") for sg in segs if sg.meta.get("full_q") is not None}
    crate_rest, crate_end = np.asarray(fq["P1"][0][-7:], float), np.asarray(fq["P3"][-1][-7:], float)
    jg = parts["G2"]["q"][-1]
    ps, be = HS.path_samples({n: parts[n]["q"] for n in ("P1", "P2", "P3")}, w, crate_rest, crate_end, float(jg[2]))
    e = PR.empty_mass(bt)
    c_lo0, c_hi0 = PR.prior_contents(bt)
    cm = HS.c_admit_max(task, w, ps, be)
    rest = HS.rest_envelope(w, jg, be.R0, PR.interval_spec(bt, c_lo0, c_hi0))
    out = dict(method=PR.PROBE_METHOD, eps=dict(EPS_LO=eps_lo, EPS_FREE=eps_free, src=PR.default_calib(PR.PROBE_METHOD)), c_admit_max=cm,
               M_true=PR.true_mass(ep), rule="static rows on the HPP samples (backends/hpp_static), quasi-static; base yaw / crate angular acceleration not covered",
               samples=dict(n_per_part=HS.N_PER_PART, keys=len(ps.offs)), crate_R0_yaw_deg=round(float(np.degrees(np.arctan2(be.R0[1, 0], be.R0[0, 0]))), 3))
    with PR.rest_pose(rest, tag=f"hpp:{a.world}:nominal={a.nominal}:{src_tag(a)}:{np.asarray(jg, float).round(9).tobytes().hex()[:16]}"):
        pr = PR.make_probe(ep, bt, eps_lo, eps_free, rng=np.random.default_rng(seed), noise=True, adaptive=True)
        st0 = HS.admit(task, w, c_lo0, c_hi0, ps, be)
        if not st0["action"].startswith("refuse"):
            why = "no_probe_needed"
            pr.M_lo, pr.M_hi = e + c_lo0, e + c_hi0
        else:
            why = pr.run(M_stop=None if cm is None else e + cm)
    c_lo, c_hi = pr.M_lo - e, pr.M_hi - e
    out.update(why=why, Theta=[round(pr.M_lo, 4), round(pr.M_hi, 4)], theta_sound=bool(pr.M_lo - 1e-9 <= out["M_true"] <= pr.M_hi + 1e-9),
               rungs=len(pr.rungs), rung_records=CR._jsonable(pr.rungs), probe_track=dict(pr.track), guard_events=list(getattr(pr, "guard_events", [])), probe_viol=ep.track["viol"],
               u_read_max=round(float(getattr(pr, "u_read_max", 0.0)), 4))
    st = HS.admit(task, w, c_lo, c_hi, ps, be) if why in ("free", "no_probe_needed") else None
    out["admission"] = None if st is None else dict(action=st["action"], a_admit=st["a_admit"], u_nom=st["u_nom"], contents=[round(c_lo, 4), round(c_hi, 4)])
    print(f"probe: {why}, Theta {out['Theta']} kg (true {out['M_true']:.3f}), c_admit_max {cm}, admission {out['admission']}", flush=True)
    if st is None or st["a_admit"] is None:
        pr._ramp(0.0, 0.5)
        ep.run_phases([("hold", 0.3), ("weld", False), ("retreat", CR.RETREAT, 0.8), ("hold", 0.5)])   # the plain let-go retreat
        out.update(decision="refuse", segs=None)
        return out
    ep.set_belief(0.5 * (c_lo + c_hi))
    m_nom = ep.m_nom
    ep.ctl.mass = pr.m_ff
    pr._ramp(m_nom, 0.3)
    ep.run_phases([("hold", 0.4)])
    ep.ctl.mass = m_nom
    a_new = min(float(a.a_plan), float(st["a_admit"]) / np.sqrt(2.0))
    new, summ = HP.segments(parts, _limits(a.cmd), a_plan=a_new, cmd=a.cmd)
    assert [s.meta["part"] for s in new] == [s.meta["part"] for s in segs], "re-timed segments differ in order"
    out.update(decision="admit", a_plan=a_new, segs=new, timing={k: v for k, v in summ.items()})
    print(f"admitted: payload feedforward {m_nom:.3f} kg, crate a_plan {a_new:.3f} m/s^2", flush=True)
    return out


def src_tag(a):
    return pathlib.Path(a.solution_dir).name


def _video_recorder(ep, a):
    """wrap ep._step so every 1/fps s of sim time one frame is rendered from the room4 cameras named in a.video_cams (fixed lab cameras of
    perception/carry/plan_images, side by side).  Returns a finisher that writes the mp4 and returns dict(path, frames, fps, cams, size)."""
    import imageio
    import mujoco
    from world_model.v2.backends.carry import carry as CR
    from world_model.v2.perception.carry import plan_images as PI
    w, h = (int(v) for v in a.video_size.lower().split("x"))
    m = ep.m
    m.vis.global_.offwidth, m.vis.global_.offheight = max(w, m.vis.global_.offwidth), max(h, m.vis.global_.offheight)
    mujoco.mj_forward(m, ep.d)
    cams = {c["label"]: PI._look_free_camera(c["pos"], c["look_at"]) for c in PI.room4_cameras(m, ep.d, ep.world)}
    labels = [c.strip() for c in a.video_cams.split(",") if c.strip()]
    r = mujoco.Renderer(m, h, w)
    every = max(1, int(round(1.0 / (a.video_fps * CR.DT))))
    pathlib.Path(a.video).parent.mkdir(parents=True, exist_ok=True)
    wr = imageio.get_writer(a.video, fps=a.video_fps, codec="libx264", quality=7, macro_block_size=8)
    n = [0]
    step0 = ep._step

    def grab():
        imgs = []
        for lab in labels:
            r.update_scene(ep.d, camera=cams[lab])
            imgs.append(r.render().copy())
        wr.append_data(np.concatenate(imgs, axis=1))
        n[0] += 1

    def step():
        step0()
        if ep.k % every == 0:
            grab()

    ep._step = step
    grab()

    def finish():
        ep._step = step0
        wr.close()
        r.close()
        return dict(path=str(a.video), frames=n[0], fps=a.video_fps, cams=labels, size=[w, h], every_steps=every)
    return finish


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", type=int, default=3)
    ap.add_argument("--nominal", type=int, default=0)
    ap.add_argument("--solution-dir", required=True)
    ap.add_argument("--cmd", type=float, required=True, help="base command x of core/base_box.box_of (no default)")
    ap.add_argument("--a-plan", type=float, default=1.0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--video", default=None, help="mp4 path: render the run from room cameras (CPU rendering: run with MUJOCO_GL unset / osmesa)")
    ap.add_argument("--video-fps", type=int, default=30)
    ap.add_argument("--video-size", default="960x540", help="per camera, WxH")
    ap.add_argument("--video-cams", default="room_left,room_right", help="room4 camera labels (room_front, room_left, room_back, room_right), side by side")
    ap.add_argument("--probe", type=int, default=0, help="1 = weigh the crate after the grasp and admit / refuse on the static rows (USER 2026-11-30)")
    ap.add_argument("--contents-kg", type=float, default=None, help="replace the world's hidden contents mass [kg]")
    ap.add_argument("--recheck", type=int, default=1, help="1: the timed path's coal recheck (USER 2026-11-29 'yes to 1'); its verdict is printed, the sim runs anyway")
    a = ap.parse_args(argv)
    from world_model.v2.backends.carry import carry as CR
    from world_model.v2.core import tasks as TK
    from world_model.v2.envs.table_behind.worlds import behind_world
    from world_model.v2.robots.nero_arm import travel_pose as TP
    from world_model.v2.planners import hpp_plan as HP
    seed, w = behind_world("box_stand", a.world, nominal=bool(a.nominal))
    if a.contents_kg is not None:
        from dataclasses import replace
        w = replace(w, contents_kg=float(a.contents_kg))
    parts, src = load_solution(a.solution_dir)
    print(f"solution {src}", flush=True)
    segs, summ = HP.segments(parts, _limits(a.cmd), a_plan=a.a_plan, cmd=a.cmd)
    rc = None
    if a.recheck:
        from world_model.v2.core.types import PlanRefused
        from world_model.v2.planners import hpp_planner as HPL
        d = pathlib.Path(a.solution_dir)
        P = json.loads((d / "problem.json").read_text())
        rj = pathlib.Path(a.out).with_suffix(".recheck.json") if a.out else pathlib.Path(os.environ.get("TMPDIR", ".")) / "hpp_wb_recheck.json"
        try:
            res = HPL.recheck(d / "problem.json", src, HP.recheck_rows(segs, P["mapping"]), rj)
            rc = dict(ok=True, parts={n: dict(ok=v["ok"], n=v["stats"]["n_samples"], min_grown=v["stats"]["min_grown_pair_real_clearance_m"])
                                      for n, v in res["parts"].items()})
        except PlanRefused as e:
            rc = dict(ok=False, reason=e.info.get("reason"), detail=str(e)[:600])
        print(f"recheck {rc}", flush=True)
    kw = dict(m_hat=0.0) if a.probe else {}
    ep = CR.CarryEpisode(w, base="swerve", goal_support="counter2", start="free", hold_q=TP.tucked_q(), claw_open=1.0, **kw)
    out = dict(world=a.world, solution=src, base_cmd=a.cmd, a_plan=a.a_plan, parts={}, recheck=rc, contents_kg=float(w.contents_kg))
    vid = _video_recorder(ep, a) if a.video else None
    p0 = ep.sb.pose()
    print(f"start base pose {np.round(p0, 4).tolist()} vs planned {np.round(parts[[n for n in HP.ORDER if n in parts][0]]['q'][0, :3], 4).tolist()}", flush=True)
    i_seg = -1
    while i_seg + 1 < len(segs):
        i_seg += 1
        sg = segs[i_seg]
        part = sg.meta["part"]
        if part == "weld_on":
            jg = parts["G2"]["q"][-1]
            ep.run_phases([("claw", 0.0, None)])
            ep.set_hold({"left": jg[4:11], "right": jg[11:18]})
            print("weld on", flush=True)
            if a.probe:
                pres = _probe(ep, a, w, seed, parts, segs)
                out["probe"] = {k: v for k, v in pres.items() if k not in ("segs", "timing")}
                if pres["decision"] != "admit":
                    ok, why = ep.in_R()
                    out["probe"]["refuse_end_in_R"] = [ok, why]
                    print(f"refused after the probe: in_R {ok} {why}", flush=True)
                    break
                segs, summ = pres["segs"], pres["timing"]
            continue
        if part == "release":
            ep.run_phases([("weld", False)])
            continue
        n0 = len(getattr(ep, "base_log", []))
        k0 = ep.k
        qerr = []

        def branch(ep_, t_rel, qerr=qerr):
            for s in ("left", "right"):
                qerr.append(float(np.abs(ep_.d.qpos[ep_.addr[s]] - ep_._cmd(s, ep_.k * CR.DT)).max()))
        ep.run_phases(sg.meta["phases"], branch=branch)
        blog = getattr(ep, "base_log", [])
        bl = blog[n0] if len(blog) > n0 else None
        rec = dict(T=sg.t1, steps=ep.k - k0, timing={k: v for k, v in summ[part].items() if k != "limits"},
                   base=bl,
                   arm_err_rad_max_sampled=max(qerr) if qerr else None, viol=ep.track["viol"])
        out["parts"][part] = rec
        b = rec["base"]
        print(f"{part}: T {sg.t1:.2f} s, base err p95 {1e3 * b['pos_err_m']['p95']:.1f} mm max {1e3 * b['pos_err_m']['max']:.1f} mm, yaw max "
              f"{b['yaw_err_deg']['max']:.2f} deg; arm |q - q_cmd| max (every 0.25 s) {rec['arm_err_rad_max_sampled']}; first viol {ep.track['viol']}"
              if b else f"{part}: T {sg.t1:.2f} s (still)", flush=True)
    ep.run_phases([("hold", 0.5)])
    if vid is not None:
        out["video"] = vid()
        print(f"video {out['video']}", flush=True)
    ok, why = ep.in_R()
    out.update(in_R=ok, R_fail=why, viol=ep.track["viol"], viol_all=ep.track["viol_all"])
    print(f"end: in_R {ok} {why}; first viol {ep.track['viol']}; viol kinds {sorted(ep.track['viol_all'])}", flush=True)
    if a.out:
        pathlib.Path(a.out).write_text(json.dumps(out, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
