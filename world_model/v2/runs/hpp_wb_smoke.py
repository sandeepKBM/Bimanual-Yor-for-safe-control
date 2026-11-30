"""runs/hpp_wb_smoke.py -- H5 smoke: an HPP grasp-mode solution of a box_bookcase world, timed by planners/hpp_plan, run in the sim through the
executor's ("wb_track", refs, T) phases (the base follows its SE2 reference while both arms track their joint references).  SIMULATION ONLY.

    PYTHONPATH=<worktree root> python -m world_model.v2.runs.hpp_wb_smoke --world 3 --solution-dir <dir with problem.json + workers/*/solution.json>
        [--level L1] [--a-plan 1.0] [--out result.json]

The episode starts as HPP planned it: arms at approach.TUCKED_Q, claws at the hold opening carry.HOLD_FINGER (the opening the HPP claws are frozen
at, backends/hpp_export.py), crate on the counter, welds off.  At the weld-on segment the grasp closes at the planned grasp arms (ep.set_hold).
Prints per part: duration, base tracking error (p50 / p95 / max over the steps), arm tracking error (commanded vs measured joints, max), the first
violation of the episode, and in_R at the end.  A smoke: one world, no pass rule.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import pathlib

import numpy as np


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
    ap.add_argument("--level", default="L1")
    ap.add_argument("--a-plan", type=float, default=1.0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--video", default=None, help="mp4 path: render the run from room cameras (CPU rendering: run with MUJOCO_GL unset / osmesa)")
    ap.add_argument("--video-fps", type=int, default=30)
    ap.add_argument("--video-size", default="960x540", help="per camera, WxH")
    ap.add_argument("--video-cams", default="room_left,room_right", help="room4 camera labels (room_front, room_left, room_back, room_right), side by side")
    ap.add_argument("--recheck", type=int, default=1, help="1: the timed path's coal recheck (USER 2026-11-29 'yes to 1'); its verdict is printed, the sim runs anyway")
    a = ap.parse_args(argv)
    from world_model.v2.backends import base_sweep as BSW
    from world_model.v2.backends.carry import carry as CR
    from world_model.v2.envs.table_behind.worlds import behind_world
    from world_model.v2.planners import approach as AP
    from world_model.v2.planners import hpp_plan as HP
    _, w = behind_world("box_bookcase", a.world, nominal=bool(a.nominal))
    parts, src = load_solution(a.solution_dir)
    print(f"solution {src}", flush=True)
    segs, summ = HP.segments(parts, BSW.levels()[a.level], a_plan=a.a_plan, level=a.level)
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
    ep = CR.CarryEpisode(w, base="swerve", goal_support="bookcase_l1", start="free", hold_q=AP.tucked_q(), claw_open=CR.HOLD_FINGER)
    out = dict(world=a.world, solution=src, level=a.level, a_plan=a.a_plan, parts={}, recheck=rc)
    vid = _video_recorder(ep, a) if a.video else None
    p0 = ep.sb.pose()
    print(f"start base pose {np.round(p0, 4).tolist()} vs planned {np.round(parts[[n for n in HP.ORDER if n in parts][0]]['q'][0, :3], 4).tolist()}", flush=True)
    for sg in segs:
        part = sg.meta["part"]
        if part == "weld_on":
            jg = parts["G2"]["q"][-1]
            ep.set_hold({"left": jg[4:11], "right": jg[11:18]})
            print("weld on", flush=True)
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
