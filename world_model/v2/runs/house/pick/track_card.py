"""pick/track_card.py -- in-process harness for the teleop object tracker (FoundationPose after a pick scan).  SIMULATION ONLY; GPU: the one the caller holds a lock on.

    CUDA_VISIBLE_DEVICES=3 MUJOCO_GL=egl python -m world_model.v2.runs.house.pick.track_card --mode card --gpu 3 --out <dir>
    modes:  card   scan -> onboard -> n_static frames at rest -> n_motion frames while the head moves (lift sweep + small base yaw / sway) -> error card vs sim truth
            nudge  card-style scan, then the bottle is moved by --nudge-cm after the scan: does the box follow, does the scan go stale
            pick   scan -> onboard -> select the target (--label) -> run the pick to HOLD / FAILED -> outcome

Same PickLink / PickSession / sim ticks as the web server runs, minus the shield and the web layer.  The error card compares the tracker's centroid displacement since the scan with the
rigid motion of the scan centroid attached to the prop body (sim truth, read by this evaluator only; the tracker never sees it).  The base pose the camera uses is the sim's truth pose
(the teleop server has no estimator), so the card is the tracker's visual error, without a base-pose estimate error.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("MUJOCO_GL", "egl")


def pct(x, q):
    return float(np.percentile(x, q)) if len(x) else None


def stats(x):
    x = np.asarray(x, float)
    return dict(n=int(len(x)), p50=pct(x, 50), p95=pct(x, 95), max=float(x.max()) if len(x) else None)


class Rig:
    def __init__(self, gpu, label_target="bottle", seed=0, n_fuse=5, track=True, nof_steps=None, model="nof"):
        from world_model.v2.core.config import override
        self._ov = override(arms="nero")
        self._ov.__enter__()
        from world_model.v2.backends.house.teleop import sim as S
        from world_model.v2.backends.house.teleop.web import pick_link as PLK
        from world_model.v2.executor.house.pick import session as SE
        from world_model.v2.runs.house.pick import smoke as SM
        self.S, self.PLK = S, PLK
        t0 = time.time()
        self.sim = S.TeleopSim("h5", with_people=False, task="pick", pick_props="default", seed=seed, pick_table="off")
        self.sim.teleport_standoff("worktop")
        for _ in range(25):
            self.sim.tick(S.Cmd())
        self.build_s = time.time() - t0
        self.ps = SE.PickSession(planner="rule", backend="mock", mock_labels=SM.LABELS, seed=seed, n_fuse=n_fuse, log=lambda m: print(f"[pick] {m}", flush=True))
        self.feed = None
        self.pack = None
        if track:
            from world_model.v2.executor.house.pick import track_feed as TF
            from world_model.v2.perception.house.foundation import obj_tracker as OT
            from world_model.v2.perception.house.foundation.pose_fp import FPConfig
            self.feed = TF.TrackFeed(FPConfig(gpu=gpu), cfg=OT.TrackCfg(nof_steps=nof_steps, model=model), eval_truth=self.truth, log=lambda m: print(f"[track] {m}", flush=True)).attach(self.sim)
            t0 = time.time()
            self.feed.wait_ready()
            self.ready_s = time.time() - t0

            def hook(pack):
                self.pack = pack
                self.feed.on_scan(pack)
            self.ps.on_scan = hook
        self.link = PLK.PickLink(self.ps, scan_lift=PLK.SCAN_LIFT_M, tracker=self.feed)
        self.label_target = label_target
        self.cmd_fn = lambda: S.Cmd()

    # ---- truth (evaluator only)
    def truth(self, sim):
        m, d = sim.m, sim.d
        out = {}
        for b in range(m.nbody):
            nm = m.body(b).name or ""
            if nm.startswith("pp_"):
                out[nm] = (d.xpos[b].copy(), d.xmat[b].reshape(3, 3).copy())
        return out

    def tick(self, cmd=None):
        sim = self.sim
        self.link.pre_tick(sim, True, ep_state="ACTIVE", ready=True)
        c = self.link.interlock(cmd if cmd is not None else self.cmd_fn())
        self.link.step(sim)
        sim.tick(c)

    def run_until(self, pred, max_sim_s, cmd_fn=None, wall_s=1800.0):
        t0, w0 = self.sim.t, time.time()
        while self.sim.t - t0 < max_sim_s and time.time() - w0 < wall_s:
            self.tick(cmd_fn() if cmd_fn else None)
            if pred():
                return True
            if self.feed is not None and self.feed.state in ("onboarding",):
                time.sleep(0.002)
        return pred()

    def scan(self, timeout_wall=900.0):
        self.link.enqueue_propose()
        w0 = time.time()
        ok = self.run_until(lambda: self.ps.proposals_pose() is not None and self.link._scan is None and not self.ps.propose_busy(), 400.0, wall_s=timeout_wall)
        for _ in range(5):
            self.tick()
        return ok

    def wait_tracking(self, timeout_wall=1500.0):
        w0 = time.time()
        while time.time() - w0 < timeout_wall:
            if self.feed.state == "tracking":
                return True
            if self.feed.state == "idle" and self.feed.onboard_info:
                return False
            self.tick()
            time.sleep(0.01)
        return False

    def close(self):
        self.link.close()
        self._ov.__exit__(None, None, None)


def prop_by_gt(pack):
    return {p["_gt"]: p for p in pack["props"]}


def truth_c(c0, t0, t):
    """scan centroid c0 attached to the body at scan time (t0 = (p0, R0)) -> where it is now (t = (p, R)); and the rotation about z since the scan."""
    p0, R0 = t0
    p, R = t
    c = R @ R0.T @ (np.asarray(c0, float) - p0) + p
    Rd = R @ R0.T
    return c, float(math.atan2(Rd[1, 0], Rd[0, 0]))


def frame_errors(feed, pack, t0map, objs=None):
    """per result in the feed history (all objects with a truth) -> list of dict(id, gt, seq, score, ok, mode, exy, ez, eyaw_deg, e3d, t, moved_true)."""
    by_id = {p["id"]: p for p in pack["props"]}
    rows = []
    for r in list(feed.history):
        if r["serial"] != pack["serial"] or r["id"] not in by_id or r.get("truth") is None or "c_world" not in r:
            continue
        gt = by_id[r["id"]]["_gt"]
        if gt not in t0map or gt not in r["truth"]:
            continue
        ct, yt = truth_c(r["c0"], t0map[gt], r["truth"][gt])
        d = r["c_world"] - ct
        d_raw = r["c0"] + r["disp_raw"] - ct
        dy = (r["dyaw"] - yt + math.pi) % (2 * math.pi) - math.pi
        rows.append(dict(cam_dpos=r.get("cam_dpos"), cam_drot=r.get("cam_drot"), id=int(r["id"]), gt=gt, seq=int(r["seq"]), t=float(r["t"]), score=float(r["score"]), fit=float(r.get("fit", float("nan"))), ok=bool(r["ok"]), mode=r["mode"], exy=float(np.hypot(d[0], d[1])), ez=float(abs(d[2])), ez_raw=float(abs(d_raw[2])), exy_raw=float(np.hypot(d_raw[0], d_raw[1])),
                         e3d=float(np.linalg.norm(d)), eyaw_deg=float(abs(math.degrees(dy))), true_disp_mm=float(1e3 * np.linalg.norm(ct - r["c0"]))))
    return rows


def summarize(rows, key=None):
    out = {}
    names = sorted({r["gt"] for r in rows})
    for g in names + ["ALL"]:
        rr = [r for r in rows if g == "ALL" or r["gt"] == g]
        if key is not None:
            rr = [r for r in rr if key(r)]
        if not rr:
            continue
        out[g] = dict(n=len(rr), exy_mm=stats([1e3 * r["exy"] for r in rr]), ez_mm=stats([1e3 * r["ez"] for r in rr]), ez_raw_mm=stats([1e3 * r["ez_raw"] for r in rr]), fit=stats([r["fit"] for r in rr if r["fit"] == r["fit"]]), e3d_mm=stats([1e3 * r["e3d"] for r in rr]),
                      eyaw_deg=stats([r["eyaw_deg"] for r in rr]), score=stats([r["score"] for r in rr]))
    return out


def phase_frames(rig, n, cmd_fn=None, max_sim_s=600.0, wall_s=1500.0):
    f0 = rig.feed.frames_done
    rig.run_until(lambda: rig.feed.frames_done - f0 >= n, max_sim_s, cmd_fn, wall_s=wall_s)
    return rig.feed.frames_done - f0


def snapshot_truth0(rig, pack):
    """the prop poses at the scan: objects have not been touched since, so the first frame's truth is the scan's."""
    first = {}
    for r in list(rig.feed.history):
        if r["serial"] == pack["serial"] and r.get("truth") is not None:
            first = r["truth"]
            break
    return first


def mode_card(a):
    rig = Rig(a.gpu, nof_steps=a.nof_steps, model=a.model)
    res = dict(date="2026-12-10", mode="card", model=a.model, scene="h5 worktop stand-off, arms=nero, props default (bottle, mug, cube, crate), mock labels, scan lift SCAN_LIFT_M", n_fuse=5,
               caveat="camera pose from the sim's truth base pose + lift; frames are the sim head camera with the ZED depth-noise model and robot self-filter; masks non-privileged (floor_gate_mask)")
    try:
        assert rig.scan(), "scan did not finish"
        pk = rig.pack
        res["scan"] = dict(serial=pk["serial"], base=pk["base"].tolist(), n_frames=len(pk["frames"]), props=[dict(id=p["id"], gt=p["_gt"], extent=list(p["extent"]), centroid=p["centroid"].tolist()) for p in pk["props"]])
        t_onb0 = time.time()
        res["tracking"] = rig.wait_tracking()
        res["onboard"] = dict(wall_s=time.time() - t_onb0, info=json.loads(json.dumps(rig.feed.onboard_info, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))))
        print("onboard:", json.dumps(res["onboard"], default=str)[:1500], flush=True)
        if not res["tracking"]:
            return rig, res
        t_f0, w_f0 = rig.sim.t, time.time()
        n1 = phase_frames(rig, a.n_static)
        t0map = snapshot_truth0(rig, pk)
        res["frames_static"] = n1
        move = _motion(rig)
        t_motion0 = rig.sim.t
        n2 = phase_frames(rig, a.n_motion, cmd_fn=move)
        res["frames_motion"] = n2
        t_rest2 = rig.sim.t
        res["frames_rest2"] = phase_frames(rig, a.n_rest2)
        rows = frame_errors(rig.feed, pk, t0map)
        res["fps"] = rig.feed.fps()
        res["frames"] = dict(done=rig.feed.frames_done, submitted=rig.feed.frames_submitted, dropped_at_submit=rig.feed.frames_dropped, wall_s=time.time() - w_f0, sim_s=rig.sim.t - t_f0)
        res["frame_ms"] = dict(render=stats([r["render_ms"] for r in rig.feed.history]), per_object_fp=stats([r["ms"] for r in rig.feed.history]))
        res["rows"] = rows
        res["summary_all_frames"] = summarize(rows)
        res["summary_static"] = summarize([r for r in rows if r["t"] < t_motion0])
        res["summary_motion"] = summarize([r for r in rows if t_motion0 <= r["t"] < t_rest2])
        res["summary_rest2"] = summarize([r for r in rows if r["t"] >= t_rest2])
        res["t_phases"] = dict(motion0=t_motion0, rest2=t_rest2)
        res["tel_example"] = rig.link.telemetry(rig.sim.pose(), rig.sim.lift_actual(), "ACTIVE", True).get("track")
        if a.with_nudge:
            res["nudge"] = _nudge_phase(rig, pk, t0map, a)
    finally:
        pass
    return rig, res


def _motion(rig):
    """head motion for the card: lift sweep 0 -> +0.10 -> 0 and a small base yaw / sway, in sim-time segments (the shield is not in this loop: all motions are a few cm / a few degrees)."""
    S = rig.S
    t0 = rig.sim.t

    def fn():
        t = rig.sim.t - t0
        ph = t % 12.0
        lift_v = 0.04 if ph < 2.0 else (-0.04 if 2.0 <= ph < 4.0 else 0.0)
        wz = 0.06 if 4.0 <= ph < 6.0 else (-0.06 if 6.0 <= ph < 8.0 else 0.0)
        vy = 0.04 if 8.0 <= ph < 9.5 else (-0.04 if 9.5 <= ph < 11.0 else 0.0)
        return S.Cmd(twist=np.array([0.0, vy, wz]), lift_v=lift_v)
    return fn


def nudge(rig, gt, delta_robot_xy):
    """teleport a prop body by delta (robot frame xy, m): the 'object moved after the scan' case."""
    sim = rig.sim
    import mujoco
    m, d = sim.m, sim.d
    b = m.body(gt).id
    j = int(m.body_jntadr[b])
    adr = int(m.jnt_qposadr[j])
    yaw = float(sim.pose()[2])
    c, s = math.cos(yaw), math.sin(yaw)
    dw = np.array([c * delta_robot_xy[0] - s * delta_robot_xy[1], s * delta_robot_xy[0] + c * delta_robot_xy[1]])
    d.qpos[adr:adr + 2] += dw
    d.qvel[m.jnt_dofadr[j]:m.jnt_dofadr[j] + 6] = 0.0
    mujoco.mj_forward(m, d)


def _nudge_phase(rig, pk, t0map, a):
    """after the scan (and the card frames): move the target prop by nudge_cm sideways, then another far_cm (lost-track scores), following telemetry and the box."""
    gt = next(p["_gt"] for p in pk["props"] if rig.ps.mock_labels.get(p["_gt"]) == a.label)
    pid = next(p["id"] for p in pk["props"] if p["_gt"] == gt)
    out = dict(nudge_cm=a.nudge_cm, far_cm=a.far_cm, target=gt, id=pid)
    tel0 = rig.link.telemetry(rig.sim.pose(), rig.sim.lift_actual(), "ACTIVE", True)
    out["before"] = dict(stale=tel0["stale"], reason=tel0["stale_reason"], track=tel0.get("track"), growth=tel0["growth"])
    box_before = [p for p in rig.ps.proposals_raw() if p["id"] == pid][0]["centroid"].copy()
    series = []

    def watch(n, tag):
        f0 = rig.feed.frames_done
        for _ in range(n):
            phase_frames(rig, 1)
            tel = rig.link.telemetry(rig.sim.pose(), rig.sim.lift_actual(), "ACTIVE", True)
            box = [p for p in rig.ps.proposals_raw() if p["id"] == pid][0]["centroid"]
            tk = (tel.get("track") or {}).get("objects", {}).get(str(pid), {})
            series.append(dict(phase=tag, frame=rig.feed.frames_done - f0, stale=tel["stale"], reason=tel["stale_reason"], box_shift_mm=[round(float(v) * 1e3, 1) for v in (box - box_before)],
                               score=tk.get("score"), disp_mm=tk.get("disp_mm"), live=tk.get("live"), moved=tk.get("moved"), mode=tk.get("mode")))
    t_n = rig.sim.t
    nudge(rig, gt, (0.0, a.nudge_cm / 100.0))
    watch(a.n_nudge, "nudge")
    t_far = rig.sim.t
    nudge(rig, gt, (0.0, a.far_cm / 100.0))
    watch(a.n_nudge, "far")
    rows = frame_errors(rig.feed, pk, t0map)
    out["series"] = series
    out["rows_nudge"] = [r for r in rows if r["gt"] == gt and r["t"] >= t_n]
    out["err_nudge_phase_mm"] = stats([1e3 * r["e3d"] for r in rows if r["gt"] == gt and t_n <= r["t"] < t_far][-10:])
    out["err_far_phase_mm"] = stats([1e3 * r["e3d"] for r in rows if r["gt"] == gt and r["t"] >= t_far][-10:])
    return out


def mode_nudge(a):
    rig = Rig(a.gpu, nof_steps=a.nof_steps, model=a.model)
    res = dict(date="2026-12-10", mode="nudge", nudge_cm=a.nudge_cm, target_label=a.label)
    assert rig.scan(), "scan did not finish"
    pk = rig.pack
    assert rig.wait_tracking(), "onboarding failed"
    phase_frames(rig, a.n_static)
    t0map = snapshot_truth0(rig, pk)
    res["nudge"] = _nudge_phase(rig, pk, t0map, a)
    res["fps"] = rig.feed.fps()
    return rig, res


def mode_pick(a):
    rig = Rig(a.gpu, nof_steps=a.nof_steps, track=not a.no_track, model=a.model)
    res = dict(date="2026-12-10", mode="pick", target_label=a.label, tracking=not a.no_track)
    assert rig.scan(), "scan did not finish"
    pk = rig.pack
    if rig.feed is not None:
        res["tracking_ready"] = rig.wait_tracking()
        phase_frames(rig, a.n_static)
        res["onboard"] = json.loads(json.dumps(rig.feed.onboard_info, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    props = rig.ps.proposals()
    tgt = next((p for p in props if p["label"] == a.label), None)
    res["proposals"] = [(p["id"], p["label"], p["feasible"]) for p in props]
    tel = rig.link.telemetry(rig.sim.pose(), rig.sim.lift_actual(), "ACTIVE", True)
    res["pre_select"] = dict(stale=tel["stale"], reason=tel["stale_reason"], ready=tel["ready_to_pick"], growth=tel["growth"], track=tel.get("track"))
    if tgt is None:
        res["outcome"] = "NO_TARGET"
        return rig, res
    rig.link.enqueue_select(tgt["id"])
    seen = []
    t0 = rig.sim.t
    z0 = float(rig.truth(rig.sim)["pp_bottle"][0][2]) if a.label == "bottle" else None
    w0 = time.time()
    while rig.sim.t - t0 < 120.0 and time.time() - w0 < 1500:
        rig.tick()
        st = rig.link.status
        if not seen or seen[-1] != st:
            seen.append(st)
            print(f"  sim_t={rig.sim.t:.1f} status -> {st}", flush=True)
        if st in ("holding", "done", "failed") or (st == "idle" and len(seen) > 1):
            break
    for _ in range(100):
        rig.tick()
    tel = rig.link.telemetry(rig.sim.pose(), rig.sim.lift_actual(), "ACTIVE", True)
    z1 = float(rig.truth(rig.sim)["pp_bottle"][0][2]) if a.label == "bottle" else None
    res.update(timeline=seen, status=tel["status"], error=tel["error"], last_reject=tel["last_reject"], lift_gain_m=None if z0 is None else z1 - z0, sim_s=rig.sim.t - t0, fps=None if rig.feed is None else rig.feed.fps())
    res["outcome"] = "HELD" if tel["status"] == "holding" else f"{tel['status']}: {tel['error'] or tel['last_reject']}"
    return rig, res


BINS = ((0.02, 2.0), (0.05, 5.0), (float("inf"), float("inf")))      # (camera displacement from the scan view [m], rotation [deg]); the first bin that holds


def _bin(x):
    for k, (dp, dr) in enumerate(BINS):
        if x["cam_dpos"] <= dp and x["cam_drot"] <= dr:
            return k
    return len(BINS) - 1


def build_card(run_json, out_json):
    """card.json of a `card` run -> CARD.json: p50 / p95 / max of the xy error vs truth over the frames the tracker ACCEPTED (ok), per phase and per camera-distance bin (the numbers obj_tracker.py
    carries as TRACK_ERR_XY_BINS), the z error with and without the support-plane constraint, the score / fit tables the SCORE_MIN / FIT_MIN choices rest on, the nudge outcome, the rates."""
    from world_model.v2.perception.house.foundation import obj_tracker as OT
    r = json.load(open(run_json))
    rows = [x for x in r["rows"] if x.get("cam_dpos") is not None]
    tp = r["t_phases"]
    acc = [x for x in rows if x["ok"]]
    phase = lambda x: "static" if x["t"] < tp["motion0"] else ("motion" if x["t"] < tp["rest2"] else "rest2")      # noqa: E731
    card = dict(date="2026-12-10", source=str(run_json), model=r.get("model"), scene=r["scene"], caveat=r["caveat"], n_frames=len(rows), n_accepted=len(acc), fit_min=OT.FIT_MIN, score_min=OT.SCORE_MIN,
                on_support=True, fps=r.get("fps"), frames=r.get("frames"), frame_ms=r.get("frame_ms"), bins_edges=[list(b) for b in BINS])
    card["by_phase_accepted"] = {ph: summarize([x for x in acc if phase(x) == ph]) for ph in ("static", "motion", "rest2")}
    card["by_phase_all_frames"] = {ph: summarize([x for x in rows if phase(x) == ph]) for ph in ("static", "motion", "rest2")}
    card["by_bin_accepted"] = {f"<= {BINS[k][0]} m / {BINS[k][1]} deg": summarize([x for x in acc if _bin(x) == k]) for k in range(len(BINS))}
    card["all_accepted"] = summarize(acc)
    card["rejected_by_fit"] = dict(n=len(rows) - len(acc), of=len(rows))
    nd = r.get("nudge")
    if nd:
        nr = nd["rows_nudge"]
        card["nudge"] = dict(nudge_cm=nd["nudge_cm"], far_cm=nd["far_cm"], err_after_nudge_mm=nd["err_nudge_phase_mm"], err_after_far_mm=nd["err_far_phase_mm"], before=nd["before"], series_every3=nd["series"][::3],
                             score_good=stats([x["score"] for x in nr if x["exy"] < 0.012]), score_bad=stats([x["score"] for x in nr if x["exy"] >= 0.03]),
                             fit_good=stats([x["fit"] for x in nr if x["exy"] < 0.012]), fit_bad=stats([x["fit"] for x in nr if x["exy"] >= 0.03]))
    json.dump(card, open(out_json, "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    return card


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["card", "nudge", "pick", "build"], required=True)
    ap.add_argument("--gpu", type=int, default=None, help="the GPU the caller holds a lock on (required except for --mode build)")
    ap.add_argument("--run-json", default=None, help="--mode build: the card.json of a card run")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-static", type=int, default=60)
    ap.add_argument("--n-motion", type=int, default=200)
    ap.add_argument("--n-rest2", type=int, default=0, help="card mode: frames at rest after the motion phase")
    ap.add_argument("--nof-steps", type=int, default=None)
    ap.add_argument("--model", choices=["nof", "obb"], default="nof", help="object model: nof = neural object field from the scan views, obb = closed box of the scan's own oriented box")
    ap.add_argument("--nudge-cm", type=float, default=3.0)
    ap.add_argument("--far-cm", type=float, default=9.0, help="second move after the nudge (lost-track scores)")
    ap.add_argument("--n-nudge", type=int, default=25, help="frames watched after each move")
    ap.add_argument("--with-nudge", action="store_true", help="card mode: run the nudge phases after the card frames (one onboarding for both)")
    ap.add_argument("--label", default="bottle")
    ap.add_argument("--no-track", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.mode == "build":
        build_card(a.run_json, out / "CARD.json")
        print(f"wrote {out / 'CARD.json'}")
        return
    assert a.gpu is not None, "--gpu is required"
    rig, res = dict(card=mode_card, nudge=mode_nudge, pick=mode_pick)[a.mode](a)
    f = out / f"{a.mode}.json"
    f.write_text(json.dumps(res, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    print(f"wrote {f}", flush=True)
    if "summary_all_frames" in res:
        print(json.dumps(res["summary_all_frames"], indent=1), flush=True)
    rig.close()
    os._exit(0)


if __name__ == "__main__":
    main()
