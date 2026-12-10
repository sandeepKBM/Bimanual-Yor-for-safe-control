"""pick/nero_gap_card.py -- MEASURE the NYU-gripper jaw-gap distributions behind the pick skill's NO_GRASP and SLIP thresholds (arms=nero).  SIMULATION ONLY.

    python -m world_model.v2.runs.house.pick.nero_gap_card --n 10 --out /common/users/ss5772/bimanual_data/results/nero_gap_card_<date>

One sim, one plan (the mug proposal, plan_pick + transit), then per trial the arm is placed at the GRASP pose and the REAL PickSkill runs APPROACH -> CLOSE -> LIFT -> HOLD:
  closed on a mug  : the prop's radius is set to one of n diameters (--d-lo .. --d-hi, evenly spaced), the plan is the nominal mug's; records the SETTLED gap at the grip and the
                     min gap over the HOLD (success distribution);
  closed on nothing: the prop is moved away; records the settled gap of the empty close (NO_GRASP distribution);
  dropped          : a mug trial whose prop is removed 0.5 s into the HOLD; records the gap the jaws settle to afterwards (SLIP distribution) and the time the jaws take to get
                     below each candidate threshold.
The skill's own thresholds are set to 0 for the measurement (no failure fires), so the traces are the free distributions.  gap = gripper.jaw_gap_m(mean jaw hinge angle) at the TCP.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import time

import numpy as np
import mujoco

from world_model.v2.backends.house.pick import props as PP
from world_model.v2.backends.house.teleop import sim as S
from world_model.v2.executor.house.pick import skill as SK
from world_model.v2.planners.house.pick import nero_plan as NP
from world_model.v2.planners.house.pick import propose as PR
from world_model.v2.robots.nero_arm import gripper as G
from world_model.v2.robots.nero_arm import nyu_gripper as NG


def _stats(x):
    x = np.asarray(x, float)
    return dict(n=int(len(x)), p50=float(np.percentile(x, 50)), p95=float(np.percentile(x, 95)), min=float(x.min()), max=float(x.max()))


def _place_prop(sim, name, xyz_yaw=None, away=False):
    m, d = sim.m, sim.d
    b = m.body(name).id
    q = int(m.jnt_qposadr[m.body_jntadr[b]])
    v = int(m.jnt_dofadr[m.body_jntadr[b]])
    if away:
        d.qpos[q:q + 3] = (sim.d.qpos[q] + 3.0, sim.d.qpos[q + 1] + 3.0, 0.5)
    else:
        d.qpos[q:q + 7] = xyz_yaw
    d.qvel[v:v + 6] = 0.0


def _teleport_arm(sim, arm, q):
    ctl, d = sim.ctl, sim.d
    lq = ctl.lq if arm == "left" else ctl.rq
    ld = ctl.ld if arm == "left" else ctl.rd
    d.qpos[lq] = q
    d.qvel[ld] = 0.0
    qL, qR = sim.of.qL.copy(), sim.of.qR.copy()
    if arm == "left":
        qL = np.asarray(q, float)
    else:
        qR = np.asarray(q, float)
    ctl.set_ref(qL, qR)
    sim.of.qL, sim.of.qR = qL, qR


def _set_radius(sim, name, diameter):
    m = sim.m
    b = m.body(name).id
    g = [i for i in range(m.ngeom) if int(m.geom_bodyid[i]) == b][0]
    m.geom_size[g][0] = diameter / 2
    m.geom_rbound[g] = math.hypot(m.geom_size[g][0], m.geom_size[g][1])
    return g


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--d-lo", type=float, default=0.050)
    ap.add_argument("--d-hi", type=float, default=0.060)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    from world_model.v2.core.config import override
    with override(arms="nero"):
        _run(a)


def _run(a):
    SK.NERO_NO_GRASP_GAP_M = 0.0          # the measurement runs without the thresholds
    SK.NERO_SLIP_GAP_M = 0.0
    sim = S.TeleopSim("h5", with_people=False, task="pick", pick_props="default", seed=0)
    for _ in range(25):
        sim.tick(S.Cmd())
    from world_model.v2.executor.house.pick import session as SE
    ps = SE.PickSession(planner="rule", backend="mock", mock_labels={"pp_mug": "mug"})
    props = ps.propose(sim)
    tp = PP.truth(sim, "pp_mug")
    c_true = PR.to_robot_frame(tp["pos"][None], sim.pose())[0]
    prop = min(props, key=lambda p: np.linalg.norm(np.array(p["centroid"][:2]) - c_true[:2]))
    raw = next(p for p in ps.proposals_raw() if p["id"] == prop["id"])
    # the plan comes from the TRUE mug box (the perception estimate of a cylinder is 0.05 x 0.03 m wide, see the report): this card measures the gripper, not perception
    raw.update(extent=tuple(float(v) for v in tp["size"]), centroid=np.array(c_true, float), top_z=float(c_true[2] + tp["size"][2] / 2), base_z=float(c_true[2] - tp["size"][2] / 2), yaw=0.0)
    t0 = time.time()
    d0 = mujoco.MjData(sim.m)
    mujoco.mj_copyData(d0, sim.m, sim.d)
    wp = NP.plan_proposal(sim.m, d0, sim.pose().copy(), raw, raw["_plan"].mass_est)
    plan_s = time.time() - t0
    if not isinstance(wp, NP.NeroWaypoints):
        raise SystemExit(f"plan refused: {wp.code}: {wp.why}")
    arm = wp.arms[0]
    b = sim.m.body("pp_mug").id
    q0 = int(sim.m.jnt_qposadr[sim.m.body_jntadr[b]])
    pose0 = sim.d.qpos[q0:q0 + 7].copy()
    qp = np.asarray(wp.plan.q[arm]["pregrasp"], float)
    qg = np.asarray(wp.q_grasp[arm], float)
    wp1 = dataclasses.replace(wp, transit={arm: [qg]}, approach={arm: [qg]})          # the arm is placed AT the grasp pose: the trial measures the close, lift and hold
    ds = np.linspace(a.d_lo, a.d_hi, a.n)
    rows = {"mug": [], "nothing": [], "dropped": []}
    thr_t = {}

    def trial(kind, dia):
        _set_radius(sim, "pp_mug", dia)
        _place_prop(sim, "pp_mug", pose0)
        _teleport_arm(sim, arm, qg)
        for s in SK.SIDES:
            AR_ = SK.AR.arm_desc()
            AR_.set_fingers(sim.m, sim.d, s, AR_.finger_open)
        mujoco.mj_forward(sim.m, sim.d)
        for _ in range(15):
            sim.tick(S.Cmd())
        if kind == "nothing":
            _place_prop(sim, "pp_mug", away=True)
        sk = SK.PickSkill(sim, wp1)
        trace, drop_t, held = [], None, []
        for _ in range(int(40 / S.TICK)):
            sk.step(sim)
            sim.tick(S.Cmd())
            g = sk.gap(arm)
            trace.append((sim.t, sk.state, g))
            if kind == "nothing" and "gap_at_grip_mm" in sk.info:
                break
            if sk.state == "HOLD":
                z = float(sim.d.xpos[b][2])
                if kind == "dropped":
                    if drop_t is None:
                        drop_t = sim.t + 0.5
                    if sim.t >= drop_t and not getattr(sk, "_dropped", False):
                        _place_prop(sim, "pp_mug", away=True)
                        sk._dropped = True
                    if sim.t >= drop_t + 2.0:
                        break
                else:
                    held.append((sim.t, z, g))
                    if sim.t - sk.hold_t0 >= 1.0:
                        break
            if sk.state in ("FAILED", "DONE_RELEASED"):
                break
        row = dict(dia=float(dia), final_state=sk.state, fail=sk.fail, gap_at_grip=sk.gap_closed, states=[s for s, _ in sk.timeline])
        if kind == "mug":
            z0 = pose0[2]
            row.update(hold_min_gap=min((g for _, _, g in held), default=None), hold_gap_p50=float(np.median([g for _, _, g in held])) if held else None,
                       lift_cm=100 * (min((z for _, z, _ in held), default=z0) - z0), hold_s=(sim.t - sk.hold_t0) if sk.hold_t0 else 0.0)
        if kind == "dropped" and drop_t is not None:
            after = [(t, g) for t, st, g in trace if t >= drop_t and st == "HOLD"]
            row.update(gap_after_drop=after[-1][1] if after else None, gap_at_drop=[g for t, st, g in trace if t >= drop_t][0] if after else None,
                       t_below={f"{th*1000:.0f}mm": next((t - drop_t for t, g in after if g < th), None) for th in (0.01, 0.02, 0.03, 0.04)})
        if kind == "nothing":
            row.update(gap_after=trace[-1][2])
        return row

    t_all = time.time()
    for i, dia in enumerate(ds):
        rows["mug"].append(trial("mug", dia))
        print("mug", rows["mug"][-1], flush=True)
        rows["nothing"].append(trial("nothing", dia))
        print("nothing", rows["nothing"][-1], flush=True)
        rows["dropped"].append(trial("dropped", dia))
        print("dropped", rows["dropped"][-1], flush=True)
    card = dict(n=a.n, diameters_m=[float(x) for x in ds], plan_s=plan_s, plan_label=wp.note, gripper=dict(jaw_gap_open_m=float(G.jaw_gap_m(0.0)), jaw_gap_closed_m=float(G.jaw_gap_m(NG.THETA_MAX_RAD))),
                rows=rows, wall_s=time.time() - t_all, infeasible_steps=int(sim.ctl.n_infeasible))
    gm = [r["gap_at_grip"] for r in rows["mug"] if r["gap_at_grip"] is not None]
    gn = [r["gap_at_grip"] for r in rows["nothing"] if r["gap_at_grip"] is not None]
    hm = [r["hold_min_gap"] for r in rows["mug"] if r.get("hold_min_gap") is not None]
    gd = [r["gap_after_drop"] for r in rows["dropped"] if r.get("gap_after_drop") is not None]
    card["summary"] = dict(settled_gap_on_mug=_stats(gm) if gm else None, settled_gap_on_nothing=_stats(gn) if gn else None, hold_min_gap_mug=_stats(hm) if hm else None,
                           gap_after_drop=_stats(gd) if gd else None)
    print(json.dumps(card["summary"], indent=1), flush=True)
    if a.out:
        os.makedirs(a.out, exist_ok=True)
        with open(os.path.join(a.out, "CARD.json"), "w") as f:
            json.dump(card, f, indent=1, default=str)
    ps.close()


if __name__ == "__main__":
    main()
