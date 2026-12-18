"""pick/nero_track_card.py -- MEASURE the joint tracking error of the NERO pick skill (arms=nero): per joint j, |q_j - q_ref_j| of the active arm(s) at every tick of TRANSIT / APPROACH /
LIFT / HOLD (CLOSE and the recovery states are recorded apart and are not in the card's e_j).  SIMULATION ONLY, no hardware, no network.

    python -m world_model.v2.runs.house.pick.nero_track_card --episode DX DY --out DIR          # one pick episode -> DIR/ep_<dx>_<dy>.json
    python -m world_model.v2.runs.house.pick.nero_track_card --aggregate DIR --card-out DIR2     # DIR2/CARD.json (n episodes that reached HOLD)

One episode = the session of tests/sim/test_pick_nero.py (TeleopSim h5, task pick, arms=nero, mock labels): the mug is moved by (DX, DY) m on the pick table, scanned, planned
(plan_pick + transit) and the REAL PickSkill runs to its 2 s HOLD.  q = the true joint angle of the sim (data.qpos; the sim's encoder noise is added only to what the FL-MPC reads),
q_ref = the skill's nominal reference (PickSkill.qref, without the integral trim).  Statistics per joint: max over all ticks of all episodes (the card's e_j), p50 / p95 over ticks,
and p50 / p95 / max over the per-episode maxima.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import time

import numpy as np

# the pre-registered order of the mug offsets (dx, dy) [m] on the pick table (README of nero_track_card_2026-12-09, speed levels): a card = the first N of them that reach HOLD
SPOTS = [(0.0, 0.0), (0.0, 0.03), (0.0, 0.05), (0.0, -0.05), (0.0, 0.1), (0.01, 0.04), (0.02, 0.0), (-0.02, 0.0), (0.02, -0.02), (-0.02, 0.02), (-0.02, -0.03), (-0.03, 0.0), (0.03, 0.03),
         (-0.03, 0.05), (-0.04, 0.08), (0.05, 0.0), (-0.05, 0.0), (0.05, -0.05), (-0.05, 0.05), (-0.05, 0.1), (-0.05, -0.1), (-0.08, 0.0), (-0.08, 0.03), (-0.1, 0.0), (-0.1, 0.1)]
PHASES = ("TRANSIT", "APPROACH", "LIFT", "HOLD")          # the phases whose max is the card's e_j
OTHER = ("CLOSE", "SQUEEZE", "RELEASE", "RETREAT")


def _git_sha():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=os.path.dirname(__file__), text=True).strip()
    except Exception:
        return "unknown"


def run_episode(dx, dy, out, max_s=120.0, arm=None, prop="pp_mug", seed=0):
    """one pick of `prop` (default: the mug) displaced by (dx, dy) on the h5 table; arm = "left" | "right" plans for that arm only (None: the planner picks the arm).
    The episode JSON carries box_exits: every joint that left its phase box (the skill's STATE_BOX, the gate cards) with the first sim time, the largest size and the number of ticks (the skill's own run-time monitor)."""
    from world_model.v2.core.config import override
    with override(arms="nero"):
        from world_model.v2.backends.house.pick import props as PP
        from world_model.v2.backends.house.teleop import sim as S
        from world_model.v2.executor.house.pick import session as SE
        from world_model.v2.planners.house.pick import propose as PR
        from world_model.v2.runs.house.pick import smoke as SM
        if arm is not None:
            from world_model.v2.planners.house.pick import nero_plan as NP
            if not getattr(NP.plan_proposal, "_arm_forced", None) == arm:
                _orig = getattr(NP.plan_proposal, "_orig", NP.plan_proposal)
                NP.plan_proposal = lambda *a, _o=_orig, **k: _o(*a, arms=(arm,), **k)
                NP.plan_proposal._orig, NP.plan_proposal._arm_forced = _orig, arm
        sim = S.TeleopSim("h5", with_people=False, task="pick", pick_props="default", seed=seed)
        m, d = sim.m, sim.d
        b = m.body(prop).id
        q = int(m.jnt_qposadr[m.body_jntadr[b]])
        natural = "left" if PP.PROPS[prop]["pos"][1] > 0 else "right"        # the arm on the side of the prop's default place (robot frame lateral > 0 = left)
        off_side = arm is not None and arm != natural
        mirrored = off_side and prop == "pp_mug"                                # the mug for the right arm: the scene is mirrored about the robot's midline (x -> x, y -> -y in the robot frame):
        # the mug starts at the mirror image of its place and the pre-registered offsets (dx, dy) are mirrored the same way.  Another prop for the arm on the other side swaps places with the mug
        # (the prop takes the mug's place, the mug the prop's place; no mirror).  A prop for the arm on its own side stays where it is (+ the offset, world frame).
        px, py, yaw = (float(v) for v in sim.pose())
        Rz = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
        mir = Rz @ np.diag([1.0, -1.0]) @ Rz.T if mirrored else np.eye(2)
        P0 = np.array([px, py])
        Mx = lambda p: P0 + mir @ (p - P0)
        bm = m.body("pp_mug").id
        qm = int(m.jnt_qposadr[m.body_jntadr[bm]])
        pm0, pb0 = d.xpos[bm][:2].copy(), d.xpos[b][:2].copy()
        swap = off_side and prop != "pp_mug"
        d.qpos[q:q + 2] += (pm0 - pb0 if swap else Mx(pb0) - pb0) + mir @ np.array([dx, dy])
        if swap:
            d.qpos[qm:qm + 2] += pb0 - pm0
            d.qvel[int(m.jnt_dofadr[m.body_jntadr[bm]]):int(m.jnt_dofadr[m.body_jntadr[bm]]) + 6] = 0.0
        d.qvel[int(m.jnt_dofadr[m.body_jntadr[b]]):int(m.jnt_dofadr[m.body_jntadr[b]]) + 6] = 0.0
        for _ in range(25):
            sim.tick(S.Cmd())
        ps = SE.PickSession(planner="rule", backend="mock", mock_labels=SM.LABELS)
        ps.propose(sim)
        c = PR.to_robot_frame(PP.truth(sim, prop)["pos"][None], sim.pose())[0]
        raw = min(ps.proposals_raw(), key=lambda p: np.linalg.norm(np.array(p["centroid"][:2]) - c[:2]))
        from world_model.v2.executor.house.pick import skill as SK
        rec = dict(dx=dx, dy=dy, prop=prop, seed=seed, arm_forced=arm, mirrored_scene=bool(mirrored), swapped_with_mug=bool(swap), mug_robot_xyz=[float(v) for v in c], proposal=raw["id"],
                   speed=dict(scale=SK.SPEED_SCALE, v_joint=SK.V_JOINT, v_leg=SK.V_LEG, ki_speed=SK.KI_SPEED, t_max=dict(SK.T_MAX)))
        t0 = time.time()
        ok = ps.request_with_snapshot(sim, raw["id"])
        rec["requested"] = bool(ok)
        ctl = sim.ctl
        tr = {ph: [] for ph in PHASES + OTHER}
        arms_seen = set()
        from world_model.v2.backends.pick_clearance import gate_card
        rec["box_cards"] = {s: gate_card(s)["path"] for s in ("left", "right")}
        from world_model.v2.backends.pick_clearance import load_track_card
        rec["plan_cards"] = {s: load_track_card(arm=s)["path"] for s in ("left", "right")}       # the cards that selected the plan (same-arm margins)
        rec["seed"] = seed
        last_sk = None
        n = 0
        t_sim0 = sim.t
        while ok and sim.t - t_sim0 < max_s:
            ps.step(sim)
            sk = ps._skill
            last_sk = sk if sk is not None else last_sk
            if sk is not None and sk.nero and sk.state in tr:
                for s in sk.arms:
                    arms_seen.add(s)
                    qq = sim.d.qpos[ctl.lq if s == "left" else ctl.rq]
                    err = np.abs(qq - sk.qref[s])
                    tr[sk.state].append(err)
            sim.tick(S.Cmd())
            n += 1
            if ps._status in ("done", "failed"):
                break
        rec.update(status=ps._status, error=ps._error, ticks=n, sim_s=float(sim.t - t_sim0), wall_s=time.time() - t0, arms=sorted(arms_seen),
                   history=[dict(status=h["status"], timeline=h["timeline"]) for h in ps.history], infeasible_steps=int(sim.ctl.n_infeasible))
        rec["trace"] = {ph: np.asarray(v, float).tolist() for ph, v in tr.items()}
        si = {} if last_sk is None else last_sk.info
        rec["box_exits"] = sorted(si.get("box_exits", {}).values(), key=lambda e_: (e_["first_t"], e_["joint"]))      # the skill's own run-time monitor (every tick, every state with a box)
        rec["unboxed_max_rad"] = si.get("unboxed_max_rad", {})
        rec["entry_gates"] = si.get("entry_gates", {})
        ps.close()
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, f"ep_{dx:+.3f}_{dy:+.3f}.json" if (prop == "pp_mug" and seed == 0) else f"ep_{prop}_s{seed}_{dx:+.3f}_{dy:+.3f}.json"), "w") as f:
        json.dump(rec, f)
    print(f"ep dx={dx:+.3f} dy={dy:+.3f} status={rec['status']} arms={rec['arms']} ticks={sum(len(v) for v in rec['trace'].values())} wall={rec['wall_s']:.0f}s err={rec['error']}", flush=True)


def _stat(x):
    x = np.asarray(x, float)
    return dict(n=int(x.size), p50=float(np.percentile(x, 50)), p95=float(np.percentile(x, 95)), max=float(x.max()))


def aggregate(d, card_out, first=None):
    eps = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(d, "ep_*.json")))]
    key = lambda e: SPOTS.index((round(e["dx"], 3), round(e["dy"], 3))) if (round(e["dx"], 3), round(e["dy"], 3)) in SPOTS else len(SPOTS)
    eps.sort(key=key)
    used = [e for e in eps if e["status"] == "done"]
    if first:
        used = used[:first]
        eps = [e for e in eps if key(e) <= (key(used[-1]) if used else -1)]
    per_phase = {ph: [] for ph in PHASES + OTHER}
    ep_max = []
    for e in used:
        allp = []
        for ph in PHASES:
            a = np.asarray(e["trace"][ph], float).reshape(-1, 7)
            per_phase[ph].append(a)
            allp.append(a)
        for ph in OTHER:
            per_phase[ph].append(np.asarray(e["trace"][ph], float).reshape(-1, 7))
        ep_max.append(np.vstack(allp).max(axis=0))
    pp = {ph: (np.vstack(v) if v else np.zeros((0, 7))) for ph, v in per_phase.items()}
    card_ticks = np.vstack([pp[ph] for ph in PHASES])
    ep_max = np.asarray(ep_max)
    j = lambda a, f: [float(f(a[:, i])) for i in range(7)]
    subsets = {"approach_lift_hold": ("APPROACH", "LIFT", "HOLD"), "approach_hold": ("APPROACH", "HOLD"), "hold": ("HOLD",), "approach": ("APPROACH",), "lift": ("LIFT",)}
    by_subset = {k: j(np.vstack([pp[ph] for ph in v]), np.max) for k, v in subsets.items()}
    card = dict(
        arm=sorted({a for e in used for a in e["arms"]}), arm_forced=(used[0].get("arm_forced") if used else None),
        n_episodes=len(used), n_attempted=len(eps), statistic="per joint: max over all ticks of |q_j - q_ref_j| over the phases below, all episodes = e_j_max_rad; p50 / p95 over ticks; p50 / p95 / max over the per-episode maxima",
        speed=(used[0].get("speed") if used else None), wall_s_per_episode=dict(p50=float(np.percentile([e["wall_s"] for e in used], 50)), max=float(np.max([e["wall_s"] for e in used]))) if used else None,
        phases=list(PHASES), phases_not_in_card=list(OTHER), planner_reads="e_j_max_rad (all four phases)",
        plan_selection="the 10 plans were selected with a PROVISIONAL same-arm card (e_j = 0.005 rad on every joint, not a measurement) and the standoff / lift 0.06 m; the 5 mm rule refused most spots",
        e_j_max_rad=j(card_ticks, np.max), e_j_max_rad_by_phase_subset=by_subset, e_j_p50_ticks_rad=j(card_ticks, lambda c: np.percentile(c, 50)), e_j_p95_ticks_rad=j(card_ticks, lambda c: np.percentile(c, 95)),
        e_j_episode_max_p50_rad=j(ep_max, lambda c: np.percentile(c, 50)), e_j_episode_max_p95_rad=j(ep_max, lambda c: np.percentile(c, 95)), e_j_episode_max_max_rad=j(ep_max, np.max),
        per_phase={ph: dict(n_ticks=int(pp[ph].shape[0]), max_rad=j(pp[ph], np.max) if pp[ph].shape[0] else None, p50_rad=j(pp[ph], lambda c: np.percentile(c, 50)) if pp[ph].shape[0] else None,
                            p95_rad=j(pp[ph], lambda c: np.percentile(c, 95)) if pp[ph].shape[0] else None) for ph in PHASES + OTHER},
        episodes=[dict(dx=e["dx"], dy=e["dy"], status=e["status"], arms=e["arms"], sim_s=e["sim_s"], episode_max_rad=[float(v) for v in em]) for e, em in zip(used, ep_max)],
        refused_or_failed=[dict(dx=e["dx"], dy=e["dy"], status=e["status"], error=e["error"]) for e in eps if e["status"] != "done"],
        model=dict(sim="TeleopSim h5 pick, arms=nero, real PickSkill + FL-MPC at 200 Hz; q = true data.qpos, q_ref = PickSkill.qref (nominal reference, no integral trim)",
                   noise="the sim adds encoder noise (ENC_Q 1e-4 rad, ENC_V 2e-3 rad/s) only to what FL-MPC reads (backends/house/teleop/sim.py); the measured |q - q_ref| uses the true qpos, no measurement noise",
                   leaves_out="simulation only; no hardware encoder, backlash, cable or thermal effects; one scene, one object (mug), jaws weld-free friction grasp as in the sim; hardware will differ"),
        code=dict(commit=_git_sha(), script="world_model/v2/runs/house/pick/nero_track_card.py"), date="2026-12-09")
    os.makedirs(card_out, exist_ok=True)
    with open(os.path.join(card_out, "CARD.json"), "w") as f:
        json.dump(card, f, indent=1)
    names = ["j1", "j2", "j3", "j4", "j5", "j6", "j7"]
    print("n_episodes", card["n_episodes"], "of", card["n_attempted"])
    for key in ("e_j_max_rad", "e_j_p95_ticks_rad", "e_j_p50_ticks_rad", "e_j_episode_max_p95_rad"):
        print(f"{key:26s}", "  ".join(f"{n}={v:.4f}" for n, v in zip(names, card[key])))
    for ph in PHASES + OTHER:
        if card["per_phase"][ph]["max_rad"]:
            print(f"  {ph:9s} max", "  ".join(f"{v:.4f}" for v in card["per_phase"][ph]["max_rad"]))
    return card


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episode", nargs=2, type=float, metavar=("DX", "DY"))
    ap.add_argument("--out")
    ap.add_argument("--aggregate")
    ap.add_argument("--card-out")
    ap.add_argument("--prop", default="pp_mug")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--arm", choices=("left", "right"), help="plan for this arm only (the right-arm card, nero_track_card_2026-12-09/right_arm/)")
    ap.add_argument("--first", type=int, help="aggregate only the first N episodes (in SPOTS order) that reached HOLD")
    a = ap.parse_args()
    if a.episode:
        run_episode(a.episode[0], a.episode[1], a.out, arm=a.arm, prop=a.prop, seed=a.seed)
    elif a.aggregate:
        aggregate(a.aggregate, a.card_out or a.aggregate, a.first)


if __name__ == "__main__":
    main()
