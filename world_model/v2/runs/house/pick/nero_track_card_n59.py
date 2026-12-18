"""NERO track card from n = 59 episodes per arm with a distribution-free coverage statement (SIMULATION ONLY).

POPULATION (what a coverage statement is about): picks of the mug or the bottle (the heaviest single-arm prop, 0.35 kg; mug 0.25 kg) on the h5 pick table with the arm forced, the object displaced by
(dx, dy) drawn uniformly from DX x DY (ASSUMED, a 9 cm x 15 cm box: the extent of the pre-registered spots), the simulation seed (encoder noise) drawn per episode, READY start, speed scale x1, the planner
and the skill as installed (plans selected with the card named in each episode JSON, "plan_cards"; the phase entry gates and the box-exit monitor use the cards in "box_cards").  Draw k: prop = (mug, bottle)
alternating by draw index, (dx, dy) from the stream of seed SEED, simulation seed = 1000 + k.  EVERY episode that has ticks in a phase group counts for that group, whatever its final status (an episode that
times out or fails after its transit still contributes its transit; the statement is about the system with its gates, so large-error episodes are not dropped).  Refused picks (no plan) have no ticks and are
counted separately.

Method (distribution-free, order statistic): per episode i and phase group g, r_ig = max_j |err_j| / w_gj over the ticks of g, w_g = the SHAPE of the box (the pilot card of the arm).  For n_g iid episodes,
P(max_i r_ig >= q-quantile of r_g) = 1 - q^n_g (q = 0.95): the scaled box s_g w_g, s_g = max_i r_ig, contains a future episode's phase maximum with probability >= 0.95 with confidence 1 - 0.95^n_g (n_g = 59: 0.951;
n_g = 45: 0.90), per phase group.  The statement is PER MOTION PHASE (USER 2026-12-10, "Per motion phase"): each phase group has its own coverage and confidence; no per-pick statement is made.
Phase groups (= the planner's e_phase keys): transit = TRANSIT; approach = APPROACH + CLOSE; lift = LIFT; lift_pose = LIFT + HOLD.
usage:  --run --arm A --shard i/k --out DIR [--n-draw N]      |      --aggregate --arm A --dirs DIR [DIR ...] --out DIR --pilot CARD.json
"""
import argparse
import glob
import json
import os

import numpy as np

DX = (-0.04, 0.05)           # ASSUMED: the extent of the pre-registered spots that reach HOLD (nero_track_card.SPOTS), displacement box on the table [m]
DY = (-0.05, 0.10)
PROPS = ("pp_mug", "pp_bottle")
SEED_STREAM = 2026121001
N_USE = 59
SHAPE_FLOOR_RAD = 0.05       # MODEL: the box shape is the arm's pilot card floored at the steady tracking lag v * tau = 0.5 rad/s (V_JOINT) x ~0.1 s (measured lag / speed of both arms after the weights fix) = 0.05 rad
GROUPS = dict(transit=("TRANSIT",), approach=("APPROACH", "CLOSE"), lift=("LIFT",), lift_pose=("LIFT", "HOLD"))


def draws(n_draw, stream=SEED_STREAM):
    rng = np.random.default_rng(stream)
    return [dict(k=k, prop=PROPS[k % len(PROPS)], dx=round(float(rng.uniform(*DX)), 3), dy=round(float(rng.uniform(*DY)), 3), seed=1000 + k) for k in range(n_draw)]


def _name(dr):
    return f"ep_{dr['prop']}_s{dr['seed']}_{dr['dx']:+.3f}_{dr['dy']:+.3f}.json"


def run(arm, shard, out, n_draw, stream):
    from world_model.v2.runs.house.pick import nero_track_card as NT
    i, k = shard
    for dr in draws(n_draw, stream):
        if dr["k"] % k != i or os.path.exists(os.path.join(out, _name(dr))):
            continue
        NT.run_episode(dr["dx"], dr["dy"], out, arm=arm, prop=dr["prop"], seed=dr["seed"])


def _group_max(e, names):
    a = np.vstack([np.asarray(e["trace"][n], float).reshape(-1, 7) for n in names])
    return a.max(axis=0) if a.shape[0] else None


def aggregate(arm, dirs, out, pilot_path, n_draw, stream, label=""):
    from world_model.v2.backends.pick_clearance import load_track_card
    pilot = load_track_card(pilot_path, arm=arm)
    assert pilot.get("e_j") is not None, pilot
    eps = []
    for d in dirs:
        eps += [json.load(open(p)) for p in glob.glob(os.path.join(d, "ep_*.json"))]
    eps = [e for e in eps if e.get("arm_forced") == arm]
    res, shapes = {}, {}
    n_planned = sum(1 for e in eps if sum(len(v) for v in e["trace"].values()) > 0)
    for g, names in GROUPS.items():
        w = np.maximum(np.asarray(pilot["e_phase"][g], float), SHAPE_FLOOR_RAD)      # fixed before the n = 59 sample is seen (independent of it)
        shapes[g] = w
        rows = [(e, _group_max(e, names)) for e in eps]
        rows = [(e, m) for e, m in rows if m is not None]
        n = len(rows)
        if n == 0:
            res[g] = dict(n=0)
            continue
        M = np.array([m for _, m in rows])
        r = (M / w).max(axis=1)
        s = float(r.max())
        res[g] = dict(n=n, n_not_done=int(sum(e["status"] != "done" for e, _ in rows)), scale=s, box_rad=[float(x) for x in s * w], episode_max_rad=[float(x) for x in M.max(axis=0)],
                      marginal_box_rad=[float(x) for x in M.max(axis=0)], ratio_p50=float(np.percentile(r, 50)), ratio_p95=float(np.percentile(r, 95)), confidence=float(1 - 0.95 ** n),
                      loo_exits=int(sum(r[i] > np.max(np.delete(r, i)) for i in range(n))) if n > 1 else None, pilot_box_rad=[float(x) for x in w],
                      by_prop={p: dict(n=int(sum(e.get("prop") == p for e, _ in rows)), ratio_max=float(max((r[i] for i, (e, _) in enumerate(rows) if e.get("prop") == p), default=0.0))) for p in PROPS})
    have = [g for g in GROUPS if res[g].get("n")]
    e_all = np.max([res[g]["box_rad"] for g in have], axis=0) if have else None
    card = dict(arm=arm, label=label, n_episodes=int(max((res[g].get("n", 0) for g in GROUPS), default=0)), n_attempted=len(eps), n_with_ticks=n_planned, n_refused_no_ticks=len(eps) - n_planned,
                status_counts={st: sum(e["status"] == st for e in eps) for st in sorted({e["status"] for e in eps})}, n_draw=n_draw, seed_stream=stream,
                population=dict(props=list(PROPS), dx=DX, dy=DY, spot_box_tag="ASSUMED", sim_seed="1000 + draw index (encoder noise)", start="READY", speed="x1", scene="h5 pick table, arm forced",
                                plan_cards=sorted({json.dumps(e.get("plan_cards")) for e in eps}), box_cards=sorted({json.dumps(e.get("box_cards")) for e in eps})),
                e_j_max_rad=None if e_all is None else [float(x) for x in e_all], e_phase_rad={g: res[g]["box_rad"] for g in have}, groups=res,
                method=("distribution-free order statistic per phase group: r = max_j err_j / w_j per episode (w = pilot box shape of the arm, floored at 0.05 rad), scale = max over the n_g episodes; the scaled box covers >= 95% of future "
                        "episode maxima of that group with confidence 1 - 0.95^n_g (stated per group in `groups`); per motion phase (USER 2026-12-10), no per-pick statement; valid for iid picks from the population above "
                        "that the planner admits"),
                box_exit_episodes=sum(1 for e in eps if e.get("box_exits")), pilot_card=pilot["path"], code=dict(script="world_model/v2/runs/house/pick/nero_track_card_n59.py"),
                refused_or_failed=[dict(prop=e.get("prop"), dx=e["dx"], dy=e["dy"], status=e["status"], error=(e["error"] or "")[:160]) for e in eps if e["status"] != "done"],
                model="TeleopSim h5 pick, arms=nero, PickSkill (per-arm entry gates) + FL-MPC 200 Hz; q = true data.qpos, q_ref = PickSkill.qref; simulation only (no hardware backlash, cables, thermal)")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, f"CARD_{arm}.json"), "w") as f:
        json.dump(card, f, indent=1)
    print(arm, "attempted", len(eps), "with ticks", n_planned, "status", card["status_counts"], "box_exit_episodes", card["box_exit_episodes"])
    for g in GROUPS:
        if res[g].get("n"):
            print(f"  {g:10s} n {res[g]['n']} (not done {res[g]['n_not_done']}) conf {res[g]['confidence']:.3f} scale {res[g]['scale']:.2f} LOO exits {res[g]['loo_exits']}  box", " ".join(f"{x:.3f}" for x in res[g]["box_rad"]))
    return card


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--arm", choices=("left", "right"), required=True)
    ap.add_argument("--stream", type=int, default=SEED_STREAM)
    ap.add_argument("--n-draw", type=int, default=90)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--out")
    ap.add_argument("--dirs", nargs="*")
    ap.add_argument("--pilot")
    ap.add_argument("--label", default="")
    a = ap.parse_args()
    if a.run:
        i, k = (int(x) for x in a.shard.split("/"))
        run(a.arm, (i, k), a.out, a.n_draw, a.stream)
    if a.aggregate:
        aggregate(a.arm, a.dirs, a.out, a.pilot, a.n_draw, a.stream, a.label)


if __name__ == "__main__":
    main()
