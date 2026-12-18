"""same-arm link clearance of the pick planner (USER 2026-12-09, option a): hull distance >= margin(A, B) = sum_j e_j rho_j(A, B) (MEASURED joint tracking error x MODEL link geometry)
instead of CLEARANCE_MIN, for two links of ONE arm.  SIMULATION ONLY, CPU, no stepping.

    PYTHONPATH=. python -m pytest -q -p no:cacheprovider world_model/v2/tests/sim/test_pick_samearm.py

The planner tests use a SYNTHETIC card (tmp_path) so that they do not move when the measured card is re-measured; the one test that reads the installed card only checks that it parses.
"""
import json

import mujoco
import numpy as np
import pytest

from world_model.v2.backends import pick_clearance as PCm
from world_model.v2.backends.pick_clearance import CLEARANCE_MIN, PickClearance
from world_model.v2.core.config import config, override
from world_model.v2.planners import pick_grasp as PG
from world_model.v2.tests.sim.test_pick_grasp import MUG, MUG_XY, SQ_HALF, SQ_XY, build, target_of

E_SYN = [0.001, 0.002, 0.003, 0.004, 0.005, 0.006, 0.007]       # synthetic per-joint errors [rad], all different: a hand check can tell which joints enter


def _card(tmp_path, e=E_SYN, name="CARD.json"):
    p = tmp_path / name
    p.write_text(json.dumps(dict(n_episodes=12, e_j_max_rad=list(e), code=dict(commit="test"))))
    return p


def _hand_rho(m, geom_name, joint_body_name, side="right"):
    """independent re-derivation of rho for one geom and one joint: |jnt_pos| + sum |body_pos| from the geom's body up to the joint's body + the largest distance of a hull vertex from
    the geom's body origin (read off the compiled hull; not the code under test)."""
    from world_model.v2.robots.nero_arm import clearance as CL
    g = m.geom(geom_name).id
    P, _ = CL._hull_pts(m, g)
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, m.geom_quat[g])
    vd = float(np.linalg.norm(P @ R.reshape(3, 3).T + m.geom_pos[g], axis=1).max())
    jb = m.body(joint_body_name).id
    j = [jj for jj in range(m.njnt) if m.jnt_bodyid[jj] == jb][0]
    tot, b = 0.0, int(m.geom_bodyid[g])
    while b != jb:
        tot += float(np.linalg.norm(m.body_pos[b]))
        b = int(m.body_parentid[b])
    return float(np.linalg.norm(m.jnt_pos[j])) + tot + vd


def _gname(pc, n):
    return [g for g in pc.moving if pc.name(g) == n][0]


def test_rho_margin_hand_check_far_pair_and_special_pairs(tmp_path):
    """pairs with MORE than two joints between their bodies keep the rho margin sum_j e_j rho_j over the joints that move exactly one body (hand-derived rho)."""
    m, d, zc = build(MUG, MUG_XY)
    pc = PickClearance(m, d, ("right",), track_card=PCm.load_track_card(_card(tmp_path)))
    for gb in ("right_arm_gripper_base_col0", "right_arm_gripper_base_col3"):
        # link4 and gripper_base: joints 5, 6, 7 move the gripper base only -> three joints between them: rho form
        want = sum(E_SYN[k] * _hand_rho(m, gb, f"right_arm_link{k + 1}") for k in (4, 5, 6))
        got = pc.pair_margin("right_arm_link4_col", gb)
        assert got == pytest.approx(want, rel=1e-9, abs=1e-12), (gb, got, want)
        assert pc.pair_margin(gb, "right_arm_link4_col") == got                      # symmetric
        assert (_gname(pc, "right_arm_link4_col"), _gname(pc, gb)) not in pc.exact and (_gname(pc, gb), _gname(pc, "right_arm_link4_col")) not in pc.exact
    # rigidly attached links (no joint between them) cannot move relative to each other: margin 0
    assert pc.pair_margin("right_arm_link7_col", "right_arm_gripper_base_col0") == 0.0
    # a pair with a jaw body keeps CLEARANCE_MIN (the jaw angle is not a measured joint)
    fing = [n for n in (pc.name(g) for g in pc.moving) if "finger1" in n][0]
    assert pc.pair_margin("right_arm_link6_col", fing) == CLEARANCE_MIN
    assert pc.same_rec["rule"] == "track_margin" and pc.same_rec["e_j_max_rad"] == E_SYN and pc.same_rec["n_pairs"] == len(pc.same_pairs)
    # the exact pairs are exactly those with 1 or 2 joints between the bodies, and the record names the rest
    assert pc.same_rec["exact_pairs"] == len(pc.exact) > 0
    assert all(1 <= len(ex["J"]) <= 2 for ex in pc.exact.values())
    # every pair with 3+ joints between its bodies has the rho margin (hand-checked above) as its first test and branch-and-bound as the exact one
    g4, gb = _gname(pc, "right_arm_link4_col"), _gname(pc, "right_arm_gripper_base_col0")
    assert ((g4, gb) in pc.bnb or (gb, g4) in pc.bnb) and pc.same_rec["bnb_pairs"] == len(pc.bnb) > 0


def _box_samples(pc, ex, q, n=120, seed=3):
    """brute force: n random points of the error box [q_j - e_j, q_j + e_j] over the pair's joints (+ the box corners)."""
    rng = np.random.default_rng(seed)
    pts = [q.copy()]
    for _ in range(n):
        qq = q.copy()
        for k, j in enumerate(ex["J"]):
            qq[j] = q[j] + rng.uniform(-ex["e"][k], ex["e"][k])
        pts.append(qq)
    for sgn in np.ndindex(*(2,) * len(ex["J"])):
        qq = q.copy()
        for k, j in enumerate(ex["J"]):
            qq[j] = q[j] + (2 * sgn[k] - 1) * ex["e"][k]
        pts.append(qq)
    return pts


@pytest.mark.parametrize("names", [("right_arm_link5_col", "right_arm_gripper_base_col0"),    # two joints between (j6, j7)
                                   ("right_arm_link6_col", "right_arm_gripper_base_col0"),    # one joint (j7)
                                   ("right_arm_link2_col", "right_arm_link4_col")])           # two joints (j3, j4)
def test_exact_slack_matches_brute_force_over_the_error_box(tmp_path, names):
    """the exact slack (table minimum over the error box minus the grid gap) is a lower bound of the hull distance at every sampled point of the box, within the gap + the table's
    float32 rounding of the least sampled value, and is not more conservative than the rho margin."""
    m, d, zc = build(MUG, MUG_XY)
    e = [0.01, 0.02, 0.03, 0.04, 0.02, 0.05, 0.05]
    pc = PickClearance(m, d, ("right",), track_card=PCm.load_track_card(_card(tmp_path, e)))
    g, h = _gname(pc, names[0]), _gname(pc, names[1])
    key = (g, h) if (g, h) in pc.exact else (h, g)
    ex = pc.exact[key]
    rng = np.random.default_rng(11)
    lo, hi = m.jnt_range[[m.joint(f"right_arm_joint{j + 1}").id for j in range(7)]].T
    worst = 0.0
    for _ in range(6):
        q = rng.uniform(lo + 0.05, hi - 0.05)
        pc.set_jaw(0.0)
        slack = min(pc._box_min(ex, q), pc.dmax) - ex["gap"]
        dm = []
        for qq in _box_samples(pc, ex, q):
            pc.set_q({"right": qq})
            dm.append(PCm.pts_dist(pc._world(key[0]), pc._world(key[1]), pc.dmax, False))
        true_min = min(dm)
        assert slack <= true_min + 1e-6, (slack, true_min)                          # sound: never above the sampled truth
        assert true_min - slack <= ex["gap"] + 0.003 or true_min > pc.dmax, (slack, true_min, ex["gap"])    # tight: within the gap + the box-edge cells
        rho_slack = PCm.pts_dist(pc._world(key[0]), pc._world(key[1]), pc.dmax, False) - pc.same_margin[key]
        worst = max(worst, rho_slack - slack)
    assert worst <= ex["gap"] + 1e-6                                                # exact >= rho - gap
    assert ex["gap"] <= 0.002


def test_link5_gripper_base_distance_is_a_function_of_j7_only(tmp_path):
    """the geometry finding behind the exact rule: the hull distance link5|gripper_base moves with j7, j6 changes it by <= 1 mm; the exact margin therefore stays small where rho does not."""
    m, d, zc = build(MUG, MUG_XY)
    pc = PickClearance(m, d, ("right",), track_card=PCm.load_track_card(_card(tmp_path, [0.0, 0.0, 0.05, 0.0, 0.05, 0.05, 0.05])))
    g, h = _gname(pc, "right_arm_link5_col"), _gname(pc, "right_arm_gripper_base_col0")
    key = (g, h) if (g, h) in pc.exact else (h, g)
    ex = pc.exact[key]
    sl = []
    for k, j in enumerate(ex["J"]):                                                   # the part of the table inside the MJCF limits (the rest is the TABLE_EXT_RAD margin beyond them)
        lo_, hi_ = m.jnt_range[m.joint(f"right_arm_joint{j + 1}").id]
        sl.append(slice(int(np.ceil((lo_ - ex["lo"][k]) / ex["delta"][k])), int(np.floor((hi_ - ex["lo"][k]) / ex["delta"][k])) + 1))
    tab = ex["tab"][tuple(sl)]
    assert tab.min() > 0.0                                                            # never touching inside the limits
    assert ex["tab"].min() == 0.0                                                     # ... but touching just beyond them (why the tables extend past the limits)
    assert float(np.abs(np.diff(tab, axis=0)).max()) < 0.001 or float(np.abs(np.diff(tab, axis=1)).max()) < 0.001
    rho_margin = pc.same_margin[key]
    assert rho_margin > 0.015                                                         # rho margin 15+ mm vs the exact loss of a few mm
    q = np.array([0.3, 0.9, 0.0, 1.2, 0.0, 0.4, 0.65])
    pc.set_q({"right": q})
    dd = PCm.pts_dist(pc._world(g), pc._world(h), pc.dmax, False)
    exact_slack = min(pc._box_min(pc.exact[key], q), pc.dmax) - pc.exact[key]["gap"]
    assert dd - exact_slack < 0.006 and rho_margin > dd - exact_slack


def test_error_box_beyond_the_joint_limit_is_not_admitted(tmp_path):
    """review counterexample: right arm q6 = -0.73, q7 = -1.5708 (the joint-7 limit) with e6 = 0.031, e7 = 0.061: the error box reaches past the limit, where link5|gripper_base_col0 touches
    (0.000 mm near q6 = -0.76, q7 = -1.63).  A table that stopped at the limit admitted it with slack 0.198 mm; the table now extends TABLE_EXT_RAD beyond the limits."""
    m, d, zc = build(MUG, MUG_XY)
    e = [0.0, 0.0, 0.0, 0.0, 0.0, 0.031, 0.061]
    pc = PickClearance(m, d, ("right",), track_card=PCm.load_track_card(_card(tmp_path, e)))
    g, h = _gname(pc, "right_arm_link5_col"), _gname(pc, "right_arm_gripper_base_col0")
    key = (g, h) if (g, h) in pc.exact else (h, g)
    q = np.array([0.0, 0.5, 0.0, 1.0, 0.0, -0.73, -1.5708])
    slack = min(pc._box_min(pc.exact[key], q), pc.dmax) - pc.exact[key]["gap"]
    assert slack <= 0.0, slack                                                        # the box contains the touching point: refused
    pc.set_jaw(0.0)
    v, pair = pc.measure({"right": q}, target="none", depth=False)
    assert v < CLEARANCE_MIN, (v, pair)
    # brute force: the touching point is in the box
    worst = min(PCm.pts_dist(pc._world(key[0]), pc._world(key[1]), 1.0, False) for qq in (np.array([0, 0.5, 0, 1.0, 0, a, b]) for a in np.linspace(-0.76, -0.70, 7) for b in np.linspace(-1.5708 - 0.061, -1.5708, 13)) if not pc.set_q({"right": qq}))
    assert worst < 0.001
    # a box that leaves the table is refused, not decided with one node
    q_out = q.copy()
    q_out[6] = float(m.jnt_range[m.joint("right_arm_joint7").id][0]) - PCm.TABLE_EXT_RAD - 0.01
    assert pc._box_min(pc.exact[key], q_out) < 0.0


def test_each_arm_reads_its_own_card_and_the_cross_arm_use_is_recorded(tmp_path):
    left = _card(tmp_path, [0.01] * 7, "CARD.json")
    (tmp_path / "right_arm").mkdir()
    _card(tmp_path / "right_arm", [0.02] * 7, "CARD.json")
    with override(nero_track_card=str(left)):
        cl, cr = PCm.load_track_card(arm="left"), PCm.load_track_card(arm="right")
        assert cl["path"] == str(left) and not cl["cross_arm"]
        assert cr["path"] == str(tmp_path / "right_arm" / "CARD.json") and not cr["cross_arm"] and float(cr["e_j"][0]) == 0.02
    (tmp_path / "right_arm" / "CARD.json").unlink()
    with override(nero_track_card=str(left)):
        cr = PCm.load_track_card(arm="right")
        assert cr["path"] == str(left) and cr["cross_arm"]                             # the left card stands in: recorded as an assumption
        m, d, zc = build(MUG, MUG_XY)
        pc = PickClearance(m, d, ("right",))
        assert pc.same_rec["cross_arm"] is True and pc.same_rec["per_arm"]["right"]["cross_arm"] is True


def test_each_leg_uses_the_e_j_of_its_phase(tmp_path):
    """transit = TRANSIT; approach (pre-grasp, grasp, approach leg) = max(APPROACH, CLOSE); lift leg = LIFT; lift pose = max(LIFT, HOLD).  The far pair link4|gripper_base has the rho margin
    sum_j e_j rho_j (j = 5, 6, 7), so its margin per phase is hand-computable; a card without per-phase data gives every phase the all-phase e_j and says so."""
    pp = dict(TRANSIT=[0.05] * 7, APPROACH=[0.01] * 7, CLOSE=[0.002, 0.02, 0.002, 0.002, 0.002, 0.002, 0.002], LIFT=[0.02] * 7, HOLD=[0.03, 0.001, 0.03, 0.03, 0.03, 0.03, 0.03])
    p = tmp_path / "CARD.json"
    p.write_text(json.dumps(dict(n_episodes=3, e_j_max_rad=[0.05] * 7, per_phase={k: dict(max_rad=v) for k, v in pp.items()}, code=dict(commit="test"))))
    m, d, zc = build(MUG, MUG_XY)
    pc = PickClearance(m, d, ("right",), track_card=PCm.load_track_card(p))
    gb = "right_arm_gripper_base_col0"
    rho = [_hand_rho(m, gb, f"right_arm_link{k + 1}") for k in (4, 5, 6)]
    want = dict(all=[0.05] * 3, transit=[0.05] * 3, approach=[0.01, 0.01, 0.01], lift=[0.02] * 3, lift_pose=[0.03] * 3)
    for ph, e3 in want.items():
        pc.set_phase(ph)
        assert pc.pair_margin("right_arm_link4_col", gb) == pytest.approx(sum(a * b for a, b in zip(e3, rho)), rel=1e-9), ph
    assert pc.same_rec["phases"]["approach"]["right"]["e_j_max_rad"][1] == 0.02       # max(APPROACH, CLOSE) per joint
    assert pc.same_rec["phases"]["lift_pose"]["right"]["e_j_max_rad"][1] == 0.02          # max(LIFT .02, HOLD .001)
    with pytest.raises(ValueError):
        pc.set_phase("hold")
    q = _card(tmp_path, [0.04] * 7, name="plain.json")
    pc2 = PickClearance(m, d, ("right",), track_card=PCm.load_track_card(q))
    for ph in PCm.PHASES:
        pc2.set_phase(ph)
        assert pc2.pair_margin("right_arm_link4_col", gb) == pytest.approx(0.04 * sum(rho), rel=1e-9)
    assert "no per-phase data" in pc2.same_rec["phases"]["transit"]["right"]["source"]
    # the binding record of a report carries the phase of the configuration
    pc.set_phase("all")
    rep = pc.same_arm_report([({"right": np.array([0.3, 0.9, 0.0, 1.2, 0.0, 0.4, 1.4])}, 0.0, "transit")])
    assert rep["phase"] == "transit" and pc.phase == "all"


def test_measure_returns_the_equivalent_clearance(tmp_path):
    """value = slack + CLEARANCE_MIN for a same-arm pair (slack = hull distance - margin; for an exact pair the minimum over the error box minus the grid gap), so `value >=
    CLEARANCE_MIN` is `slack >= 0`; the binding pair report agrees with an independent loop."""
    m, d, zc = build(MUG, MUG_XY)
    pc = PickClearance(m, d, ("right",), track_card=PCm.load_track_card(_card(tmp_path, [0.05] * 7)))          # large errors: the same-arm pair binds
    q = np.array([0.3, 0.9, 0.0, 1.2, 0.0, 0.4, 1.4])
    pc.set_jaw(0.0)
    v, pair = pc.measure({"right": q}, target="none", depth=False)
    assert pair is not None and pc.pair_margin(*pair, v) is not None, pair
    g, h = _gname(pc, pair[0]), _gname(pc, pair[1])
    key = (g, h) if (g, h) in pc.same_margin else (h, g)
    pc.set_q({"right": q})

    def slack_of(k):
        if k in pc.exact:
            return min(pc._box_min(pc.exact[k], q), pc.dmax) - pc.exact[k]["gap"]
        return PCm.pts_dist(pc._world(k[0]), pc._world(k[1]), pc.dmax + pc.same_margin[k], False) - pc.same_margin[k]
    assert v == pytest.approx(slack_of(key) + CLEARANCE_MIN, abs=1e-9)
    rep = pc.same_arm_report([({"right": q}, 0.0)])
    best = min(slack_of(k) for k in pc.same_pairs)
    assert rep["slack_m"] == pytest.approx(best, abs=1e-9)
    assert rep["distance_m"] - rep["margin_m"] == pytest.approx(rep["slack_m"], abs=1e-9)
    assert pc.pair_margin(*pair, v) == pytest.approx(rep["margin_m"] if rep["pair"] in (pair, pair[::-1]) else pc.pair_margin(*pair, v))


def test_card_missing_falls_back_to_the_5mm_rule_and_says_so(tmp_path):
    m, d, zc = build(MUG, MUG_XY)
    with override(nero_track_card=str(tmp_path / "nope" / "CARD.json")):
        pc = PickClearance(m, d, ("right",))
        r = PG.plan_pick(m, d, target_of(MUG, MUG_XY, zc))
    assert pc.same_rec["rule"] == "clearance_min" and "FALLBACK" in pc.same_rec["why"] and "missing" in pc.same_rec["why"]
    assert set(pc.same_margin.values()) == {CLEARANCE_MIN}
    assert isinstance(r, PG.GraspPlan)
    assert r.same_arm["rule"] == "clearance_min" and "FALLBACK" in r.same_arm["why"] and r.same_arm["card"].endswith("nope/CARD.json")
    assert r.same_arm["binding"]["margin_m"] == CLEARANCE_MIN
    # identical to the explicit old rule
    r0 = PG.plan_pick(m, d, target_of(MUG, MUG_XY, zc), cfg=PG.PickCfg(same_arm_rule="clearance_min"))
    assert r.q == r0.q and r.clearance_min_m == r0.clearance_min_m and r.clearance_pair == r0.clearance_pair


@pytest.mark.parametrize("bad", ["not json", json.dumps(dict(e_j_max_rad=[0.1] * 6)), json.dumps(dict(e_j_max_rad=[0.1] * 6 + [-1.0])), json.dumps(dict(e_j_max_rad=[0.1] * 6 + [float("nan")]))])
def test_malformed_card_falls_back(tmp_path, bad):
    p = tmp_path / "CARD.json"
    p.write_text(bad)
    c = PCm.load_track_card(p)
    assert c["e_j"] is None and "unreadable" in c["reason"]


def test_installed_card_parses_and_is_the_default_path():
    c = PCm.load_track_card()
    assert str(c["path"]) == str(config().nero_track_card)
    assert c["e_j"] is not None, c["reason"]
    assert c["e_j"].shape == (7,) and c["n"] >= 10


def test_plan_records_rule_card_and_binding_pair(tmp_path):
    m, d, zc = build(MUG, MUG_XY)
    p = _card(tmp_path)
    with override(nero_track_card=str(p)):
        r = PG.plan_pick(m, d, target_of(MUG, MUG_XY, zc))
    assert isinstance(r, PG.GraspPlan)
    sa = r.same_arm
    assert sa["rule"] == "track_margin" and sa["card"] == str(p) and sa["e_j_max_rad"] == E_SYN and sa["card_n_episodes"] == 12
    b = sa["binding"]
    assert b["margin_m"] >= 0.0 and b["distance_m"] - b["margin_m"] == pytest.approx(b["slack_m"], abs=1e-12) and b["slack_m"] >= 0.0      # certified: slack >= 0 at every sample
    assert len(b["pair"]) == 2 and b["n_configs"] >= 6


def test_refusal_records_rule_and_binding_margin(tmp_path):
    """a refusal carries the rule and the card; a same-arm binding pair is reported as distance < margin."""
    m, d, zc = build(SQ_HALF, SQ_XY, table_top=0.84, table_half=(0.30, 0.12))
    tg = target_of(SQ_HALF, SQ_XY, zc, mass=(0.5, 0.8))
    p = _card(tmp_path, [0.05] * 7)                                    # exaggerated errors: the same-arm margin refuses
    with override(nero_track_card=str(p)):
        r = PG.plan_pick(m, d, tg, cfg=PG.PickCfg(joint_margin_min_rad=0.03))
    assert isinstance(r, PG.PickRefusal) and r.code == "COLLISION", r
    sa = r.evidence["same_arm"]
    assert sa["rule"] == "track_margin" and sa["card"] == str(p)
    b = sa["binding"]
    if b["same_arm"]:
        assert b["distance_m"] < b["margin_m"] and "same-arm hull distance" in r.why and "margin" in r.why
    pay = PG.plan_pick(*build(MUG, MUG_XY, mass=7.0)[:2], target_of(MUG, MUG_XY, build(MUG, MUG_XY)[2], mass=(6.0, 7.0)))
    assert pay.code == "PAYLOAD" and "same_arm" in pay.evidence and "rule" in pay.evidence["same_arm"]


# ---- the jaws of the IDLE arm are not exempt from the target box (coordinator defect report, 2026-12-09)
def _idle_finger_scene():
    """left arm idle at its snapshot pose, right arm the driven one; the target box sits on a fingertip piece of the LEFT hand."""
    m, d, zc = build(MUG, MUG_XY)
    pc0 = PickClearance(m, d, ("left", "right"))
    pc0.set_q({})
    g = [g_ for g_ in pc0.fingers if pc0.side[g_] == "left"][-1]
    c = pc0._world(g).mean(axis=0)
    pc = PickClearance(m, d, ("left", "right"), "", (tuple(c), (0.02, 0.02, 0.02), 0.0))
    return m, d, pc, pc0.name(g)


def test_idle_arm_finger_is_checked_against_the_target():
    m, d, pc, fname = _idle_finger_scene()
    qr = pc.q0["right"]
    v, pair = pc.measure({"right": qr}, target="no_fingers", depth=True)         # only the right arm is driven; the left hand is idle
    assert pair == (fname, "target") or (pair[1] == "target" and pair[0].startswith("left_arm_finger")), pair
    assert v < 0.0, (v, pair)
    # the finger-vs-object row of the jaw check is for the driven arm's jaws only
    assert pc.finger_target_min({"right": qr}, depth=True) == pc.dmax or pc.finger_target_min({"right": qr}, depth=True) > 0.0
    # a DRIVEN arm's jaws stay exempt from the target (they may touch the object at the grasp)
    v2, pair2 = pc.measure({"left": pc.q0["left"], "right": qr}, target="no_fingers", depth=True)
    assert not (pair2 and pair2[1] == "target" and "finger" in pair2[0]), pair2
    # target="all" checks every finger
    v3, pair3 = pc.measure({"left": pc.q0["left"], "right": qr}, target="all", depth=True)
    assert pair3[1] == "target" and "finger" in pair3[0] and v3 < 0.0


# ---- the transit ends in a descent onto the pre-grasp (the via IK runs in the snapshot's frame)
def test_transit_ends_in_a_descent_onto_the_pregrasp(tmp_path):
    from world_model.v2.planners.house.pick import nero_plan as NP
    from world_model.v2.robots.nero_arm.srs_ik import SRSArm
    m, d, zc = build(MUG, MUG_XY, base_move=(-0.05, 0.0, 0.15))             # a moved base: the IK frame differs from the MJCF default frame the SRSArm is built in
    tg = target_of(MUG, MUG_XY, zc)
    with override(nero_track_card=str(_card(tmp_path))):
        plan = PG.plan_pick(m, d, tg)
        assert isinstance(plan, PG.GraspPlan), plan
        path, why, _ = NP._transit_leg(m, d, plan, tg, PG.PickCfg())
    assert path is not None, why
    side = plan.arms[0]
    arm = SRSArm(m, side)
    arm.refresh_base(d, sync_fk=True)
    tcp = [arm.fk(np.asarray(q, float))[:3, 3] for q in path[side]]
    end = arm.fk(np.asarray(plan.q[side]["pregrasp"], float))[:3, 3]
    assert np.allclose(tcp[-1], end, atol=1e-6)
    below_via = [p for p in tcp if p[2] - end[2] <= NP.VIA_RAISE_M[0] - 0.01]
    above = [p for p in tcp if p[2] - end[2] > NP.VIA_RAISE_M[0] - 0.01]
    assert above and below_via
    assert all(np.linalg.norm(p[:2] - end[:2]) < 0.02 for p in below_via[-6:]), [round(float(np.linalg.norm(p[:2] - end[:2])), 3) for p in below_via[-6:]]       # vertical to within 2 cm
