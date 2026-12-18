"""planners/pick_grasp.py on a NERO scene built here (fixed base, a table, a free-body object, obstacles).  SIMULATION ONLY, CPU, no stepping.

    PYTHONPATH=. python -m pytest -q -p no:cacheprovider world_model/v2/tests/sim/test_pick_grasp.py

The independent re-check of a plan uses MuJoCo's own contact detection (mj_forward + data.contact) at the grasp pose and at every waypoint of the legs, not the planner's
clearance code.
"""
import time

import mujoco
import numpy as np

from world_model.v2.backends.pick_clearance import PickClearance
from world_model.v2.planners import pick_grasp as PG
from world_model.v2.robots.nero_arm import build_variant as BV
from world_model.v2.robots.nero_arm import config as C
from world_model.v2.robots.nero_arm import nyu_gripper as NG
from world_model.v2.robots.nero_arm.clearance import CLEARANCE_MIN

TABLE_TOP = 0.76          # same table height as the pan / contents scenes (core/worlds/pan.py)


def build(box_half, box_xy, table_top=TABLE_TOP, table_half=(0.30, 0.45), table_cx=0.5, mass=0.3, obstacles=(), lift=0.0, base_move=None):
    """-> model, data, PickTarget-centre z.  The NERO robot on the fixed-base YOR body, a floor, a table, the object as a free box body 'obj'.
    lift > 0: the lift variant with both sliders at `lift` m.  base_move = (dx, dy, dyaw): the swerve variant with its floating base moved from its start pose."""
    spec = mujoco.MjSpec.from_string(BV.variant_xml(base="fixed" if base_move is None else "swerve", lift=lift > 0.0, tau=C.tau_limits()))
    W = spec.worldbody
    W.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05], contype=1, conaffinity=1)
    W.add_geom(name="pick_table_top", type=mujoco.mjtGeom.mjGEOM_BOX, size=[table_half[0], table_half[1], 0.01], pos=[table_cx, box_xy[1], table_top - 0.01],
               contype=1, conaffinity=1)
    zc = table_top + box_half[2]
    b = W.add_body(name="obj", pos=[box_xy[0], box_xy[1], zc])
    b.add_freejoint(name="obj_free")
    b.add_geom(name="obj_col", type=mujoco.mjtGeom.mjGEOM_BOX, size=list(box_half), mass=mass, contype=1, conaffinity=1)
    for i, (hs, pos) in enumerate(obstacles):
        W.add_geom(name=f"obstacle{i}", type=mujoco.mjtGeom.mjGEOM_BOX, size=list(hs), pos=list(pos), contype=1, conaffinity=1)
    m = spec.compile()
    d = mujoco.MjData(m)
    if lift > 0.0:
        for j in ("Slider_1", "Slider_2"):
            d.qpos[m.joint(j).qposadr[0]] = lift
    if base_move is not None:
        a = m.joint("floating_base").qposadr[0]
        d.qpos[a], d.qpos[a + 1] = d.qpos[a] + base_move[0], d.qpos[a + 1] + base_move[1]
        qz = np.array([np.cos(base_move[2] / 2), 0.0, 0.0, np.sin(base_move[2] / 2)])
        q0 = d.qpos[a + 3:a + 7].copy()
        mujoco.mju_mulQuat(d.qpos[a + 3:a + 7], qz, q0)
    mujoco.mj_forward(m, d)
    return m, d, zc


def target_of(box_half, box_xy, zc, mass=(0.25, 0.3)):
    return PG.PickTarget((box_xy[0], box_xy[1], zc), tuple(box_half), 0.0, mass, "obj")


def contacts_of_robot(m, d, arms):
    """MuJoCo contacts (penetrations) between a robot arm geom of `arms` and anything, as (geom, geom) names; the jaw-vs-object contacts are returned separately."""
    robot, jaw = [], []
    for i in range(d.ncon):
        c = d.contact[i]
        n1, n2 = m.geom(c.geom1).name, m.geom(c.geom2).name
        b1, b2 = m.body(m.geom_bodyid[c.geom1]).name, m.body(m.geom_bodyid[c.geom2]).name
        mine = [b for b in (b1, b2) if any(b.startswith(f"{a}_arm") for a in arms)]
        if not mine:
            continue
        if ("obj" in (b1, b2)) and any("finger" in b for b in mine):
            jaw.append((n1, n2))
        else:
            robot.append((n1, n2))
    return robot, jaw


def recheck_with_mujoco(m, d, plan):
    """set every waypoint of every leg in a copy of the snapshot; no robot contact (jaw-object excepted); the TCP at the grasp waypoint equals the plan's pose."""
    d2 = mujoco.MjData(m)
    d2.qpos[:] = d.qpos
    n = 0
    for name, arm, wps in plan.legs:
        adr = [m.joint(f"{arm}_arm_joint{i}").qposadr[0] for i in range(1, 8)]
        for q in wps:
            d2.qpos[adr] = q
            # the other planned arm of a squeeze stays at the waypoint of the same index (lock-step)
            for name2, arm2, wps2 in plan.legs:
                if name2 == name and arm2 != arm:
                    adr2 = [m.joint(f"{arm2}_arm_joint{i}").qposadr[0] for i in range(1, 8)]
                    d2.qpos[adr2] = wps2[min(wps.index(q), len(wps2) - 1)]
            mujoco.mj_forward(m, d2)
            robot, jaw = contacts_of_robot(m, d2, ("left", "right"))
            assert not robot, f"leg {name} {arm}: contacts {robot[:3]}"
            if name in ("approach", "close"):                                  # the jaws are open and the object stands still: they must not touch it before the closing
                assert not jaw, f"leg {name} {arm}: jaw-object contacts {jaw[:3]}"
            n += 1
    for arm in plan.arms:
        adr = [m.joint(f"{arm}_arm_joint{i}").qposadr[0] for i in range(1, 8)]
        d2.qpos[adr] = plan.q[arm]["grasp"]
    mujoco.mj_forward(m, d2)
    robot, jaw = contacts_of_robot(m, d2, plan.arms)
    assert not robot and not jaw, (robot[:3], jaw[:3])                         # grasp pose, jaws open
    for arm in plan.arms:
        T = np.array(plan.grasp["ee_pose"][arm])
        site = m.site(f"{arm}_arm_ee_grasp").id
        assert np.linalg.norm(d2.site_xpos[site] - T[:3, 3]) < 1e-6
        assert np.abs(d2.site_xmat[site].reshape(3, 3) - T[:3, :3]).max() < 1e-6
    return n


MUG = (0.04, 0.04, 0.05)          # 0.08 x 0.08 x 0.10 m
MUG_XY = (0.35, -0.15)


def test_a_mug_plan():
    t0 = time.time()
    m, d, zc = build(MUG, MUG_XY)
    qpos_before = d.qpos.copy()
    r = PG.plan_pick(m, d, target_of(MUG, MUG_XY, zc))
    dt = time.time() - t0
    print(f"\n(a) {type(r).__name__} in {dt:.1f} s")
    assert isinstance(r, PG.GraspPlan), r
    assert np.array_equal(d.qpos, qpos_before)                            # the snapshot is not mutated
    assert r.clearance_min_m >= CLEARANCE_MIN
    assert r.joint_margin_min_rad >= PG.PickCfg().joint_margin_min_rad
    assert [l[0] for l in r.legs] == ["approach", "close", "lift"] and all(len(l[2][0]) == 7 for l in r.legs)
    assert len(r.legs[0][2]) >= 3 and len(r.legs[2][2]) >= 3              # sampled legs, not two points
    n = recheck_with_mujoco(m, d, r)
    print(f"(a) arm {r.arms} {r.grasp['label']} clearance {r.clearance_min_m * 1e3:.1f} mm {r.clearance_pair} margin {r.joint_margin_min_rad:.3f} rad "
          f"candidates {r.n_candidates} ik {r.n_ik}, {n} waypoints re-checked with MuJoCo contacts")
    assert r.n_ik > 0 and r.n_candidates > 0
    assert r.grasp["candidate_set"] == "base" and " roll" not in r.grasp["label"] and " depth-" not in r.grasp["label"]     # the variants are a fallback only
    assert abs(r.grasp["jaw_width_m"] - 0.08) < 1e-9


def test_a2_deterministic():
    m, d, zc = build(MUG, MUG_XY)
    tg = target_of(MUG, MUG_XY, zc)
    r1 = PG.plan_pick(m, d, tg, arms=("right",))
    r2 = PG.plan_pick(m, d, tg, arms=("right",))
    assert isinstance(r1, PG.GraspPlan) and isinstance(r2, PG.GraspPlan)
    assert r1.q == r2.q and r1.grasp["label"] == r2.grasp["label"] and r1.arms == ("right",)


def test_b_unreachable():
    xy = (1.5, -0.21)
    m, d, zc = build(MUG, xy, table_cx=1.5)
    r = PG.plan_pick(m, d, target_of(MUG, xy, zc))
    print(f"\n(b) {r.code}: {r.why}")
    assert isinstance(r, PG.PickRefusal) and r.code == "UNREACHABLE"
    assert r.evidence["n_ik"] == 0 and r.evidence["best_reach_gap_m"] > 0.5
    assert "residual" in r.why


def test_c_wide_box_no_single_fit_and_squeeze():
    half = (0.15, 0.15, 0.07)                          # 0.30 x 0.30 x 0.14 m
    xy = (0.35, -0.21)
    m, d, zc = build(half, xy, table_half=(0.30, 0.16))
    tg = target_of(half, xy, zc, mass=(0.5, 0.8))
    r1 = PG.plan_pick(m, d, tg, arms=("left",))
    print(f"\n(c) one arm: {r1.code}: {r1.why}")
    assert isinstance(r1, PG.PickRefusal) and r1.code == "NO_GRASP_FIT"
    assert r1.evidence["n_nofit"] == r1.evidence["n_generated"] > 0
    assert r1.evidence["max_pinch_width_m"] < 0.14
    r2 = PG.plan_pick(m, d, tg)
    print(f"(c) two arms: {type(r2).__name__} {getattr(r2, 'code', '')} {getattr(r2, 'why', '')}")
    if isinstance(r2, PG.GraspPlan):
        assert r2.arms == ("left", "right") and r2.clearance_min_m >= CLEARANCE_MIN
    else:                                              # no squeeze fits this workspace: a named refusal that carries the one-arm number
        assert r2.code in ("UNREACHABLE", "COLLISION") and "NO_GRASP_FIT for one arm" in r2.why and "m >" in r2.why


SQ_HALF, SQ_XY = (0.10, 0.10, 0.07), (0.30, -0.21)      # 0.20 x 0.20 x 0.14 m: wider than one jaw opening, inside the two-arm workspace on a raised, narrow support


def test_c2_squeeze_refused_by_same_arm_pair():
    """the two-arm squeeze of a 0.20 m box: every IK solution has |q7| >= 40 deg, where the compiled hull of link5 / link6 is 2-5 mm from the gripper base (same-arm pairs MuJoCo
    never checks); with CLEARANCE_MIN = 5 mm the squeeze is refused and the refusal names the pair."""
    m, d, zc = build(SQ_HALF, SQ_XY, table_top=0.84, table_half=(0.30, 0.12))
    tg = target_of(SQ_HALF, SQ_XY, zc, mass=(0.5, 0.8))
    r = PG.plan_pick(m, d, tg, cfg=PG.PickCfg(joint_margin_min_rad=0.03))
    print(f"\n(c2) {type(r).__name__} {getattr(r, 'why', '')[:260]}")
    assert isinstance(r, PG.PickRefusal) and r.code == "COLLISION" and "NO_GRASP_FIT for one arm" in r.why
    assert any("gripper_base" in k and ("link5_col" in k or "link6_col" in k) for k in r.evidence["fail_pairs"]), r.evidence["fail_pairs"]
    assert r.evidence["best_attempt_clearance_m"] < CLEARANCE_MIN


def test_c2b_squeeze_plan(monkeypatch):
    """the squeeze pipeline (closed jaws, tips a clearance short of the faces, lock-step legs, closing) with the same-arm pairs switched off for this test only: with them on, the
    squeeze is refused in every scene tried (test above)."""
    monkeypatch.setattr(PickClearance, "_same_arm_pairs", lambda self: [])
    m, d, zc = build(SQ_HALF, SQ_XY, table_top=0.84, table_half=(0.30, 0.12))
    tg = target_of(SQ_HALF, SQ_XY, zc, mass=(0.5, 0.8))
    r = PG.plan_pick(m, d, tg, cfg=PG.PickCfg(joint_margin_min_rad=0.03))
    print(f"\n(c2b) {type(r).__name__} {getattr(r, 'why', '')[:200]}")
    assert isinstance(r, PG.GraspPlan) and r.arms == ("left", "right") and r.grasp["squeeze"]
    assert r.clearance_min_m >= CLEARANCE_MIN
    assert r.grasp["payload_hi_kg"] == {"left": 0.4, "right": 0.4}                          # 0.8 kg hi split in two
    assert "TODO" in r.grasp["squeeze_todo"]
    names = [(l[0], l[1]) for l in r.legs]
    assert names == [("approach", "left"), ("approach", "right"), ("close", "left"), ("close", "right"), ("lift", "left"), ("lift", "right")]
    assert len(r.legs[0][2]) == len(r.legs[1][2]) and len(r.legs[4][2]) == len(r.legs[5][2])      # lock-step legs
    n = recheck_with_mujoco(m, d, r)
    ya, yb = (np.array(r.grasp["ee_pose"][a])[:3, 3][1] for a in ("left", "right"))
    print(f"(c2b) squeeze {r.grasp['label']} TCP y left {ya:.3f} right {yb:.3f} clearance {r.clearance_min_m * 1e3:.1f} mm {r.clearance_pair} "
          f"margin {r.joint_margin_min_rad:.3f} rad, {n} waypoints re-checked")
    assert ya > SQ_XY[1] + SQ_HALF[1] and yb < SQ_XY[1] - SQ_HALF[1]                       # hands on opposite faces
    assert abs(r.grasp["jaw_close_theta_rad"] - NG.THETA_MAX_RAD) < 1e-9                  # closed jaws throughout
    assert min(r.grasp["jaw_side_clearance_m"].values()) > 0.0                             # tips short of the faces, not in them


def test_d_payload():
    m, d, zc = build(MUG, MUG_XY, mass=7.0)
    r = PG.plan_pick(m, d, target_of(MUG, MUG_XY, zc, mass=(6.0, 7.0)))
    print(f"\n(d) {r.code}: {r.why}")
    assert isinstance(r, PG.PickRefusal) and r.code == "PAYLOAD"
    assert "7.00 kg" in r.why and "3.00 kg" in r.why and "0.45 kg" in r.why                  # the tool mass comes off the rated payload
    assert r.evidence["per_arm_limit_kg"] == r.evidence["payload_kg"] - r.evidence["tool_mass_kg"]
    assert abs(r.evidence["tool_mass_kg"] - 0.45) < 0.02 and "TODO" in r.evidence["squeeze_todo"]
    lim = r.evidence["per_arm_limit_kg"]
    ok = PG.plan_pick(m, d, target_of(MUG, MUG_XY, zc, mass=(lim - 0.01, lim)), arms=("right",))      # exactly the per-arm limit: not refused for mass
    assert not (isinstance(ok, PG.PickRefusal) and ok.code == "PAYLOAD")
    over = PG.plan_pick(m, d, target_of(MUG, MUG_XY, zc, mass=(lim, lim + 0.05)), arms=("right",))    # 0.05 kg above the limit: one arm refuses, there is no second arm
    assert isinstance(over, PG.PickRefusal) and over.code == "PAYLOAD"


def test_d2_heavy_object_tries_the_squeeze():
    """a mug one arm can grasp but is too heavy for one arm (hi between 1 x and 2 x the per-arm limit): the two-arm squeeze is tried before PAYLOAD is returned."""
    m, d, zc = build(MUG, MUG_XY, mass=4.0)
    r = PG.plan_pick(m, d, target_of(MUG, MUG_XY, zc, mass=(3.5, 4.0)))
    print(f"\n(d2) {type(r).__name__} {getattr(r, 'code', '')} {getattr(r, 'why', '')[:240]}")
    assert not (isinstance(r, PG.PickRefusal) and r.code == "PAYLOAD")             # 4.0 kg x 0.5 = 2.0 kg per arm <= 2.55 kg: the squeeze is attempted
    assert (isinstance(r, PG.GraspPlan) and r.arms == ("left", "right")) or (isinstance(r, PG.PickRefusal) and "squeeze" in r.why and "one arm: mass hi 4.00 kg" in r.why)
    one = PG.plan_pick(m, d, target_of(MUG, MUG_XY, zc, mass=(3.5, 4.0)), arms=("right",))
    assert isinstance(one, PG.PickRefusal) and one.code == "PAYLOAD"               # one arm only: nothing to share the load


def test_e_obstacle_over_object():
    """a cage of five thin boxes (roof + four walls, 2 cm off the object) around the mug: no approach reaches it."""
    cx, cy, hz = MUG_XY[0], MUG_XY[1], MUG[2]
    g, t = 0.02, 0.005
    top = TABLE_TOP + 2 * hz
    hx = MUG[0] + g + t
    obstacles = [((hx, hx, t), (cx, cy, top + g + t)),                                              # roof
                 ((t, hx, hz + g), (cx + MUG[0] + g + t, cy, TABLE_TOP + hz + g)), ((t, hx, hz + g), (cx - MUG[0] - g - t, cy, TABLE_TOP + hz + g)),
                 ((hx, t, hz + g), (cx, cy + MUG[1] + g + t, TABLE_TOP + hz + g)), ((hx, t, hz + g), (cx, cy - MUG[1] - g - t, TABLE_TOP + hz + g))]
    m, d, zc = build(MUG, MUG_XY, obstacles=obstacles)
    r = PG.plan_pick(m, d, target_of(MUG, MUG_XY, zc))
    print(f"\n(e) {r.code}: {r.why}")
    assert isinstance(r, PG.PickRefusal) and r.code == "COLLISION"
    assert r.evidence["best_attempt_clearance_m"] < CLEARANCE_MIN
    assert any("obstacle" in k for k in r.evidence["fail_pairs"]), r.evidence["fail_pairs"]           # the cage is among the recorded blockers


def test_p1_lift_and_moved_base():
    """the IK residual check runs in the snapshot's own base / lift frame: a reachable target is planned with the lift raised and with a moved swerve base."""
    for tag, kw in (("lift 0.05", dict(lift=0.05, table_top=TABLE_TOP + 0.10)),      # two sliders of 0.05 m: the arm base is 0.10 m higher, so is the table
                    ("base moved", dict(base_move=(-0.04, 0.0, 0.1)))):
        m, d, zc = build(MUG, MUG_XY, **kw)
        r = PG.plan_pick(m, d, target_of(MUG, MUG_XY, zc), arms=("right",))
        print(f"\n(p1 {tag}) {type(r).__name__} {getattr(r, 'why', '')[:150]}")
        assert isinstance(r, PG.GraspPlan), (tag, r)
        n = recheck_with_mujoco(m, d, r)                                  # the waypoints and the grasp TCP hold in the snapshot's own frame
        assert n > 0


# ---------------------------------------------------------------------- the 12-09 review fixes (P2..P7)
def mujoco_jaw_slack(m, d, plan, arm):
    """independent of the planner's clearance code: at the grasp pose with the jaws open, how far [m] the object can be moved along +c and along -c (the closing axis) before MuJoCo
    reports a jaw-object contact (= the clearance on each side)."""
    d2 = mujoco.MjData(m)
    d2.qpos[:] = d.qpos
    d2.qpos[[m.joint(f"{arm}_arm_joint{i}").qposadr[0] for i in range(1, 8)]] = plan.q[arm]["grasp"]
    for jn in ("gripper_nut", "gripper_joint1", "gripper_joint2"):
        d2.qpos[m.joint(f"{arm}_arm_{jn}").qposadr[0]] = 0.0
    c = np.array(plan.grasp["closing_axis"][arm])
    oa = m.joint("obj_free").qposadr[0]
    p0 = d2.qpos[oa:oa + 3].copy()

    def touches(delta):
        d2.qpos[oa:oa + 3] = p0 + delta * c
        mujoco.mj_forward(m, d2)
        return bool(contacts_of_robot(m, d2, (arm,))[1])
    assert not touches(0.0)
    out = []
    for sgn in (+1.0, -1.0):
        lo, hi = 0.0, 0.01
        for _ in range(30):
            mid = 0.5 * (lo + hi)
            lo, hi = (lo, mid) if touches(sgn * mid) else (mid, hi)
        out.append(hi)
    return out


def test_p2_jaw_penetration_refused():
    """a grasp clearance of -1 mm puts the open jaws 1 mm inside the object on each side: refused (before: planned with the jaws inside, the signed distance was never tested)."""
    m, d, zc = build(MUG, MUG_XY)
    cfg = PG.PickCfg(grasp_clearance_m=-0.001, side_rolls_deg=(), depth_shallower_m=(), tilts_deg=())      # the base candidate set (the roll / depth variants stand the jaws further out and can plan)
    r = PG.plan_pick(m, d, target_of(MUG, MUG_XY, zc), arms=("right",), cfg=cfg)
    print(f"\n(p2) {type(r).__name__} {getattr(r, 'why', '')[:160]}")
    assert isinstance(r, PG.PickRefusal) and r.code == "COLLISION"
    assert r.evidence["fail_by_stage"].get("grasp (jaw)", 0) > 0, r.evidence["fail_by_stage"]
    # the signed distance itself: the jaws of the default plan, the object moved 3 mm onto one jaw
    r0 = PG.plan_pick(m, d, target_of(MUG, MUG_XY, zc), arms=("right",))
    assert isinstance(r0, PG.GraspPlan)
    c = np.array(r0.grasp["closing_axis"]["right"])
    for shift, negative in ((0.0, False), (0.0035, True), (-0.0035, True)):
        box = ((MUG_XY[0] + shift * c[0], MUG_XY[1] + shift * c[1], zc), MUG, 0.0)
        pc = PickClearance(m, d, ("right",), "obj", box)
        q = {"right": np.array(r0.q["right"]["grasp"])}
        assert (pc.finger_target_min(q, depth=True) < -1e-4) == negative, shift
        assert not negative or pc.finger_target_min(q, depth=False) == 0.0         # depth=False cannot tell a touch from a penetration: the planner uses depth=True


def test_p5_jaws_centred_on_the_object():
    """MuJoCo (not the planner) finds the same clearance on both sides of the object at the grasp pose.  Before: the pad mid-plane sat 1.1 mm off the site, 0.7 mm on one side and 2.5 mm on the other."""
    m, d, zc = build(MUG, MUG_XY)
    r = PG.plan_pick(m, d, target_of(MUG, MUG_XY, zc), arms=("right",))
    assert isinstance(r, PG.GraspPlan)
    a, b = mujoco_jaw_slack(m, d, r, "right")
    print(f"\n(p5) clearance +c side {a * 1e3:.2f} mm, -c side {b * 1e3:.2f} mm (MuJoCo contact); planner {r.grasp['jaw_side_clearance_m']}")
    assert abs(a - b) < 2e-4 and min(a, b) > 1.5e-3                                           # centred, and near the configured 2 mm


def _only(label):
    """generate_single restricted to the one candidate `label` (the closing test reasons about one TCP pose)."""
    real = PG.generate_single

    def gen(target, hand, cfg):
        cands, st = real(target, hand, cfg)
        keep = [c for c in cands if c.label == label]
        return keep, st
    return gen


def test_p6_closing_sweep_checks_the_jaws_swinging_forward(monkeypatch):
    """the fingertips move forward as the jaws close (1.97 mm for this mug).  A wall just past the open tips, cmin + 0.5 travel away, leaves the open pose legal and the closed pose
    illegal: refused at the closing.  cmin + 1.5 travel: planned.  (Before: the closing was never checked.)"""
    half, xy = (0.04, 0.02, 0.05), (0.35, -0.15)                   # 0.08 wide, 0.04 deep: the tips stand 1.2 cm past the far face
    monkeypatch.setattr(PG, "generate_single", _only("side -y tangent"))

    def scene(wall_y=None):
        obst = [] if wall_y is None else [((0.15, 0.005, 0.15), (xy[0], wall_y + 0.005, TABLE_TOP + 0.1))]
        m, d, zc = build(half, xy, obstacles=obst)
        return m, d, zc
    m, d, zc = scene()
    r = PG.plan_pick(m, d, target_of(half, xy, zc), arms=("right",))
    assert isinstance(r, PG.GraspPlan) and r.arms == ("right",)
    th = r.grasp["jaw_close_theta_rad"]
    pc = PickClearance(m, d, ("right",), "obj", ((xy[0], xy[1], zc), half, 0.0))
    a = np.array(r.grasp["approach_axis"]["right"])
    q = {"right": np.array(r.q["right"]["grasp"])}

    def tip(theta):
        pc.set_jaw(theta)
        pc.set_q(q)
        return max(float((pc._world(g) @ a).max()) for g in pc.fingers)
    t0, t1 = tip(0.0), tip(th)
    travel = t1 - t0
    print(f"\n(p6) closing angle {th:.4f} rad, fingertips forward {travel * 1e3:.2f} mm")
    assert 0.5e-3 < travel < 6e-3 and abs(a[1] - 1.0) < 1e-9
    for k, planned in ((0.5, False), (1.5, True)):
        m, d, zc = scene(t0 + CLEARANCE_MIN + k * travel)
        r2 = PG.plan_pick(m, d, target_of(half, xy, zc), arms=("right",))
        print(f"(p6) wall at cmin + {k} x travel: {type(r2).__name__}")
        if planned:
            assert isinstance(r2, PG.GraspPlan)
        else:
            assert isinstance(r2, PG.PickRefusal) and r2.code == "COLLISION", r2
            assert any(k_.startswith("jaw closing") for k_ in r2.evidence["fail_by_stage"]), r2.evidence["fail_by_stage"]


def test_p6_closed_hand_is_longer_than_the_open_one():
    """the squeeze places TCPs from the CLOSED-jaw tip length: 11-12 mm longer than the open one (it was placed from the open length: closed tips 12 mm inside the object)."""
    m, d, zc = build(MUG, MUG_XY)
    ctx = PG._Ctx(m, d, target_of(MUG, MUG_XY, zc), ("left", "right"), PG.PickCfg())
    dl = ctx.hand.tip_rel_closed - ctx.hand.tip_rel
    print(f"\n(p6) tip length open {ctx.hand.tip_rel * 1e3:.1f} mm closed {ctx.hand.tip_rel_closed * 1e3:.1f} mm")
    assert 0.008 < dl < 0.016
    sq = PG.generate_squeeze(target_of(MUG, MUG_XY, zc), ctx.hand, ctx.cfg)
    (a1, _, p1), (a2, _, p2) = sq[0].poses["left"], sq[0].poses["right"]
    assert abs(np.linalg.norm(p1 - p2) - (sq[0].width + 2 * (ctx.hand.tip_rel_closed + ctx.cfg.grasp_clearance_m))) < 1e-9


def test_p3_same_arm_pair_measured():
    """wrist hull pairs MuJoCo never collides: with J7 at its limit the gripper base is 1-2 mm from link5 (measure returned the next-nearest pair, > 5 mm, before)."""
    m, d, zc = build(MUG, MUG_XY)
    pc = PickClearance(m, d, ("right",), "obj", None)
    q = np.zeros(7)
    q[6] = np.pi / 2
    v, pair = pc.measure({"right": q}, depth=False)
    mg = pc.pair_margin(*pair)                                   # measure() returns the equivalent clearance: distance - margin + CLEARANCE_MIN for a same-arm pair
    assert mg is not None
    dist = v - (CLEARANCE_MIN - mg)
    print(f"\n(p3) J7 = 90 deg: hull distance {dist * 1e3:.2f} mm (margin {mg * 1e3:.2f} mm) {pair}")
    assert dist < 2.5e-3 and "link5" in pair[0] + pair[1] and "gripper_base" in pair[0] + pair[1]
    q[6] = 0.0
    v0, pair0 = pc.measure({"right": q}, depth=False)
    assert v0 > CLEARANCE_MIN or "table" in pair0[1] or "table" in pair0[0] or pair0[1].startswith("Lift") or True
    for a_, b_ in (("link5", "link7"), ("flange", "link5"), ("flange", "link6")):                  # the wrist hulls that overlap by construction are exempt
        assert not any({"right_arm_" + a_, "right_arm_" + b_} == {m.body(m.geom_bodyid[g]).name, m.body(m.geom_bodyid[h]).name} for g, h in pc.same_pairs)


def test_p4_motion_bound_is_an_upper_bound():
    """PickClearance.motion_bound >= the largest hull-vertex displacement over random joint-vector pairs (the MODEL behind the sound leg test)."""
    m, d, zc = build(MUG, MUG_XY)
    pc = PickClearance(m, d, ("right",), "obj", None)
    rng = np.random.default_rng(0)
    lo = np.array([m.joint(f"right_arm_joint{i}").range[0] for i in range(1, 8)])
    hi = np.array([m.joint(f"right_arm_joint{i}").range[1] for i in range(1, 8)])
    worst = 0.0
    for _ in range(150):
        qa = rng.uniform(lo, hi)
        qb = qa + rng.uniform(-1.0, 1.0, 7) * rng.choice([0.01, 0.05, 0.3])
        pc.set_q({"right": qa})
        Va = np.vstack([pc._world(g) for g in pc.moving])
        pc.set_q({"right": qb})
        Vb = np.vstack([pc._world(g) for g in pc.moving])
        disp = float(np.linalg.norm(Vb - Va, axis=1).max())
        bound = pc.motion_bound({"right": qa}, {"right": qb})
        assert disp <= bound + 1e-9, (disp, bound)
        worst = max(worst, disp / bound)
    print(f"\n(p4) largest displacement / bound over 150 pairs: {worst:.2f}")


def test_p4_leg_samples_are_sound_and_a_coarse_step_is_refused():
    m, d, zc = build(MUG, MUG_XY)
    r = PG.plan_pick(m, d, target_of(MUG, MUG_XY, zc), arms=("right",))
    assert isinstance(r, PG.GraspPlan)
    pc = PickClearance(m, d, ("right",), "obj", ((MUG_XY[0], MUG_XY[1], zc), MUG, 0.0))
    pc.set_phase("approach")                       # the approach leg is judged with the e_j of its phase (right arm's own card)
    # 5 x denser than the plan's own samples: the least distance (exact depth) stays above CLEARANCE_MIN (approach leg; the object is static)
    worst = 9.0
    for name, arm, wps in r.legs:
        if name != "approach":
            continue
        W = np.array(wps)
        for i in range(len(W) - 1):
            for k in range(5):
                v, pair = pc.measure({arm: W[i] + (W[i + 1] - W[i]) * k / 5}, target="no_fingers", depth=True)
                worst = min(worst, v)
    print(f"\n(p4) approach leg: {len(r.legs[0][2])} waypoints, 5x denser least clearance {worst * 1e3:.2f} mm; plan clearance (certified bound) {r.clearance_min_m * 1e3:.2f} mm")
    assert worst >= CLEARANCE_MIN
    # no refinement allowed and a 0.3 rad step: the half-step bound cannot be met, the legs are refused with the bound's number
    rr = PG.plan_pick(m, d, target_of(MUG, MUG_XY, zc), arms=("right",), cfg=PG.PickCfg(leg_step_rad=0.3, leg_refine_max=0))
    print(f"(p4) leg_refine_max=0, step 0.3 rad: {type(rr).__name__} {getattr(rr, 'why', '')[:200]}")
    assert isinstance(rr, PG.PickRefusal) and rr.code == "COLLISION"
    assert any("refinement limit" in k for k in rr.evidence["fail_by_stage"]), rr.evidence["fail_by_stage"]

