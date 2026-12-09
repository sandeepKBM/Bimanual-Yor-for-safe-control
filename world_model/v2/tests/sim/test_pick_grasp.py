"""planners/pick_grasp.py on a NERO scene built here (fixed base, a table, a free-body object, obstacles).  SIMULATION ONLY, CPU, no stepping.

    PYTHONPATH=. python -m pytest -q -p no:cacheprovider world_model/v2/tests/sim/test_pick_grasp.py

The independent re-check of a plan uses MuJoCo's own contact detection (mj_forward + data.contact) at the grasp pose and at every waypoint of the legs, not the planner's
clearance code.
"""
import time

import mujoco
import numpy as np

from world_model.v2.planners import pick_grasp as PG
from world_model.v2.robots.nero_arm import build_variant as BV
from world_model.v2.robots.nero_arm import config as C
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
            n += 1
    for arm in plan.arms:
        adr = [m.joint(f"{arm}_arm_joint{i}").qposadr[0] for i in range(1, 8)]
        d2.qpos[adr] = plan.q[arm]["grasp"]
    mujoco.mj_forward(m, d2)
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


def test_c2_squeeze_plan():
    half = (0.10, 0.10, 0.07)                          # 0.20 x 0.20 x 0.14 m: wider than one jaw opening, inside the two-arm workspace on a raised, narrow support
    xy = (0.35, -0.21)
    m, d, zc = build(half, xy, table_top=0.84, table_half=(0.30, 0.12))
    tg = target_of(half, xy, zc, mass=(0.5, 0.8))
    cfg = PG.PickCfg(joint_margin_min_rad=0.03)        # this pose sits near the J4 limit: pre-grasp margin 0.039 rad
    r = PG.plan_pick(m, d, tg, cfg=cfg)
    print(f"\n(c2) {type(r).__name__} {getattr(r, 'why', '')}")
    assert isinstance(r, PG.GraspPlan) and r.arms == ("left", "right") and r.grasp["squeeze"]
    assert r.clearance_min_m >= CLEARANCE_MIN
    assert r.grasp["payload_hi_kg"] == {"left": 0.4, "right": 0.4}                          # 0.8 kg hi split in two
    names = [(l[0], l[1]) for l in r.legs]
    assert names == [("approach", "left"), ("approach", "right"), ("close", "left"), ("close", "right"), ("lift", "left"), ("lift", "right")]
    assert len(r.legs[0][2]) == len(r.legs[1][2]) and len(r.legs[4][2]) == len(r.legs[5][2])      # lock-step legs
    n = recheck_with_mujoco(m, d, r)
    ya, yb = (np.array(r.grasp["ee_pose"][a])[:3, 3][1] for a in ("left", "right"))
    print(f"(c2) squeeze {r.grasp['label']} TCP y left {ya:.3f} right {yb:.3f} clearance {r.clearance_min_m * 1e3:.1f} mm {r.clearance_pair} "
          f"margin {r.joint_margin_min_rad:.3f} rad, {n} waypoints re-checked")
    assert ya > xy[1] + half[1] and yb < xy[1] - half[1]                                   # hands on opposite faces


def test_d_payload():
    m, d, zc = build(MUG, MUG_XY, mass=5.0)
    r = PG.plan_pick(m, d, target_of(MUG, MUG_XY, zc, mass=(4.5, 5.0)))
    print(f"\n(d) {r.code}: {r.why}")
    assert isinstance(r, PG.PickRefusal) and r.code == "PAYLOAD"
    assert "5.00 kg" in r.why and "3.00 kg" in r.why
    ok = PG.plan_pick(m, d, target_of(MUG, MUG_XY, zc, mass=(2.9, 3.0)), arms=("right",))      # exactly the payload: not refused for mass
    assert not (isinstance(ok, PG.PickRefusal) and ok.code == "PAYLOAD")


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
