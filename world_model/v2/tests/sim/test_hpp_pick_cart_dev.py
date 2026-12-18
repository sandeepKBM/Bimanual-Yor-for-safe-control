"""test_hpp_pick_cart_dev.py -- the Cartesian hull-point deviation of the pick executor (executor/house/pick/cart_dev.py) and the arm path feed-forward (controllers set_ref_traj).  SIMULATION ONLY.

PRE-REGISTERED (2026-12-10): (1) the deviation of the sim's own state from a one-point reference of that state is < 1e-6 m; (2) a lift offset of 0.05 m gives a deviation of 0.05 m (+-1e-6); an arm joint offset
of 0.1 rad on joint 1 gives a deviation between 0.03 and 0.1 * 0.904 m (the MODEL lever sum from joint 1, arm_joint_levers_m); (3) the gripper jaws closing is not path error (< 1e-6 m change);
(4) with the default controller (no set_ref_traj) the velocity references stay the zeros object (bit-identical default); set_ref_traj gives the arm a trajectory and set_ref drops it again.

    PYTHONPATH=. MUJOCO_GL=osmesa python -m pytest -q -p no:cacheprovider world_model/v2/tests/sim/test_hpp_pick_cart_dev.py
"""
import numpy as np
import pytest

from world_model.v2.core.config import override


@pytest.fixture(scope="module")
def pick_sim():
    with override(arms="nero"):
        from world_model.v2.backends.house.teleop import sim as S
        sim = S.TeleopSim("h5", with_people=False, task="pick", pick_table="off", seed=0)
        sim.teleport_standoff("worktop")
        for _ in range(25):
            sim.tick(S.Cmd())
        yield sim, S


def _ref(cd, sim, dlift=0.0, dq=None):
    pose = np.asarray(sim.ctrl_pose(), float)
    q = np.array([sim.d.qpos[a] for a in cd.jq])
    if dq is not None:
        q = q + dq
    cd.set_reference(pose[None, :], np.array([sim.lift_actual() + dlift]), q[None, :], np.array([0.0]))


def test_deviation_of_the_state_from_itself_is_zero_and_levers_are_cartesian(pick_sim):
    from world_model.v2.backends import hpp_pick_scene as HPS
    from world_model.v2.executor.house.pick import cart_dev as CD
    sim, S = pick_sim
    cd = CD.CartDeviation(sim, "right")
    _ref(cd, sim)
    assert cd.deviation(0.0, 1.0) < 1e-6
    _ref(cd, sim, dlift=0.05)
    assert abs(cd.deviation(0.0, 1.0) - 0.05) < 1e-6
    dq = np.zeros(7)
    dq[0] = 0.1
    _ref(cd, sim, dq=dq)
    lev = HPS.arm_joint_levers_m(sim.m, sim.d, "right")
    dev = cd.deviation(0.0, 1.0)
    assert 0.03 < dev <= 0.1 * lev[0] + 1e-9, (dev, lev[0])
    assert lev[0] <= 1.23 + 1e-9                                                  # the skill's X_LEVER arm entry (1.23, sampled reach) is conservative against the link-length sum


def test_gripper_closing_is_not_path_error(pick_sim):
    from world_model.v2.executor.house.pick import cart_dev as CD
    from world_model.v2.robots.nero_arm import gripper as G
    sim, S = pick_sim
    cd = CD.CartDeviation(sim, "right")
    _ref(cd, sim)
    d0 = cd.deviation(0.0, 1.0)
    G.set_opening(sim.m, sim.d, "right", 0.0)
    import mujoco
    mujoco.mj_forward(sim.m, sim.d)
    assert abs(cd.deviation(0.0, 1.0) - d0) < 1e-6
    G.set_opening(sim.m, sim.d, "right", 1.0)
    mujoco.mj_forward(sim.m, sim.d)


def test_default_velocity_reference_is_the_zeros_object_and_set_ref_drops_the_trajectory(pick_sim):
    sim, S = pick_sim
    ctl = sim.ctl
    assert ctl.qde_ref is ctl.z and ctl.qdi_ref is ctl.z
    NP, nv = ctl.qe_ref.shape
    q = np.tile(ctl.qi_ref[0], (NP, 1)) + 0.01
    v = np.full_like(q, 0.1)
    ctl.set_ref_traj("right", q, v)
    assert ctl.qdi_ref is not ctl.z and np.allclose(ctl.qi_ref, q) and ctl.qde_ref is ctl.z
    ctl.set_ref(ctl.qe_ref[0], ctl.qi_ref[0])
    assert ctl.qde_ref is ctl.z and ctl.qdi_ref is ctl.z
