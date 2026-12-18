"""test_hpp_pick_export.py -- H2 task 1: the HPP robot export of the TELEOP model (backends/hpp_pick_export.py) is the teleop robot: same joints, ranges, link geometry, FK.  SIMULATION ONLY.

    PYTHONPATH=. MUJOCO_GL=osmesa python -m pytest -q -p no:cacheprovider world_model/v2/tests/sim/test_hpp_pick_export.py

The export reads the compiled teleop model (TeleopSim.m, h5 pick scene, arms=nero): ONE source.  Differences by construction (listed in the module doc, asserted below):
  * the lift is ONE joint `lift` = Slider_1 + Slider_2 (the MuJoCo equality Slider_1 = Slider_2; pinocchio has no coupling), the middle stage is a fixed link with the swept hull;
  * the claws are frozen at their opening (fully open on the open side), the nut body is not exported;
  * the base is the planar root (x, y, cos, sin) = the mocap base pose.
Pass thresholds are chosen here (ASSUMED): FK 1e-6 m / rad, joint ranges exact (1e-9).
"""
import pathlib

import mujoco
import numpy as np
import pytest

pin = pytest.importorskip("pinocchio")

from world_model.v2.core.config import override


@pytest.fixture(scope="module")
def tele(tmp_path_factory):
    with override(arms="nero"):
        from world_model.v2.backends.house.teleop import sim as S
        from world_model.v2.backends import hpp_pick_export as PE
        sim = S.TeleopSim("h5", with_people=False, task="pick", pick_props="default", seed=0)
        for _ in range(25):
            sim.tick(S.Cmd())
        out = tmp_path_factory.mktemp("pick_robot")
        ex = PE.export(out, sim.m, sim.d, open_sides=("left",))
        yield sim, ex, PE


def test_joint_names_and_ranges(tele):
    sim, ex, PE = tele
    m = sim.m
    from world_model.v2.robots.nero_arm import config as C
    want = ["lift"] + [n for s in ("left", "right") for n in C.joint_names(s)]
    assert ex["joints"] == want
    for s in ("left", "right"):
        for i, n in enumerate(C.joint_names(s)):
            lo, hi = m.jnt_range[m.joint(n).id]
            assert ex["limits"][n] == pytest.approx((lo, hi), abs=1e-9)
            assert (lo, hi) == pytest.approx(tuple(C.URDF_LIMITS[i]), abs=1e-9)
    s1, s2 = m.jnt_range[m.joint("Slider_1").id], m.jnt_range[m.joint("Slider_2").id]
    assert ex["limits"]["lift"] == pytest.approx((s1[0] + s2[0], s1[1] + s2[1]), abs=1e-9)
    pm = pin.buildModelFromUrdf(ex["urdf"], pin.JointModelPlanar())
    assert pm.nq == 19 and [pm.names[i] for i in range(2, pm.njoints)] == want
    for n in want:                                              # pinocchio limits = MJCF limits
        j = pm.joints[pm.getJointId(n)]
        lo, hi = ex["limits"][n]
        assert pm.lowerPositionLimit[j.idx_q] == pytest.approx(lo, abs=1e-9) and pm.upperPositionLimit[j.idx_q] == pytest.approx(hi, abs=1e-9)


def test_links_are_the_teleop_robot_subtree(tele):
    sim, ex, PE = tele
    m = sim.m
    root = m.body("yor_root").id
    sub = [m.body(b).name for b in PE._subtree_bodies(m, root)]
    assert ex["links"] == sub
    assert "tray" not in sub and "left_arm_nut" not in sub
    assert {"base_profile_short", "Lift_Middle", "Lift_Top", "left_arm_link7", "right_arm_gripper_base", "left_arm_finger1"} <= set(sub)


def _rand_q(ex, q0, rng):
    q = q0.copy()
    q[0] += rng.normal(0, 0.5)
    q[1] += rng.normal(0, 0.5)
    yaw = rng.uniform(-3, 3)
    q[2], q[3] = np.cos(yaw), np.sin(yaw)
    q[ex["q_map"]["lift"]] = rng.uniform(0.0, 0.416)
    for n, i in ex["q_map"].items():
        if "arm_joint" in n:
            lo, hi = ex["limits"][n]
            q[i] = rng.uniform(lo, hi)
    return q


def test_fk_and_geometry_frames(tele):
    """claw sites and every exported collision geom frame: pinocchio (URDF, planar root) vs mujoco (mocap base moved, sliders h / 2)."""
    sim, ex, PE = tele
    m = sim.m
    pm = pin.buildModelFromUrdf(ex["urdf"], pin.JointModelPlanar())
    pdt = pm.createData()
    gm = pin.buildGeomFromUrdf(pm, ex["urdf"], pin.GeometryType.COLLISION)
    gdt = pin.GeometryData(gm)
    # URDF <collision> order per link = the order of ex["geoms"] (one entry per element)
    by_link = {}
    for gi in ex["geoms"]:
        by_link.setdefault(gi["link"], []).append(gi)
    gobj = {}
    for i, go in enumerate(gm.geometryObjects):
        link = pm.frames[go.parentFrame].name
        gobj.setdefault(link, []).append(i)
    rng = np.random.default_rng(0)
    q0 = ex["state_to_q"](sim.d)
    scratch = mujoco.MjData(m)
    scratch.qpos[:] = sim.d.qpos
    worst_site = worst_geom = 0.0
    for _ in range(40):
        q = _rand_q(ex, q0, rng)
        ex["q_to_state"](q, scratch)
        for jn in ("gripper_nut", "gripper_joint1", "gripper_joint2"):          # the open side of the export is the left claw: fully open
            scratch.qpos[m.joint(f"left_arm_{jn}").qposadr[0]] = 0.0
        mujoco.mj_forward(m, scratch)
        pin.forwardKinematics(pm, pdt, q)
        pin.updateFramePlacements(pm, pdt)
        pin.updateGeometryPlacements(pm, pdt, gm, gdt)
        for s in ("left", "right"):
            site = m.site(f"{s}_arm_ee_grasp")
            Tb = pdt.oMf[pm.getFrameId(m.body(m.site_bodyid[site.id]).name)].homogeneous
            from world_model.v2.backends import hpp_export as HE
            Ts = Tb @ HE._T(m.site_pos[site.id], HE._quat_to_R(m.site_quat[site.id]))
            Rw = scratch.site_xmat[site.id].reshape(3, 3)
            worst_site = max(worst_site, np.abs(Ts[:3, 3] - scratch.site_xpos[site.id]).max(), np.abs(Ts[:3, :3] - Rw).max())
        for link, infos in by_link.items():
            ids = gobj[link]
            assert len(ids) == len(infos), (link, len(ids), len(infos))
            for gid, info in zip(ids, infos):
                if link == "Lift_Middle":
                    continue                                            # the swept hull sits on the stage at s1 = 0, which the sliders do not hold at h / 2
                M = gdt.oMg[gid]
                g = info["geom_id"]
                if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
                    worst_geom = max(worst_geom, np.abs(M.translation - scratch.geom_xpos[g]).max(), np.abs(M.rotation - scratch.geom_xmat[g].reshape(3, 3)).max())
                else:
                    worst_geom = max(worst_geom, np.abs(M.translation - scratch.geom_xpos[g]).max(), np.abs(M.rotation - scratch.geom_xmat[g].reshape(3, 3)).max())
    print(f"max FK error: sites {worst_site:.2e}, geom frames {worst_geom:.2e}")
    assert worst_site < 1e-6 and worst_geom < 1e-6


def test_link_shapes_equal_the_teleop_geoms(tele):
    """a box geom is the same box; a mesh geom is the convex hull of ALL its vertices (hull='full'), every mesh vertex inside the exported hull; the swept stage contains the stage at both ends."""
    sim, ex, PE = tele
    m = sim.m
    from scipy.spatial import ConvexHull
    gm = pin.buildGeomFromUrdf(pin.buildModelFromUrdf(ex["urdf"], pin.JointModelPlanar()), ex["urdf"], pin.GeometryType.COLLISION)
    pm = pin.buildModelFromUrdf(ex["urdf"], pin.JointModelPlanar())
    gobj = {}
    for i, go in enumerate(gm.geometryObjects):
        gobj.setdefault(pm.frames[go.parentFrame].name, []).append(go)
    seen = {"box": 0, "mesh": 0}
    for link in {gi["link"] for gi in ex["geoms"]}:
        infos = [gi for gi in ex["geoms"] if gi["link"] == link]
        for gi, go in zip(infos, gobj[link]):
            g = gi["geom_id"]
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
                assert np.allclose(np.asarray(go.geometry.halfSide), m.geom_size[g], atol=1e-9)
                seen["box"] += 1
            elif m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                me = int(m.geom_dataid[g])
                v = np.array(m.mesh_vert[m.mesh_vertadr[me]:m.mesh_vertadr[me] + m.mesh_vertnum[me]], float)
                pts = np.array([go.geometry.vertices()[i] for i in range(go.geometry.num_points)] if hasattr(go.geometry, "num_points") else go.geometry.vertices())
                if link != "Lift_Middle":
                    assert np.abs(ConvexHull(pts).volume - ConvexHull(v).volume) / ConvexHull(v).volume < 1e-6      # hull of all vertices
                hull = ConvexHull(pts)
                inside = lambda P: (hull.equations[:, :3] @ P.T + hull.equations[:, 3:4]).max(0)
                assert inside(v).max() < 1e-9                                                                   # every vertex inside
                if link == "Lift_Middle":
                    Rg = PE.HE._quat_to_R(m.geom_quat[g])
                    ax = np.asarray(m.jnt_axis[m.joint("Slider_1").id], float)
                    assert inside(v + Rg.T @ (ax * 0.208)).max() < 1e-9                                       # the stage at the top of its travel too
                seen["mesh"] += 1
    assert seen["box"] > 0 and seen["mesh"] > 20


def test_state_roundtrip(tele):
    sim, ex, PE = tele
    m = sim.m
    q = ex["state_to_q"](sim.d)
    assert q[ex["q_map"]["lift"]] == pytest.approx(min(max(sim.lift_actual(), 0.0), PE.H_MAX), abs=1e-12)     # clipped into the range (see the test below)
    assert np.hypot(q[0] - sim.base.x, q[1] - sim.base.y) < 1e-9
    assert np.arctan2(q[3], q[2]) == pytest.approx(sim.base.yaw, abs=1e-9)
    scratch = mujoco.MjData(m)
    scratch.qpos[:] = sim.d.qpos
    ex["q_to_state"](q, scratch)
    mujoco.mj_forward(m, scratch)
    assert np.abs(scratch.qpos[m.joint("left_arm_joint3").qposadr[0]] - sim.d.qpos[m.joint("left_arm_joint3").qposadr[0]]) < 1e-12


def test_state_outside_a_range_is_clipped_into_it(tele):
    """a settled lift sits a hair below 0 (-0.36 mm in test_pick_nero): HPP refuses a start outside its bounds, so state_to_q clips every joint into its range."""
    sim, ex, PE = tele
    d = mujoco.MjData(sim.m)
    d.qpos[:] = sim.d.qpos
    adr = [sim.m.joint(n).qposadr[0] for n in ("Slider_1", "Slider_2")]
    d.qpos[adr[0]], d.qpos[adr[1]] = -0.0002, -0.00015
    q = ex["state_to_q"](d)
    assert q[ex["q_map"]["lift"]] == 0.0
    lo, hi = ex["limits"]["left_arm_joint1"]
    d.qpos[sim.m.joint("left_arm_joint1").qposadr[0]] = hi + 0.01
    assert ex["state_to_q"](d)[ex["q_map"]["left_arm_joint1"]] == hi
