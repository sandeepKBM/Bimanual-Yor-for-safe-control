"""test_hpp_pick_scene.py -- H2 task 2: the HPP obstacle scene of a teleop pick (backends/hpp_pick_scene.py): crop box, geom counts, no obstacle inside the crop dropped, no exception.
SIMULATION ONLY (builds the h5 and office pick scenes at their stand-offs).

    PYTHONPATH=. MUJOCO_GL=osmesa python -m pytest -q -p no:cacheprovider world_model/v2/tests/sim/test_hpp_pick_scene.py
"""
import mujoco
import numpy as np
import pytest

pin = pytest.importorskip("pinocchio")

from world_model.v2.core.config import override

CASES = [("h5", "worktop", "pp_bottle"), ("office", "desk", "pp_crate")]


@pytest.fixture(scope="module", params=CASES, ids=[f"{a}-{b}" for a, b, _ in CASES])
def scene(request, tmp_path_factory):
    sc, so, prop = request.param
    with override(arms="nero"):
        from world_model.v2.backends.house.teleop import sim as S
        sim = S.TeleopSim(sc, with_people=False, task="pick", pick_props="default", pick_table="off", seed=0)
        sim.teleport_standoff(so)
        for _ in range(25):
            sim.tick(S.Cmd())
        yield sim, prop, tmp_path_factory.mktemp(f"env_{sc}_{so}")


def test_crop_rect():
    from world_model.v2.backends import hpp_pick_scene as PS
    r = PS.crop_rect((0.0, 0.0), (3.0, -0.5), base_box_half=1.0, pad=1.2)
    assert r == pytest.approx((-2.2, -2.2, 4.2, 2.2))


def test_export_counts_and_no_drop_inside_crop(scene):
    sim, prop, out = scene
    from world_model.v2.backends import hpp_pick_scene as PS
    from world_model.v2.backends import pick_clearance as PCL
    m, d = sim.m, sim.d
    pc = PCL.PickClearance(m, d, ("left", "right"), prop, None)
    tc = d.xpos[m.body(prop).id][:2]
    crop = PS.crop_rect(sim.pose()[:2], tc)
    info = PS.export_env(out, pc, crop, 0.005)
    c = info["counts"]
    print(f"{prop}: crop {np.round(crop, 2).tolist()} counts {c}")
    assert c["exported"] == c["box"] + c["hull"] + c["floor"] == len(info["links"]) and c["floor"] == len(pc.floors) >= 1
    assert c["seen"] == c["exported"] + c["dropped_out_of_crop"]
    assert 0 < c["exported"] < c["seen"] and c["hull"] > 0 and c["box"] > 0
    # independent check against MuJoCo's own local bounding boxes (geom_aabb, rotated to the world): every collidable non-robot, non-target geom whose world xy box overlaps the crop is exported
    exported = {L["geom"] for L in info["links"]}
    from world_model.v2.backends import hpp_pick_export as PE
    robot = set(PE._subtree_bodies(m, m.body("yor_root").id))
    assert c["robot_chassis_skipped"] > 0 and not any(int(m.geom_bodyid[L["geom"]]) in robot for L in info["links"])
    n_checked = 0
    for g in pc.static:
        if int(m.geom_bodyid[g]) in robot:
            continue
        R = d.geom_xmat[g].reshape(3, 3)
        if int(m.geom_type[g]) == int(mujoco.mjtGeom.mjGEOM_MESH):          # a mesh: its own vertices (a rotated aabb is loose and would flag a geom that only its box corner touches)
            mi = int(m.geom_dataid[g])
            a0, n0 = int(m.mesh_vertadr[mi]), int(m.mesh_vertnum[mi])
            V = m.mesh_vert[a0:a0 + n0].astype(float)
            W = d.geom_xpos[g] + V @ R.T                                    # mesh_vert is stored in the geom frame (MuJoCo re-centres the mesh at compile)
            lo, hi = W[:, :2].min(0), W[:, :2].max(0)
            inside = hi[0] >= crop[0] and lo[0] <= crop[2] and hi[1] >= crop[1] and lo[1] <= crop[3]
        else:
            c = d.geom_xpos[g] + R @ m.geom_aabb[g][:3]
            h = np.abs(R) @ m.geom_aabb[g][3:]
            inside = c[0] + h[0] >= crop[0] and c[0] - h[0] <= crop[2] and c[1] + h[1] >= crop[1] and c[1] - h[1] <= crop[3]
        if inside:
            n_checked += 1
            assert g in exported, f"geom {m.geom(g).name} ({g}) overlaps the crop and was dropped"
    assert n_checked > 0
    assert not (exported & set(pc.target_geoms)) and len(pc.target_geoms) >= 1             # the target is the analytic box, not an obstacle


def test_urdf_loads_and_is_a_hull_or_box_per_link(scene):
    sim, prop, out = scene
    from world_model.v2.backends import hpp_pick_scene as PS
    from world_model.v2.backends import pick_clearance as PCL
    m, d = sim.m, sim.d
    pc = PCL.PickClearance(m, d, ("left", "right"), prop, None)
    crop = PS.crop_rect(sim.pose()[:2], d.xpos[m.body(prop).id][:2])
    info = PS.export_env(out, pc, crop, 0.005)
    model = pin.buildModelFromUrdf(info["urdf"])
    gm = pin.buildGeomFromUrdf(model, info["urdf"], pin.GeometryType.COLLISION)
    assert len(gm.geometryObjects) == len(info["links"])
    assert set(info["swept"]) == {L["link"] for L in info["links"] if L["kind"] != "floor"}
    assert all(v == pytest.approx(0.005) for v in info["swept"].values())


# PRE-REGISTERED (2026-12-10, before the run; FIRST RUN with the fixed pad: FAILED on 3 of 5 rows (h5, office pp_mug, pp_cube: 3 geoms within reach left out); fixed by crop_rect(reach=arm_reach_m), re-run below): crop pad (CROP_PAD_M 1.2 m, ASSUMED) pass rule = on each of the 5 smoke rows no collidable non-robot geom within BASE_BOX_HALF_M + the arm's
# sampled reach (arm_reach_m: MODEL from the MJCF joint ranges) of the start base (Chebyshev square) is left out of the crop.  Fail = the pad is too small: raise it.
SMOKE_ROWS = [("h5", "worktop", "pp_bottle"), ("office", "worktop", "pp_mug"), ("office", "worktop", "pp_bottle"), ("office", "worktop", "pp_cube"), ("office", "desk", "pp_crate")]


@pytest.mark.parametrize("sc,so,prop", SMOKE_ROWS, ids=[f"{a}-{b}-{c}" for a, b, c in SMOKE_ROWS])
def test_crop_pad_leaves_out_nothing_within_reach(sc, so, prop, tmp_path):
    with override(arms="nero"):
        from world_model.v2.backends.house.teleop import sim as S
        from world_model.v2.backends import hpp_pick_scene as PS
        from world_model.v2.backends import pick_clearance as PCL
        sim = S.TeleopSim(sc, with_people=False, task="pick", pick_props="default", pick_table="off", seed=0)
        sim.teleport_standoff(so)
        for _ in range(25):
            sim.tick(S.Cmd())
        m, d = sim.m, sim.d
        pc = PCL.PickClearance(m, d, ("left", "right"), prop, None)
        reach = max(PS.arm_reach_m(m, d, a) for a in ("left", "right"))
        crop = PS.crop_rect(sim.pose()[:2], d.xpos[m.body(prop).id][:2], reach=reach)
        info = PS.export_env(tmp_path, pc, crop, 0.005)
        half = PS.BASE_BOX_HALF_M + reach
        b0 = np.asarray(sim.pose()[:2], float)
        left = [r for r in info["dropped_xy"] if not (r[2] < b0[0] - half or r[0] > b0[0] + half or r[3] < b0[1] - half or r[1] > b0[1] + half)]
        print(f"{sc}/{so}/{prop}: reach {reach:.3f} m, base box {PS.BASE_BOX_HALF_M}, dropped {len(info['dropped_xy'])}, left out within reach {len(left)}")
        assert reach >= max(PS.arm_reach_sampled_m(m, d, a) for a in ("left", "right")) > 0.3      # the link-length sum bounds the sampled reach from above
        assert not left, f"{len(left)} geoms within {half:.2f} m of the base are outside the crop {np.round(crop, 2).tolist()}: {left[:3]}"
