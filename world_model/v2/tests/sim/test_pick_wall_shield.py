"""pick-mode wall rows with the ARM footprint (teleop/reach_over.py).  Before: the wall rows used the chassis box only, so the arms (0.27 m ahead of the chassis front) went into walls.
Builds the h5 NERO pick sim (OSMesa / CPU, ~15 s) and drives it; no network."""
import numpy as np
import pytest

from world_model.v2.backends.house.teleop import geom as GM
from world_model.v2.backends.house.teleop import reach_over as RO
from world_model.v2.backends.house.teleop import shield as SH
from world_model.v2.backends.house.teleop.web import inputs as IN
from world_model.v2.core.config import override
from world_model.v2.core.worlds import pick_placement as PD

WALL_START = (1.45, 2.45, 0.0)       # h5: facing +x in a free corridor, a tall wall 1.8 m ahead (found by scanning sim.occ_ctrl: free box x[-0.3, 1.0] y[-0.9, 0.5] around the pose)


@pytest.fixture(scope="module")
def sim():
    from world_model.v2.backends.house.teleop.sim import TeleopSim
    with override(arms="nero"):
        s = TeleopSim("h5", task="pick", pick_table="off", seed=0, with_people=False)
        _settle(s, 40)
        s.ro = RO.ReachOver(s)               # built at the settled hold pose, as the server builds it (Z_ARM_LOW is read from the arm pose at construction)
        yield s


def _settle(sim, n):
    hub = IN.InputHub()
    for _ in range(n):
        sim.tick(hub.to_cmd(IN.Intent(), 1.0))


def _shield(sim, reach):
    """the server's pick-mode shield (runs/house/teleop/web/server.py), with or without the reach-over arm rows."""
    cfg = SH.ShieldCfg(footprint="live")
    cfg.fp_wall = dict(x=list(PD.CHASSIS["x"]), y=list(PD.CHASSIS["y"]))
    cfg.d_wall_dock = PD.PICK_D_WALL_DOCK
    sh = SH.Shield(cfg, occ=sim.occ_ctrl, a_hw=sim.a_hw, reach=sim.ro if reach else None)
    sh.docks = [(so.x, so.y) for so in sim.pick_layout.standoffs.values()]
    return sh


def _arm_clearance(sim, ro):
    """min EDT distance [m] from the padded arm-hull boundary to an occupied cell of the shield grid with the reach-over cells removed (0 = touching or inside a wall; the EDT is not signed)."""
    pose = sim.pose()
    pts = ro.footprint_pts(sim)
    w = pts @ GM.rot(pose[2]).T + pose[:2]
    return float(ro.grid(sim.lift_actual()).lookup(w[:, 0], w[:, 1]).min())


def _drive_forward(sim, sh, n=700):
    hub = IN.InputHub()
    it = IN.Intent()
    it.ch["vx"] = 1.0
    for _ in range(n):
        safe, _info = sh.filter(sim, hub.to_cmd(it, 1.0))
        sim.tick(safe)
    return sim.pose().copy()


def test_arms_first_into_a_wall_chassis_only_lets_the_arms_in_and_arm_rows_stop_them(sim):
    ro = sim.ro
    out = {}
    for name, reach in (("chassis_only", False), ("arm_rows", True)):
        sim.teleport_base(*WALL_START, lift=0.0)
        _settle(sim, 20)
        pose = _drive_forward(sim, _shield(sim, reach))
        out[name] = (pose, _arm_clearance(sim, ro), GM.wall_clearance(sim.occ_ctrl, pose, GM.boundary_pts(dict(x=list(PD.CHASSIS["x"]), y=list(PD.CHASSIS["y"])), step=0.02)))
    print("wall drive:", out)
    # before: the chassis stops at the 0.10 m buffer and the arms (0.15 m ahead of the chassis front at the spawn pose) are in the wall
    assert out["chassis_only"][1] <= 0.005, out["chassis_only"]
    assert out["chassis_only"][2] == pytest.approx(0.10, abs=0.03)
    # after: the arm hull stops at the wall buffer (0.10 m, less the ~1 cm the stopping distance may eat); the chassis is then further back
    assert out["arm_rows"][1] >= 0.09, out["arm_rows"]
    assert out["arm_rows"][2] > out["chassis_only"][2] + 0.05
    assert out["arm_rows"][0][0] < out["chassis_only"][0][0] - 0.10


# worktop: the right arm at the hold pose is 0.6 mm (mj_geomDistance) from a house wine bottle standing on the counter, so the arm rows back the base off by about 1 cm (measured 0.7 and
# 1.4 cm in two runs); dining and chest: the arms are clear of everything above the top and the base does not move.
DOCK_TOL = {"worktop": 0.02, "dining": 0.01, "chest": 0.01}


@pytest.mark.parametrize("standoff", ["worktop", "dining", "chest"])
def test_standoff_dock_holds_with_the_furniture_top_under_the_arms(sim, standoff):
    so = sim.pick_layout.standoffs[standoff]
    sh = _shield(sim, True)
    sim.teleport_standoff(standoff)
    _settle(sim, 60)
    p0 = sim.pose().copy()
    labels = set()
    hub = IN.InputHub()
    for _ in range(100):
        safe, info = sh.filter(sim, hub.to_cmd(IN.Intent(), 1.0))
        sim.tick(safe)
        labels.add(info["label"])
    moved = np.linalg.norm(sim.pose()[:2] - p0[:2])
    assert np.allclose(p0, so.pose, atol=2e-3), (p0, so.pose)
    print("dock", standoff, "moved", round(float(moved), 4), "labels", labels, "lift", round(sim.lift_actual(), 3), "arm clearance", round(_arm_clearance(sim, sh.reach), 3), flush=True)
    assert moved < DOCK_TOL[standoff], (standoff, moved, labels)
