"""pick-mode wall rows with the ARM footprint (teleop/reach_over.py).  Before: the wall rows used the chassis box only, so the arms (0.27 m ahead of the chassis front) went into walls.
Builds the h5 NERO pick sim (OSMesa / CPU, ~15 s) and drives it; no network."""
import dataclasses

import numpy as np
import pytest
from scipy import ndimage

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
    """min EDT distance [m] from the padded arm-hull boundary of each arm to an occupied cell of the shield grid without the cells THAT arm is above (live lowest point; 0 = touching or inside)."""
    pose = sim.pose()
    out = np.inf
    for a in ro.arms(sim):
        w = a.pts @ GM.rot(pose[2]).T + pose[:2]
        out = min(out, float(ro.grid_z(a.z_low).lookup(w[:, 0], w[:, 1]).min()))
    return out


def _drive_forward(sim, sh, n=700):
    """-> (final pose, ticks with an arm geom touching a house geom, max arm joint error vs the hold reference [rad])."""
    from world_model.v2.runs.house.pick import smoke as SM
    hub = IN.InputHub()
    it = IN.Intent()
    it.ch["vx"] = 1.0
    c = sim.ctl
    touch, err = 0, 0.0
    for _ in range(n):
        safe, _info = sh.filter(sim, hub.to_cmd(it, 1.0))
        sim.tick(safe)
        touch += int(SM.furniture_contacts(sim) > 0)
        err = max(err, float(np.abs(sim.d.qpos[c.lq] - c.qe_ref).max()), float(np.abs(sim.d.qpos[c.rq] - c.qi_ref).max()))
    return sim.pose().copy(), touch, err


def test_arms_first_into_a_wall_chassis_only_lets_the_arms_in_and_arm_rows_stop_them(sim):
    ro = sim.ro
    out = {}
    for name, reach in (("chassis_only", False), ("arm_rows", True)):
        sim.teleport_base(*WALL_START, lift=0.0)
        _settle(sim, 20)
        pose, touch, err = _drive_forward(sim, _shield(sim, reach))
        out[name] = (pose, _arm_clearance(sim, ro), GM.wall_clearance(sim.occ_ctrl, pose, GM.boundary_pts(dict(x=list(PD.CHASSIS["x"]), y=list(PD.CHASSIS["y"])), step=0.02)), touch, err)
    print("wall drive:", out)
    # before: the chassis stops at the 0.10 m buffer and the arms (about 0.2 m ahead of the chassis front at the spawn pose) are driven into the wall.  The test reads that from the physics, not from
    # the grid: once an arm is pressed on the wall it is bent back (hull front 0.515 -> 0.411 m ahead of the base) and its padded hull rests on the wall face, which the 1 cm grid reads as 0.0 or 0.01 m.
    assert out["chassis_only"][3] > 0, ("no arm/house contact", out["chassis_only"])
    assert out["chassis_only"][4] > 0.3, ("arm not bent off its reference [rad]", out["chassis_only"])
    assert out["chassis_only"][2] == pytest.approx(0.10, abs=0.03)
    # after: the arm hull stops at the wall buffer (0.10 m, less the ~1 cm the stopping distance may eat); the chassis is then further back; no arm contact
    assert out["arm_rows"][1] >= 0.09, out["arm_rows"]
    assert out["arm_rows"][3] == 0, out["arm_rows"]
    assert out["arm_rows"][2] > out["chassis_only"][2] + 0.05
    assert out["arm_rows"][0][0] < out["chassis_only"][0][0] - 0.10


# At every stand-off the arms at the hold pose are at least the dock buffer (PD.PICK_D_WALL_DOCK) from every cell they are below the top of, so zero command means zero motion.
# (The h5 worktop stand-off used to sit with the right finger 2.2 cm inside a house wine bottle: it was moved 7 cm along the counter, core/worlds/pick_placement.py.)
DOCK_TOL = {"worktop": 0.01, "worktop_w": 0.01, "dining": 0.01, "chest": 0.01}


@pytest.mark.parametrize("standoff", ["worktop", "worktop_w", "dining", "chest"])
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
    assert _arm_clearance(sim, sh.reach) >= PD.PICK_D_WALL_DOCK, (standoff, _arm_clearance(sim, sh.reach))
    c = sim.ctl
    assert max(float(np.abs(sim.d.qpos[c.lq] - c.qe_ref).max()), float(np.abs(sim.d.qpos[c.rq] - c.qi_ref).max())) < 0.005


# ---------------------------------------------------------------------------------------------------- live arm height (R1)
def _block_ro(sim, ahead=(0.80, 1.60), half_y=(-0.85, 0.45), top=0.75):
    """a ReachOver whose grid also holds a synthetic block `ahead` (m ahead of the WALL_START pose, along +x) that is `top` m high: a furniture top lower than the hold-pose arms."""
    base = RO.ReachOver(sim)
    g = sim.occ_ctrl
    ix0, ix1 = int((WALL_START[0] + ahead[0] - g.x0) / g.res), int((WALL_START[0] + ahead[1] - g.x0) / g.res)
    iy0, iy1 = int((WALL_START[1] + half_y[0] - g.y0) / g.res), int((WALL_START[1] + half_y[1] - g.y0) / g.res)
    occ = g.occ.copy()
    occ[iy0:iy1, ix0:ix1] = True
    base.base = dataclasses.replace(g, occ=occ, edt=ndimage.distance_transform_edt(~occ) * g.res)
    base.hz = base.hz.copy()
    base.hz[iy0:iy1, ix0:ix1] = top
    base._cache, base._free_cache = {}, {}
    return base


class _HoldPoseRule:
    """the 97661e2 rule: every arm is at the hold pose height, z_low = Z_ARM_LOW + lift, whatever the joints do."""

    def __init__(self, ro, z0):
        self.ro, self.z0 = ro, z0                          # z0 = Z_ARM_LOW read with the arms at the hold pose (the fixture's `sim.ro`; a ReachOver built later would read the lowered arms)

    def arms(self, sim):
        out = self.ro.arms(sim)
        return [dataclasses.replace(a, z_low=self.z0 + sim.lift_actual()) for a in out]

    def __getattr__(self, k):
        return getattr(self.ro, k)


def _lower_arms(sim, n=70):
    hub = IN.InputHub()
    it = IN.Intent()
    it.ch["jz"] = -1.0
    for _ in range(n):
        sim.tick(hub.to_cmd(it, 1.0))
    _settle(sim, 40)


def _shield_with(sim, ro, occ):
    cfg = SH.ShieldCfg(footprint="live")
    cfg.fp_wall = dict(x=list(PD.CHASSIS["x"]), y=list(PD.CHASSIS["y"]))
    cfg.d_wall_dock = PD.PICK_D_WALL_DOCK
    sh = SH.Shield(cfg, occ=occ, a_hw=sim.a_hw, reach=ro)
    sh.docks = []
    return sh


def _hull_clearance_to(sim, grid):
    pose = sim.pose()
    return min(float(grid.lookup(*(a.pts @ GM.rot(pose[2]).T + pose[:2]).T).min()) for a in RO.ReachOver.arms(sim.ro, sim))


def test_arms_lowered_below_the_hold_pose_stop_before_a_furniture_top_between_them_and_the_hold_height(sim):
    sim.hold_arms()
    sim.teleport_base(*WALL_START, lift=0.0)
    _settle(sim, 30)
    z_hold = sim.ro.z0 + sim.lift_actual()
    _lower_arms(sim)
    z_arm = max(a.z_low for a in sim.ro.arms(sim))
    top = 0.5 * (z_arm + z_hold)
    print("hold z", round(z_hold, 3), "lowered arm z", round(z_arm, 3), "block top", round(top, 3), flush=True)
    assert z_arm < z_hold - 0.04, (z_arm, z_hold)                       # the jog really lowered both arms
    ro = _block_ro(sim, top=top)
    g = ro.base
    out = {}
    pose0 = sim.pose().copy()
    for name, rule in (("hold_pose_rule", _HoldPoseRule(ro, sim.ro.z0)), ("live_rule", ro)):
        sim.teleport_base(*WALL_START, lift=None)
        _settle(sim, 20)
        sh = _shield_with(sim, rule, g)
        pose = _drive_forward(sim, sh, n=500)[0]
        out[name] = (pose, _hull_clearance_to(sim, g))
    print("lowered-arm drive:", out, flush=True)
    # the old rule treats the block (top below the hold height) as something to reach over: only the chassis stops (0.10 m before the block), the lowered arms are in it
    assert out["hold_pose_rule"][1] <= 0.005, out["hold_pose_rule"]
    # the live rule keeps the arm hull at the wall buffer from it
    assert out["live_rule"][1] >= 0.09, out["live_rule"]
    assert out["live_rule"][0][0] < out["hold_pose_rule"][0][0] - 0.10
    sim.hold_arms()


def test_arm_over_furniture_it_is_below_is_never_pushed_and_never_driven_deeper(sim):
    sim.hold_arms()
    sim.teleport_base(WALL_START[0] + 0.40, WALL_START[1], WALL_START[2], lift=0.0)      # the lowered arms' hulls reach ~5 cm into the block (0.45 m ahead of the base; the block starts 0.80 m ahead of WALL_START)
    _settle(sim, 30)
    _lower_arms(sim)
    z_arm = max(a.z_low for a in sim.ro.arms(sim))
    ro = _block_ro(sim, ahead=(0.80, 1.60), top=z_arm + 0.04)
    sh = _shield_with(sim, ro, ro.base)
    sh.docks = [tuple(sim.pose()[:2])]                          # a dock: wall buffer 0.01 m (the chassis stands 0.105 m from the block, the lowered arms are 5 cm into it)
    arms = ro.arms(sim)
    q, e = ro.overlap(arms[0], ro.grid_z(arms[0].z_low), sim.pose())
    assert len(q) > 0, "the arm hull must overlap the block for this test"
    x0 = sim.pose().copy()
    hub = IN.InputHub()
    for cmd_name, vx, lo, hi in (("zero", 0.0, -0.001, 0.001), ("forward (deeper)", 1.0, -0.001, 0.002), ("backward (out)", -1.0, -9.0, -0.05)):
        sim.teleport_base(*x0, lift=None)
        sh.n_calls = 0; sh.a_prev_w = np.zeros(2)
        _settle(sim, 15)
        p0 = sim.pose().copy()
        it = IN.Intent()
        it.ch["vx"] = vx
        for _ in range(60):
            safe, info = sh.filter(sim, hub.to_cmd(it, 1.0))
            sim.tick(safe)
        dx = float(sim.pose()[0] - p0[0])
        print("overlap", cmd_name, "dx", round(dx, 4), "label", info["label"], flush=True)
        assert lo <= dx <= hi, (cmd_name, dx)
    sim.hold_arms()


# ---------------------------------------------------------------------------------------------------- the arms stay on their reference after a teleport (R2)
@pytest.mark.parametrize("standoff", ["worktop", "worktop_w", "dining", "chest"])
def test_arms_hold_their_reference_after_teleport_standoff(sim, standoff):
    sim.teleport_standoff(standoff)
    _settle(sim, 200)
    c = sim.ctl
    err = max(float(np.abs(sim.d.qpos[c.lq] - c.qe_ref).max()), float(np.abs(sim.d.qpos[c.rq] - c.qi_ref).max()))
    print("arm joint error after 200 ticks", standoff, round(err, 5), flush=True)
    assert err < 0.005, (standoff, err)
