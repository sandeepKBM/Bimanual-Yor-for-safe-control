"""`--pick-table off`: the pick props stand on the scene's own furniture; the shield grid holds the pick table, the props and the furniture tops (bug B21).
Reads the house val_5 / office MJCF and builds TeleopSim (task="pick") three times; no GL, no network."""
import numpy as np
import mujoco
import pytest

from world_model.v2.core.worlds import pick_placement as PD
from world_model.v2.backends.house.pick import placement as PL
from world_model.v2.backends.house.pick import props as PP
from world_model.v2.backends.house.teleop import geom as GM
from world_model.v2.backends.house.teleop import occ_extra as OX


@pytest.mark.parametrize("scene", ["h5", "office"])
def test_placement_table_resolves_every_prop_onto_a_real_surface(scene):
    r = PL.resolve(scene)
    assert r.problems == [], r.problems
    m, d = PL.static_model(scene)
    table = PD.PLACEMENT[scene]
    assert set(r.props) == set(PP.PROPS)
    for name, (x, y, zc, yaw) in r.props.items():
        slot = table["props"][name]
        info = r.surfaces[slot.surface]
        hx, hy, h = PL.prop_half_extents(name)
        bottom = zc - h / 2
        # independent of the flat-top mask: rays at the centre and the four corners of the footprint hit THE surface body, and the prop bottom is within 2 mm of that top
        c, s = np.cos(yaw), np.sin(yaw)
        pts = [(x, y)] + [(x + c * f - s * l, y + s * f + c * l) for f in (-hx, hx) for l in (-hy, hy)]
        for px, py in pts:
            z, g = PL.ray_down(m, d, px, py)
            assert g >= 0 and int(m.geom_bodyid[g]) == info.body_id, (scene, name, "ray misses the surface body")
            assert abs(bottom - z) <= 0.002, (scene, name, bottom, z)
        assert info.on_flat(*np.array(pts).T).all(), (scene, name, "outside the flat top")
    # the stowed tray
    tx, ty, tyaw, tz = r.tray
    info = r.surfaces[table["tray"].surface]
    assert abs((tz - 0.006) - info.top) <= 0.002
    px, py = PL.footprint_points(tx, ty, tyaw, PD.TRAY_FOOTPRINT[1] / 2, PD.TRAY_FOOTPRINT[0] / 2)     # tray yaw is robot yaw + 90 deg
    assert info.on_flat(px, py).all()


@pytest.mark.parametrize("scene", ["h5", "office"])
def test_stand_off_poses_are_in_front_of_their_surface_and_clear_of_furniture(scene):
    r = PL.resolve(scene)
    m, d = PL.static_model(scene)
    for name, so in r.standoffs.items():
        info = r.surfaces[name]
        assert PL.chassis_conflicts(m, d, so) == [], (name, "chassis box overlaps static geometry")
        assert 0.0 <= so.lift <= PD.LIFT_RULE_MAX
        assert abs(so.lift - min(max(info.top - PD.REF_TABLE_TOP, 0.0), PD.LIFT_RULE_MAX)) < 1e-9
        # facing the surface: marching ahead along the chassis width, the nearest flat-top cell is CHASSIS_FRONT + STANDOFF_CLEAR from the base origin (+- 1 cm cell)
        c, s_ = np.cos(so.yaw), np.sin(so.yaw)
        first = []
        for lat in np.linspace(PD.CHASSIS["y"][0], PD.CHASSIS["y"][1], 9):
            for f in np.arange(0.0, 1.6, 0.005):
                x, y = so.x + c * f - s_ * lat, so.y + s_ * f + c * lat
                if info.on_flat(x, y):
                    first.append(f)
                    break
        assert first and abs(min(first) - (PD.CHASSIS_FRONT + PD.STANDOFF_CLEAR)) < 0.015, (name, first)


@pytest.fixture(scope="module")
def sims():
    from world_model.v2.backends.house.teleop.sim import TeleopSim
    return dict(h5_off=TeleopSim("h5", task="pick", pick_table="off", seed=0),
                h5_on=TeleopSim("h5", task="pick", pick_table="on", seed=0),
                office_off=TeleopSim("office", task="pick", pick_table="off", seed=0))


def _settle(sim, n=30):
    from world_model.v2.backends.house.teleop.web import inputs as IN
    hub = IN.InputHub()
    for _ in range(n):
        sim.tick(hub.to_cmd(IN.Intent(), 1.0))


def _prop_contacts(sim):
    """{prop: {names of the bodies it touches}} (pp_* vs everything but the floor plane)."""
    m, d = sim.m, sim.d
    out = {}
    for i in range(d.ncon):
        c = d.contact[i]
        b = [m.body(m.geom_bodyid[g]).name or "" for g in (c.geom1, c.geom2)]
        for k in (0, 1):
            if b[k].startswith("pp_"):
                out.setdefault(b[k], set()).add(b[1 - k])
    return out


def test_office_pick_scene_builds_in_both_table_modes(sims):
    for key in ("office_off", "h5_on"):
        assert sims[key].task == "pick" and sims[key].d.time >= 0
    off = sims["office_off"]
    assert off.pick_table == "off" and off.pick_layout is not None
    names = {off.m.body(b).name for b in range(off.m.nbody)}
    assert "pickt_table" not in names and {"pp_bottle", "pp_mug", "pp_cube", "pp_crate"} <= names


@pytest.mark.parametrize("key", ["h5_off", "office_off"])
def test_props_rest_on_their_furniture_and_the_grid_marks_them(sims, key):
    sim = sims[key]
    _settle(sim, 40)
    lay = sim.pick_layout
    m, d = sim.m, sim.d
    contacts = _prop_contacts(sim)
    for name, (x, y, zc, yaw) in lay.props.items():
        try:
            b = m.body(name).id
        except KeyError:
            continue
        p = d.xpos[b]
        assert np.linalg.norm(p - np.array([x, y, zc])) < 0.005, (name, p, (x, y, zc))        # did not move while settling
        slot = PD.PLACEMENT[sim.scene.name]["props"][name]
        partners = contacts.get(name, set()) - {""}
        assert partners <= {PD.surfaces_of(sim.scene.name)[slot.surface].body}, (name, partners)     # touches its furniture and nothing else
        assert OX.occupied_at(sim.occ_ctrl, p[0], p[1]), (name, "grid does not mark the prop")
    # a furniture top used by picking is occupied in the shield grid (flat-top cells of every surface), whatever the house grid already held
    for sname, info in lay.surfaces.items():
        iy, ix = np.nonzero(info.flat)
        sel = np.linspace(0, len(iy) - 1, 40).astype(int)
        xs, ys = info.x0 + (ix[sel] + 0.5) * PL.CELL, info.y0 + (iy[sel] + 0.5) * PL.CELL
        assert all(OX.occupied_at(sim.occ_ctrl, x, y) for x, y in zip(xs, ys)), sname
    assert sim.occ.occ is not sim.occ_ctrl.occ                       # the static truth grid is a different array (metrics unchanged)


def test_pick_table_on_adds_the_table_and_the_props_to_the_shield_grid_only(sims):
    sim = sims["h5_on"]
    from world_model.v2.backends.house.pick import props as P
    m, d = sim.m, sim.d
    tb = m.body(P.TABLE_NAME).id
    c = d.xpos[tb]
    assert OX.occupied_at(sim.occ_ctrl, c[0], c[1]) and not OX.occupied_at(sim.occ, c[0], c[1])   # table centre: in the shield grid, not in the static house grid
    for name in sim.rig.info["pick_props"]:
        p = d.xpos[m.body(name).id]
        assert OX.occupied_at(sim.occ_ctrl, p[0], p[1]) and not OX.occupied_at(sim.occ, p[0], p[1])
    assert sim.occ_extra_cells > 1000
    ch = GM.boundary_pts(dict(x=list(PD.CHASSIS["x"]), y=list(PD.CHASSIS["y"])), step=0.02)
    # the legacy spawn keeps the chassis outside the shield's pick dock buffer: the shield does not push the base off the table at rest
    assert GM.wall_clearance(sim.occ_ctrl, sim.pose(), ch) >= PD.PICK_D_WALL_DOCK


@pytest.mark.parametrize("key", ["h5_off", "office_off"])
def test_teleport_to_every_stand_off_keeps_the_props_and_the_buffer(sims, key):
    sim = sims[key]
    ch = GM.boundary_pts(dict(x=list(PD.CHASSIS["x"]), y=list(PD.CHASSIS["y"])), step=0.02)
    before = {n: sim.d.xpos[sim.m.body(n).id].copy() for n in sim.rig.info["pick_props"]}
    for name, so in sim.pick_layout.standoffs.items():
        sim.teleport_standoff(name)
        _settle(sim, 60)
        pose = sim.pose()
        assert np.allclose(pose, so.pose, atol=1e-6)
        assert abs(sim.lift_actual() - so.lift) < 0.02, (name, sim.lift_actual(), so.lift)
        assert GM.wall_clearance(sim.occ_ctrl, pose, ch) >= PD.PICK_D_WALL_DOCK, name
    for n, p in before.items():
        assert np.linalg.norm(sim.d.xpos[sim.m.body(n).id] - p) < 0.01, n
