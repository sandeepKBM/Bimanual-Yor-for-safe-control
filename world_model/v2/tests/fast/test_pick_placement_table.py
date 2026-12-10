"""placement table of the pick props (core/worlds/pick_placement.py), the shield-grid augmentation (teleop/occ_extra.py) and the new settings.
No scene MJCF is loaded here: the table is checked as data, the grid on a 20-line synthetic model.  The tests that read the house / office MJCF are in tests/sim/test_pick_placement.py."""
import numpy as np
import mujoco
import pytest

from world_model.v2.core import config as CFG
from world_model.v2.core.worlds import pick_placement as PD
from world_model.v2.backends.house.pick import props as PP
from world_model.v2.backends.house.teleop import occ_extra as OX
from world_model.v2.backends.house.teleop import scene as SC
from world_model.v2.backends.house.teleop import shield as SH


@pytest.mark.parametrize("scene", sorted(PD.PLACEMENT))
def test_every_prop_and_the_tray_has_a_slot_on_a_declared_surface(scene):
    t = PD.PLACEMENT[scene]
    names = {s.name for s in t["surfaces"]}
    assert len(names) == len(t["surfaces"])
    assert set(t["props"]) == set(PP.PROPS), "one slot per prop of props.PROPS"
    for nm, slot in list(t["props"].items()) + [("tray", t["tray"])]:
        assert slot.surface in names, (nm, slot)
    for s in t["surfaces"]:
        assert s.side in PD.YAW_OF_SIDE and isinstance(s.u, float)
    # the crate and the basket are alternatives (props.SETS never holds both); every other pair of slots on one surface differs
    for a in PP.SETS.values():
        assert not ({"pp_crate", "pp_basket"} <= set(a))


def test_stand_off_frame_is_a_right_handed_robot_frame():
    for side in PD.YAW_OF_SIDE:
        yaw, f, l = PD.facing(side)
        assert abs(np.hypot(*f) - 1) < 1e-9 and abs(f[0] * l[0] + f[1] * l[1]) < 1e-9
        assert f[0] * l[1] - f[1] * l[0] > 0                      # left = fwd rotated +90 deg
    x, y = PD.slot_world((10.0, 4.0), np.pi / 2, PD.Slot("s", 0.5, 0.3))
    assert abs(x - 9.7) < 1e-9 and abs(y - 4.5) < 1e-9           # facing +y: 0.5 ahead is +y, 0.3 left is -x


def test_pick_table_setting_defaults_on_and_is_overridable():
    assert CFG.config().pick_table == "on"
    with CFG.override(pick_table="off"):
        assert CFG.config().pick_table == "off"
    with CFG.override(pick_table="garbage"):
        assert CFG.config().pick_table == "on"
    assert CFG.config().pick_table == "on"


def test_shield_wall_footprint_is_off_by_default():
    assert SH.ShieldCfg().fp_wall is None
    assert SH.Shield(SH.ShieldCfg())._pts_wall is None
    sh = SH.Shield(SH.ShieldCfg(fp_wall=dict(x=list(PD.CHASSIS["x"]), y=list(PD.CHASSIS["y"]))))
    assert sh._pts_wall is not None and len(sh._pts_wall) > 0


_XML = """<mujoco><worldbody>
  <geom name="floor" type="plane" size="5 5 0.1"/>
  <body name="pp_test" pos="1.0 1.0 0.85"><freejoint/><geom type="box" size="0.05 0.04 0.05" contype="1" conaffinity="1"/></body>
  <body name="tp_counter" pos="2.0 1.0 0"><geom type="box" size="0.30 0.25 0.02" pos="0 0 0.84" contype="1" conaffinity="1"/></body>
  <body name="rug" pos="3.0 1.0 0"><geom type="box" size="0.3 0.3 0.01" pos="0 0 0.01" contype="1" conaffinity="1"/></body>
  <body name="furn" pos="1.0 2.0 0"><geom type="box" size="0.4 0.3 0.45" pos="0 0 0.45" contype="1" conaffinity="1"/></body>
  <body name="elsewhere" pos="4.0 4.0 0"><geom type="box" size="0.2 0.2 0.2" pos="0 0 0.3" contype="1" conaffinity="1"/></body>
</worldbody></mujoco>"""


def _grid():
    res = 0.01
    return SC.OccGrid(res, 0.0, 0.0, np.zeros((500, 500), bool), np.full((500, 500), 9.0))


def test_grid_marks_a_prop_a_slab_and_a_furniture_top_and_leaves_the_rest():
    m = mujoco.MjModel.from_xml_string(_XML)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    g0 = _grid()
    bodies = OX.pick_bodies(m, extra_names=("furn",))
    assert {m.body(b).name for b in bodies} == {"pp_test", "tp_counter", "furn"}
    g1, n_new = OX.augment(g0, m, d, bodies)
    assert OX.occupied_at(g1, 1.0, 1.0)                       # the prop
    assert OX.occupied_at(g1, 2.2, 1.1) and OX.occupied_at(g1, 1.79, 0.76)      # the slab
    assert OX.occupied_at(g1, 1.0, 2.0) and OX.occupied_at(g1, 1.35, 2.25)      # the furniture top
    assert not OX.occupied_at(g1, 1.0, 1.2) and not OX.occupied_at(g1, 3.0, 1.0) and not OX.occupied_at(g1, 4.0, 4.0)   # free floor; a rug (top < 4 cm) is no obstacle; a body not asked for
    assert not g0.occ.any(), "the input grid is not modified"
    assert n_new == int(g1.occ.sum()) > 0
    assert g1.lookup(np.array([1.0]), np.array([1.0]))[0] == 0.0 and g1.lookup(np.array([1.0]), np.array([1.5]))[0] < 0.6
    # EDT is the distance to the nearest occupied cell centre
    assert abs(g1.lookup(np.array([1.0]), np.array([1.5]))[0] - 0.20) < 0.02       # nearest: the furniture edge at y = 1.7


def test_a_lifted_prop_keeps_its_start_footprint_marked():
    """static at build: the grid is rasterized once from the build pose; moving the prop afterwards does not clear its cells."""
    m = mujoco.MjModel.from_xml_string(_XML)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    g1, _ = OX.augment(_grid(), m, d, OX.pick_bodies(m))
    d.qpos[:3] = (1.0, 1.0, 1.3)
    mujoco.mj_forward(m, d)
    assert OX.occupied_at(g1, 1.0, 1.0)
    g2, _ = OX.augment(_grid(), m, d, OX.pick_bodies(m))     # a fresh raster of a prop entirely above the robot band (bottom >= 1.15 m) is not an obstacle
    assert not OX.occupied_at(g2, 1.0, 1.0)
