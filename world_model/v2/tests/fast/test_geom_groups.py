"""tests/fast/test_geom_groups.py -- geom_prior.with_groups (one-group-at-a-time runs): resetting every group gives the nominal geometry,
resetting none gives the drawn world, `only` keeps just the named group."""
from world_model.v2.envs.table_behind.worlds import behind_world
from world_model.v2.nero.base import geom_prior as GP

FIELDS = ("obj_xy", "obj_yaw", "c2_dxy", "c2_yaw")
ALL = ("pos", "yaw", "goal")


def _w(d, i=4):
    return GP.apply(behind_world("box_stand", i, nominal=True)[1], d)


def _same(a, b):
    import numpy as np
    return all(np.allclose(np.atleast_1d(getattr(a, f)), np.atleast_1d(getattr(b, f)), atol=1e-12) for f in FIELDS)


def test_reset_all_is_nominal_and_none_is_drawn():
    d = GP.draw("box_stand", 4)
    assert _same(_w(GP.with_groups(d, reset=ALL)), behind_world("box_stand", 4, nominal=True)[1])
    assert _same(_w(GP.with_groups(d)), behind_world("box_stand", 4)[1])


def test_only_keeps_one_group():
    d = GP.draw("box_stand", 4)
    o = GP.with_groups(d, only=["yaw"])
    assert o["obj_yaw_deg"] == d["obj_yaw_deg"]
    assert all(o[k] == v for k, v in GP.nominal_values(d).items() if k != "obj_yaw_deg")
