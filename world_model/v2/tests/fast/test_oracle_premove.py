"""The mock oracle's pre-grasp base offsets (proposer/mock.py ORACLE_PREMOVE) cover exactly the worlds the MEASURED 11-20 grasp table classes as
base_move (runs/carry/run3_geo.py BASE_MOVE), and none of the default-grasp or no-grasp worlds.  A base_move world missing from the table is run with no
base move and fails on the joint limit.  Values = the first feasible cell of MEASURED
/common/users/ss5772/downloads/bimanual/2026-11-20_grasp_alternatives/02_per_world_json/w<ii>.json base_grid (smallest |dx|+|dy|, then |dyaw|)."""
from world_model.v2.proposer import mock as MK
from world_model.v2.runs.carry import run3_geo as R3


def test_premove_covers_base_move_class():
    assert set(MK.ORACLE_PREMOVE) == set(R3.BASE_MOVE)
    assert not set(MK.ORACLE_PREMOVE) & set(R3.DEFAULT_OK)


def test_premove_offsets_on_the_grid():
    for i, (dx, dy, dyaw) in MK.ORACLE_PREMOVE.items():
        assert (dx, dy, dyaw) != (0.0, 0.0, 0.0), i
        for v, step in ((dx, 0.05), (dy, 0.05), (dyaw, 5.0)):
            assert abs(v / step - round(v / step)) < 1e-9, (i, v)
