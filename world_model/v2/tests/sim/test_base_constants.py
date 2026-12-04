"""The base driver, the base route planner and the base stop checker use the same timing constants.  SIMULATION ONLY.

drive.py, base_route.py and base_stop.py each hold PRE_STEER_MAX_S; swerve.py, base_route.py and base_stop.py hold SEG_TIMEOUT_S.
The checker may not import the driver (layer order), so the equality is checked here.
"""
from world_model.v2.core import base_box as BX
from world_model.v2.envs.table_behind import base_episode as SM
from world_model.v2.robots.yor_base import drive as DR
from world_model.v2.robots.yor_base import swerve as SW
from world_model.v2.checks import base_stop as BS
from world_model.v2.backends import base_route as BR


def test_pre_steer_max_s_equal():
    assert DR.PRE_STEER_MAX_S == BR.PRE_STEER_MAX_S == BS.PRE_STEER_MAX_S
    assert DR.PRE_STEER_KINDS == BS.PRE_STEER_KINDS


def test_seg_timeout_s_equal():
    assert SW.SEG_TIMEOUT_S == BR.SEG_TIMEOUT_S == BS.SEG_TIMEOUT_S


def test_command_box_one_definition():
    b = BX.box_of(0.25)
    assert (b.v, b.a, b.w, b.alpha) == (0.25, 0.25, 0.5, 0.5)
    assert not hasattr(BX, "default_box") and not hasattr(SW, "LEVELS") and not hasattr(SM, "LEVELS")        # no second speed table
