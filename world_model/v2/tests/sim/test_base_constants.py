"""The base driver, the base route planner and the base stop checker use the same timing constants.  SIMULATION ONLY.

drive.py, base_route.py and base_stop.py each hold PRE_STEER_MAX_S; swerve.py, base_route.py and base_stop.py hold SEG_TIMEOUT_S.
The checker may not import the driver (layer order), so the equality is checked here.
"""
from world_model.v2.envs.table_behind import base_episode as SM
from world_model.v2.robots.yor_base import drive as DR
from world_model.v2.robots.yor_base import swerve as SW
from world_model.v2.stack.checks import base_stop as BS
from world_model.v2.planners import base_route as BR


def test_pre_steer_max_s_equal():
    assert DR.PRE_STEER_MAX_S == BR.PRE_STEER_MAX_S == BS.PRE_STEER_MAX_S


def test_seg_timeout_s_equal():
    assert SW.SEG_TIMEOUT_S == BR.SEG_TIMEOUT_S == BS.SEG_TIMEOUT_S


def test_level_table_one_object():
    assert SM.LEVELS is SW.LEVELS and SM.level_limits is SW.level_limits
    assert SW.level_limits("L1") == SW.Limits(v_max=0.25, a_max=0.25, w_max=0.5, alpha_max=0.5)
