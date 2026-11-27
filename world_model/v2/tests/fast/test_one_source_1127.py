"""one source for the bookcase route / insert length; per-task tables raise for an unknown task.  Values equal those recorded at HEAD 2941e52."""
import pytest

from world_model.v2.core import tasks as T
from world_model.v2.core.worlds import base_scene as B
from world_model.v2.runs import end_error_card as EC
from world_model.v2.runs.carry import assumed_sweep as AS


def test_bookcase_route_values_unchanged():
    assert T._BOOKCASE_ROUTE == ("RB", (("line", -0.5), ("turn", 180.0), ("line", 1.0), ("line", 0.25)))
    assert T.TASKS["box_bookcase"].routes == (T._BOOKCASE_ROUTE,)
    assert (B.BC_RETREAT_M, B.BC_ADVANCE_M, B.BC_INSERT_M) == (0.5, 1.25, 0.05)
    assert T.TASKS["box_bookcase"].insert_m == 0.05


def test_scene_derives_from_taskdef_source():
    kind_val = T.TASKS["box_bookcase"].routes[0][1]
    assert B.BC_RETREAT_M == -kind_val[0][1]
    assert B.BC_ADVANCE_M == sum(v for k, v in kind_val[2:])
    assert B.BC_INSERT_M == T.TASKS["box_bookcase"].insert_m


def test_task_tables_explicit_and_raise():
    assert EC.base_move_worlds("box_bookcase") == (5, 6, 22, 24, 29, 31, 41) == EC.BASE_MOVE_WORLDS
    assert AS.e1_worlds("box_bookcase") == (5, 6, 22, 24, 29, 31, 41)
    with pytest.raises(KeyError):
        EC.base_move_worlds("tray6_behind")
    with pytest.raises(KeyError):
        AS.e1_worlds("tray6_behind")
