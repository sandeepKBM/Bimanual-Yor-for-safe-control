"""one source for the route of box_stand; per-task tables raise for an unknown task."""

from world_model.v2.core import tasks as T
from world_model.v2.core.worlds import base_scene as B


def test_scene_route_constants_equal_the_task_route():
    route = T.TASKS["box_stand"].routes[0][1]
    assert route == (("line", -B.RETREAT_M), ("turn", 180.0), ("line", B.ADVANCE_M))
