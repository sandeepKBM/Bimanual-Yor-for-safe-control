"""tests/sim/test_scene_data_build.py -- step 3.3: the scene builder reads the supports from the scene data: a new arrangement (here a 3-level shelf_unit) is data only."""
import numpy as np

from world_model.v2.backends.scenes import base_scene as BS
from world_model.v2.core.worlds import base_scene as CB
from world_model.v2.envs.table_behind.worlds import behind_world


def _scene_with_levels(n):
    sc = CB.scene_of("box_bookcase")
    sc["supports"] = [dict(s, levels=n) if s["type"] == "shelf_unit" else s for s in sc["supports"]]
    return sc


def test_three_level_shelf_unit_from_data():
    _, w = behind_world("box_bookcase", 3)
    sc = _scene_with_levels(3)
    spec = BS.build_spec(w, scene=sc)
    names = [g.name for g in spec.worldbody.geoms]
    assert "bookcase_mid" in names and "bookcase_mid2" in names and "bookcase_top" in names
    g2 = BS.bookcase_geometry(w)
    g3 = BS.bookcase_geometry(w, sc)
    assert g3["z_top_top"] > g2["z_top_top"] and g3["z_mid_bot"] == g2["z_mid_bot"]
    assert [round(b - a, 9) for a, b in BS.bookcase_boards(0.7, 0.35, 0.35, 0.02, 3)] == [0.02] * 3
    spec.compile()


def test_place_pose_one_implementation_reads_scene():
    for t, bc in (("box_bookcase", True), ("box_behind", False), ("tray6_behind", False)):
        _, w = behind_world(t, 2)
        assert BS.is_bookcase(w) is bc
        assert np.allclose(BS.place_pose_xy(w), BS.place_pose_xy(w, CB.scene_of(t)))
