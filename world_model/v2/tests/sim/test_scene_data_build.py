"""tests/sim/test_scene_data_build.py -- step 3.3: the place pose is one implementation, and it reads the supports from the scene data."""
import numpy as np

from world_model.v2.backends.scenes import base_scene as BS
from world_model.v2.core.worlds import base_scene as CB
from world_model.v2.envs.table_behind.worlds import behind_world


def test_place_pose_one_implementation_reads_scene():
    for t in ("box_stand", "box_behind", "tray6_behind"):
        _, w = behind_world(t, 2)
        assert np.allclose(BS.place_pose_xy(w), BS.place_pose_xy(w, CB.scene_of(t)))
