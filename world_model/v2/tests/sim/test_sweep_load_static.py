"""base sweep: a crate that rides with the base is no obstacle to the fingers; a crate that stays on its stand is.  SIMULATION ONLY."""
import numpy as np
import pytest

from world_model.v2.backends import base_sweep as BSW
from world_model.v2.envs.table_behind import worlds as SM


@pytest.fixture(scope="module")
def w6():
    return SM.behind_world("box_stand", 6)[1]


def test_sweep_load_static(w6):
    """the hold arms, the base 4 cm to the side: a crate that rides with the base is no obstacle to the fingers; a crate that stays on the counter is, and the worst pair names its wall."""
    p0 = BSW.start_pose(w6)
    hq = BSW.hold_q(w6)
    q = {s: np.asarray(hq[s], float) for s in ("left", "right")}
    poses = [(0, *p0), (1, p0[0], p0[1] + 0.04, p0[2])]
    r_static = BSW.sweep(w6, poses, q_hold=q, claw_frac=1.0, load_rides=False)
    assert r_static["min_dist"] < 0.005 and r_static["worst"]["group"] == "robot" and r_static["worst"]["pair"][1].startswith("box_wall"), r_static["worst"]
    ride = BSW.sweep(w6, poses, q_hold=q, obj_off=(0.0, 0.0, 0.2), claw_frac=1.0)
    assert not any(n.startswith(("box_", "tab_")) for n in ride["worst"]["pair"]) or ride["min_dist"] > 0.005, ride["worst"]
