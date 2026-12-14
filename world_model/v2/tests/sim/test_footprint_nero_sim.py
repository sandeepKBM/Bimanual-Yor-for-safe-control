"""a built NERO TeleopSim: the fixed footprint it carries contains its hold box (re-derives geom.NERO_FP), and the stereo twin builds for NERO (F1, F2 of the T1 review).
OSMesa / CPU; builds the h5 scene twice (~10 s each)."""
import numpy as np
import pytest

from world_model.v2.backends.house.teleop import geom as GM
from world_model.v2.core.config import override


@pytest.fixture(scope="module")
def nero_sim():
    from world_model.v2.backends.house.teleop.sim import TeleopSim
    with override(arms="nero"):
        yield TeleopSim("h5", with_people=False)


def test_nero_fixed_footprint_contains_hold_box(nero_sim):
    sim = nero_sim
    b = GM.LiveFootprint(sim.m, pad=0.0).box(sim.d, sim.pose(), pad=0.0)
    assert sim.fp is GM.NERO_FP
    for k in ("x", "y"):
        assert sim.fp[k][0] <= b[k][0] and sim.fp[k][1] >= b[k][1], (k, b, sim.fp)
    assert abs(b["y"][0] - (-0.668)) < 2e-3 and abs(b["y"][1] - 0.249) < 2e-3          # the review's numbers
    assert sim._fp_pts[:, 1].max() >= b["y"][1] and sim._fp_pts[:, 1].min() <= b["y"][0]
    wall, pdist = sim.geometry_metrics()                                                # wall clearance uses the NERO boundary
    assert np.isfinite(wall)


def test_nero_twin_has_zed_cameras_and_texture(nero_sim, tmp_path, monkeypatch):
    import mujoco
    from world_model.v2.backends.house.stereo import twin as T
    monkeypatch.setattr(T, "OUT", tmp_path)
    m = T.build_twin_model(nero_sim)                                   # asserts the state layout equals the sim's and that the hook ran once for "nero"
    for nm in ("zed_left", "zed_right"):
        assert mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, nm) >= 0
    assert m.ntex > nero_sim.m.ntex
