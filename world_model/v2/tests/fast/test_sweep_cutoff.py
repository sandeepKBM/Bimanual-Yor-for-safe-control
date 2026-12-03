"""The base sweep's distance cut-off sits above its pass threshold (audit 2026-12-02, finding 1).

Before: distances were capped at DMAX = 0.10 m while the box_bookcase L3 threshold was 0.005 + 0.1216 = 0.1266 m, so that route
check could never pass; and pairs farther than 0.10 m were skipped before their margins were subtracted."""
import mujoco
import pytest
import numpy as np

from world_model.v2.backends import base_sweep as BSW
from world_model.v2.robots.nero_arm import clearance as CL

XML = """<mujoco><worldbody>
<geom name="a" type="box" size="0.05 0.05 0.05" pos="0 0 0"/>
<geom name="b" type="box" size="0.05 0.05 0.05" pos="{x} 0 0"/>
</worldbody></mujoco>"""


def _pair(gap):
    m = mujoco.MjModel.from_xml_string(XML.format(x=0.10 + gap))
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    return m, d


def test_cutoff_covers_threshold_and_margins():
    assert BSW.cutoff(0.005) == BSW.DMAX
    thr = 0.005 + 0.1216
    assert BSW.cutoff(thr) >= thr + BSW.CUTOFF_PAD
    assert BSW.cutoff(0.005, load_margin=0.02, pair_margin_max=0.09) >= 0.005 + 0.02 + 0.09 + BSW.CUTOFF_PAD


def test_hull_distance_measured_past_default_cap():
    m, d = _pair(0.20)
    assert abs(CL._dist(m, d, 0, 1) - CL._DMAX) < 1e-9                     # default cap unchanged for other callers
    got = CL._dist(m, d, 0, 1, dmax=BSW.cutoff(0.1266))
    assert abs(got - BSW.cutoff(0.1266)) < 1e-9                           # 0.20 m gap is still capped, now at 0.1366 > threshold
    m2, d2 = _pair(0.13)
    assert abs(CL._dist(m2, d2, 0, 1, dmax=BSW.cutoff(0.1266)) - 0.13) < 1e-6   # inside the raised cut-off: the true distance


def test_capped_pair_cannot_flip_ok():
    """a capped or skipped pair, minus every margin, still clears the threshold."""
    for clr, lm, pm in [(0.005, 0.0, 0.0), (0.1266, 0.0, 0.0), (0.005, 0.03, 0.092), (0.05, 0.02, 0.0)]:
        cut = BSW.cutoff(clr, lm, pm)
        assert cut - lm - pm >= clr + BSW.CUTOFF_PAD - 1e-12


@pytest.mark.parametrize("task", ["box_behind", "tray6_behind"])
def test_hull_mean_offsets_within_pad(task):
    """clearance._dist's early return is sound only while (robot or load hull mean offset) + (load or world hull mean offset) <= HULL_MEAN_PAD
    (safety-math review 2026-12-03; the sweep forms robot-vs-world, robot-vs-load and load-vs-world pairs, never arm-vs-arm)."""
    m = BSW._episode(BSW.world_default(task)).m
    base_root = m.body_rootid[m.body("base").id]
    valid = lambda g: bool(m.geom_contype[g] | m.geom_conaffinity[g]) and m.geom_type[g] in (
        mujoco.mjtGeom.mjGEOM_MESH, mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_CYLINDER)
    off = lambda g: float(np.linalg.norm(CL._hull_pts(m, g)[0].mean(0)))
    robot = [off(g) for g in range(m.ngeom) if valid(g) and m.body_rootid[m.geom_bodyid[g]] == base_root]
    other = [off(g) for g in range(m.ngeom) if valid(g) and m.body_rootid[m.geom_bodyid[g]] != base_root and m.geom(g).name != "floor"]
    assert max(robot) + max(other) <= CL.HULL_MEAN_PAD, (max(robot), max(other))
