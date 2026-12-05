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


def test_early_return_is_a_lower_bound_for_arm_pairs():
    """clearance._dist skips GJK only when |origin_a - origin_b| - ra - rb > dmax (each hull lies within its radius of its geom origin); arm-vs-arm
    pairs, whose hull means sit up to 0.098 m off their origins, get the true distance (safety-math review 2026-12-03)."""
    m = BSW._episode(BSW.world_default("box_behind")).m
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    names = [m.geom(g).name for g in range(m.ngeom)]
    L = [g for g, n in enumerate(names) if n.startswith("left_arm_link") and n.endswith("_col")]
    R = [g for g, n in enumerate(names) if n.startswith("right_arm_link") and n.endswith("_col")]
    assert L and R
    for a in L:
        for b in R:
            Pa, _ = CL._hull_pts(m, a)
            Pb, _ = CL._hull_pts(m, b)
            true = CL._gjk(Pa @ d.geom_xmat[a].reshape(3, 3).T + d.geom_xpos[a], Pb @ d.geom_xmat[b].reshape(3, 3).T + d.geom_xpos[b])
            for dmax in (0.05, 0.10, 0.20):
                got = CL._dist(m, d, a, b, dmax)
                if true < dmax:                                      # the unsafe direction: reporting more than the true distance under the cap
                    assert got <= true + 1e-6, (names[a], names[b], dmax, got, true)
                else:
                    assert got == pytest.approx(dmax), (names[a], names[b], dmax, got, true)
