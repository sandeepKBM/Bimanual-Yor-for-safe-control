"""K5a gate (owner-written, 11-16): object-world clearance in U (USER 11-16 D9, 5 mm ASSUMED).  SIMULATION ONLY.

  _box_sat         a lower bound on the true box-box distance (never above it), exact for axis-aligned face-face, negative when overlapping
  default record   the obj_world track key and the physics flag are always present (the row is always in U since 11-19)
  U table          tasks._u_carry lists obj_world_clear_m as a lower bound 0.005 m
"""
from __future__ import annotations

import numpy as np
import pytest
import mujoco

from world_model.v2.backends.carry import carry as CR
from world_model.v2.backends.carry import carry_cert as CC
from world_model.v2.backends.carry import envelope as E

TWO_BOXES = """<mujoco><worldbody>
<body name="a"><freejoint/><geom name="ga" type="box" size="0.10 0.05 0.02"/></body>
<body name="b" pos="0.5 0 0"><freejoint/><geom name="gb" type="box" size="0.03 0.07 0.04"/></body>
</worldbody></mujoco>"""


def _quat(rng):
    q = rng.normal(size=4)
    return q / np.linalg.norm(q)


def test_box_sat_is_a_lower_bound_and_exact_face_face():
    m = mujoco.MjModel.from_xml_string(TWO_BOXES)
    d = mujoco.MjData(m)
    ga, gb = m.geom("ga").id, m.geom("gb").id
    rng = np.random.default_rng(5)
    ft = np.zeros(6)
    n_checked = 0
    for _ in range(400):
        d.qpos[:3] = rng.uniform(-0.05, 0.05, 3)
        d.qpos[3:7] = _quat(rng)
        d.qpos[7:10] = rng.uniform(-0.4, 0.4, 3)
        d.qpos[10:14] = _quat(rng)
        mujoco.mj_forward(m, d)
        dist = mujoco.mj_geomDistance(m, d, ga, gb, 1.0, ft)
        sat, n = CR._box_sat(d, m, ga, gb)
        assert abs(np.linalg.norm(n) - 1.0) < 1e-9
        if dist > 0.01:                                   # GJK reliable here
            n_checked += 1
            assert sat <= dist + 1e-9, (sat, dist)
    assert n_checked > 100
    # axis-aligned, separated along x: exact
    d.qpos[:] = 0
    d.qpos[3] = d.qpos[10] = 1.0
    for gap in (0.001, 0.004, 0.02):
        d.qpos[7] = 0.10 + 0.03 + gap
        mujoco.mj_forward(m, d)
        sat, n = CR._box_sat(d, m, ga, gb)
        assert abs(sat - gap) < 1e-12 and abs(n[0] - 1.0) < 1e-12
    d.qpos[7] = 0.10                                      # overlapping by 3 cm along x
    mujoco.mj_forward(m, d)
    assert CR._box_sat(d, m, ga, gb)[0] < 0


def _episode(task, cell, seed=1):
    w = CC.sample_world(task, tuple(cell), np.random.default_rng(seed))
    return CR.CarryEpisode(w, a_plan=E.A_NOM, m_hat=0.0, fric_comp=True, weld_solref=CC.WELD_STIFF)


def test_default_record_has_obj_world_key():
    ep2 = _episode("pot", CC.cells("pot")[0][0])
    ep2.reset_track()
    assert ep2.u_obj is True and ep2.track["obj_world_clear_min"] == float("inf")
    assert ep2.physics_flags().get("u_obj_world") == pytest.approx(0.005)


def test_u_table_has_obj_world_row():
    from world_model.v2.core import tasks as TK
    names = [n for n, _ in TK.task("pot").U]
    assert "obj_world_clear_m" in names
    b = dict(TK.task("pot").U)["obj_world_clear_m"]
    assert b.lo == pytest.approx(0.005) and b.tag == "ASSUMED"
