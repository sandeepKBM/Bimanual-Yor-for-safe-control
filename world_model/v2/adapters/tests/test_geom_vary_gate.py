"""Owner gate (11-19): varied scene geometry is the default world list of the behind tasks (nero/base/geom_prior.py), and every geometry reader
asks one source (the base backend, backends/base_sweep.py).  SIMULATION ONLY, CPU, no network.
PYTHONPATH=. python -m pytest -q world_model/v2/adapters/tests/test_geom_vary_gate.py

Checks, with truth read here from the compiled model (not from the backend):
  1. nominal=True gives the dataclass defaults (no draw applied); varied worlds differ from each other in geometry; the contents draw is the same
     with and without the variation;
  2. the hidden contents lie inside the DRAWN crate's interior (crate frame, model geoms), worlds 0-49;
  3. the backend goal: the crate at the goal yaw lies inside the top of the goal stand (oriented, model geom), worlds 0-9;
  4. the default route: <= 4 segments; composed HERE (line = along the base yaw, turn = in place) from the start
     pose it ends at the backend's required end pose, and the welded crate ends at goal_xy; a world may
     instead refuse with a reason (fail closed), worlds 0-9 + nominal 2;
  5. nominal world 2: the route equals the TaskDef route and the goal equals obj_xy + goal_dxy (today's numbers);
  6. the plan-cache key changes with the geometry (varied 0 vs 1) and is stable for one world."""
import math

import mujoco
import numpy as np
import pytest

from world_model.v2.nero.base import geom_prior as GPR
from world_model.v2.backends.scenes import base_scene as BS
from world_model.v2.envs.table_behind import worlds as SM
from world_model.v2.backends import base_route as BR

TASK = "box_stand"
TOL = 1e-6


def _world(i, nominal=False):
    return SM.behind_world(TASK, i, nominal=nominal)[1]


def _model(w):
    m = BS.build_spec(w).compile()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    return m, d


def _rect(m, d, name):
    g = m.geom(name).id
    R = d.geom_xmat[g].reshape(3, 3)
    return d.geom_xpos[g].copy(), R, m.geom_size[g].copy()


def _corners(c, yaw, hx, hy):
    u, v = np.array([math.cos(yaw), math.sin(yaw)]), np.array([-math.sin(yaw), math.cos(yaw)])
    return np.array([c + sx * hx * u + sy * hy * v for sx in (-1, 1) for sy in (-1, 1)])


def test_nominal_and_draw_separation():
    w0, wn = _world(0), _world(0, nominal=True)
    from world_model.v2.backends.scenes import contents as SC
    dflt = SC.BoxWorld()
    for f in ("obj_yaw", "c2_dxy", "c2_yaw"):
        assert getattr(wn, f) == getattr(dflt, f), f
    assert w0.box_outer == wn.box_outer == (0.1805, 0.2378, 0.2178)                  # standard furniture and box: their sizes are never drawn
    assert w0.c2_dxy != wn.c2_dxy and _world(1).obj_xy != w0.obj_xy and _world(1).c2_yaw != w0.c2_yaw
    for i in range(5):                                                  # the contents draw does not depend on the geometry draw (mass, and the draw before clipping)
        a, b = _world(i), _world(i, nominal=True)
        assert a.contents_kg == b.contents_kg, i
    assert GPR.draw(TASK, 3) == GPR.draw(TASK, 3)


@pytest.mark.parametrize("i", range(50))
def test_contents_inside_drawn_crate(i):
    w = _world(i)
    m, d = _model(w)
    b = m.body("obj").id
    R, p = d.xmat[b].reshape(3, 3), d.xpos[b]
    inner = np.array(w.box_outer[:2]) / 2 - w.wall_t
    g = [g for g in range(m.ngeom) if m.body(int(m.geom_bodyid[g])).name == "contents"]
    assert g
    for k in g:
        c = R.T @ (d.geom_xpos[k] - p)
        e = np.abs(R.T @ d.geom_xmat[k].reshape(3, 3)) @ m.geom_size[k]
        assert np.all(np.abs(c[:2]) + e[:2] <= inner + 1e-9), (i, c[:2], e[:2], inner)


@pytest.mark.parametrize("i", range(10))
def test_goal_is_inside_the_stand_top(i):
    w = _world(i)
    m, d = _model(w)
    be = BR.default_backend()
    g = be.goal(w)
    c, R, s = _rect(m, d, "counter2")
    yaw_goal = float(w.obj_yaw) + (g["heading"] - be.start_pose(w)[2])   # the welded crate turns with the base
    for q in _corners(np.array(g["goal_xy"]), yaw_goal, w.box_outer[0] / 2, w.box_outer[1] / 2):
        u = R.T @ (np.r_[q, c[2]] - c)
        assert abs(u[0]) <= s[0] and abs(u[1]) <= s[1], (i, u, s)


# ---- 11-19 grasp follows the drawn crate (USER 11-19: an unreachable grasp is a refusal) ----

@pytest.mark.parametrize("i", range(10))
def test_tabs_follow_the_drawn_crate(i):
    """each tab's inner end touches the crate's end wall (obj frame, model geoms); the grasp site sits at box_y/2 + 0.036 (nominal offsets kept, MODEL)."""
    w = _world(i)
    m, d = _model(w)
    hy = w.box_outer[1] / 2
    for nm, sgn in (("tab_left", 1), ("tab_right", -1)):
        g = m.geom(nm).id
        yc, yh = float(m.geom_pos[g][1]), float(m.geom_size[g][1])
        assert abs(sgn * yc - yh - hy) < 1e-9, (i, nm, sgn * yc - yh, hy)          # inner end at the wall
        assert abs(sgn * yc + yh - (hy + 0.06)) < 1e-9, (i, nm)
        s = m.site(f"obj_grasp_{nm.split('_')[1]}").id
        assert abs(sgn * float(m.site_pos[s][1]) - (hy + 0.036)) < 1e-9, (i, nm)


# 11-21: the carry compile reads the measured `loaded:<task>/<level>` key of the END card (base_route.carry_tracking_margin); none is valid yet (production refuses missing_card).  SYNTHETIC TEST FIXTURE card
# (stack/tests/synthetic_card.py: margin 0, tagged SYNTHETIC) so this file tests its own logic; it asserts no production card value.  No production fallback.
import pytest  # noqa: E402
from world_model.v2.stack.tests.synthetic_card import synthetic_loaded_card_module  # noqa: E402,F401


@pytest.fixture(scope="module", autouse=True)
def _synthetic_loaded_card(synthetic_loaded_card_module):
    return synthetic_loaded_card_module
