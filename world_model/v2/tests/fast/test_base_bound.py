"""checks/base_bound: the command box = min over the row inverses; the box passes every row, a bigger line / turn command fails one; refusals.  No sim."""
import math

import numpy as np
import pytest

from world_model.v2.checks import base_bound as BB
from world_model.v2.checks import base_motion as BM
from world_model.v2.checks import base_tip as T
from world_model.v2.checks.base_tip import Accel
from world_model.v2.core.worlds.objects import Contents
from world_model.v2.tests.fast.test_base_motion import C, Fake, FakeClaw

CAP = BB.Caps(v=1.0, a=1.0, w=1.57, alpha=1.57, src="test")
POLY = T.Polygon(-0.25, 0.3, -0.22, 0.2)
MM = T.MassModel(np.array([30.0, 8.0]), np.array([[0.0, 0.0, 0.4], [0.06, 0.02, 1.0]]), np.eye(3), np.array([0.05, 0.0, 0.8]))
CT = Contents(0.5, 3.0, np.array([[0.03, -0.02, 0.05], [-0.03, 0.02, 0.10]]))


def _inverses():
    env, claw = Fake(), FakeClaw()
    return {"base_tip": lambda w, al: T.a_tip_box(MM, CT, {"line": POLY, "turn": POLY}, w=w, alpha=al),
            "base_torque": lambda w, al: BM.a_torque(env, C, w=w, alpha=al),
            "claw_dynamic": lambda w, al: BM.a_claw_dynamic(claw, C, w=w, alpha=al)}


def _rows(box):
    env, claw = Fake(), FakeClaw()
    accs = {"line": Accel(a_lin=box[0]), "turn": Accel(alpha=box[1], w=box[2])}
    return [T.tip_row(MM, CT, {"line": POLY, "turn": POLY}, accs), BM.torque_row(env, C, accs), BM.claw_dynamic_row(claw, C, accs)]


def test_box_passes_every_row_and_is_tight():
    b = BB.bound(_inverses(), CAP)
    assert b.ok, b.why
    assert all(r.ok for r in _rows((b.a_lin, b.alpha, b.w)))
    if b.binding["line"] != "cap":
        assert not all(r.ok for r in _rows((1.01 * b.a_lin, b.alpha, b.w)))
    if b.binding["alpha"] != "cap":
        assert not all(r.ok for r in _rows((b.a_lin, 1.01 * b.alpha, b.w)))


def test_caps_bind_when_rows_are_loose():
    loose = {"r": lambda w, al: dict(line=math.inf, alpha=math.inf, w=math.inf)}
    b = BB.bound(loose, CAP)
    assert b.ok and b.a_lin == CAP.a and b.alpha == CAP.alpha and b.v == CAP.v and b.w <= CAP.w


def test_refused_row_and_nan_and_empty():
    assert not BB.bound({"r": lambda w, al: dict(line=-math.inf, alpha=1.0, w=1.0)}, CAP).ok
    assert not BB.bound({"r": lambda w, al: dict(line=float("nan"), alpha=1.0, w=1.0)}, CAP).ok
    e = BB.bound({}, CAP)
    assert not e.ok and e.guarantee == "missing"


def test_turn_choice_is_admissible_on_a_grid():
    """alpha(w) falls with w: the chosen (w, alpha) pair passes the rows; the reference turn time is the minimum over the grid."""
    inv = _inverses()
    b = BB.bound(inv, CAP)
    T_best = b.assumptions["turn_time_s"]
    for w in np.linspace(0.05, b.w, 7):
        al = min([CAP.alpha] + [f(w, 0.0)["alpha"] for f in inv.values()])
        assert BB._turn_time(math.pi, w, al) >= T_best - 1e-12


def test_rows_report_uncapped_bounds():
    loose = {"r": lambda w, al: dict(line=3.0, alpha=5.0, w=4.0)}
    b = BB.bound(loose, CAP)
    assert b.a_lin == CAP.a and b.rows["line"] == 3.0 and b.rows["w_hi"] == 4.0 and b.rows["alpha_at_w"] == 5.0
