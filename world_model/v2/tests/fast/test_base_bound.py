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
    return {"base_tip": lambda w, al, a=0.0: T.a_tip_box(MM, CT, {"line": POLY, "turn": POLY}, w=w, alpha=al, a_lin=a),
            "base_torque": lambda w, al, a=0.0: BM.a_torque(env, C, w=w, alpha=al, a_lin=a),
            "claw_dynamic": lambda w, al, a=0.0: BM.a_claw_dynamic(claw, C, w=w, alpha=al, a_lin=a)}


def _rows(box):
    env, claw = Fake(), FakeClaw()
    acc = Accel(a_lin=box[0], alpha=box[1], w=box[2])                 # JOINT (USER 2026-12-03): the MPC commands all three at once, in either kind
    accs = {"line": acc, "turn": acc}
    return [T.tip_row(MM, CT, {"line": POLY, "turn": POLY}, accs), BM.torque_row(env, C, accs), BM.claw_dynamic_row(claw, C, accs)]


def test_box_passes_every_row_and_is_tight():
    for cap in (CAP, BB.Caps(v=100.0, a=100.0, w=100.0, alpha=100.0)):       # the review's case: rows (not caps) set the box
        b = BB.bound(_inverses(), cap)
        assert b.ok, b.why
        assert all(r.ok for r in _rows((b.a_lin, b.alpha, b.w)))
        if b.assumptions["joint_scale"]["value"] < 1.0:                      # the common factor is the largest jointly admissible one
            assert not all(r.ok for r in _rows((1.01 * b.a_lin, 1.01 * b.alpha, 1.01 * b.w)))


def test_nan_inputs_and_planar_edge_cases():
    """review 12-03 joint U2 / U3: a NaN co-acting input gives NaN entries; planar_accel_max refuses NaN and takes the line term with no corners."""
    env = Fake()
    for kw in (dict(a_lin=float("nan")), dict(alpha=float("nan")), dict(w=float("nan"))):
        e = BM.a_torque(env, C, **kw)
        assert all(x != x for x in e.values()), kw
        e = T.a_tip_box(MM, CT, {"line": POLY, "turn": POLY}, **kw)
        assert all(x != x for x in e.values()), kw
    mug = BM.MugGeom(D=0.08, H=0.095, fill_h_max=0.085, mu=0.5, zc_max=0.0475)
    assert not BM.open_content_base_row(mug, np.array([[0.3, 0.4]]), {"turn": Accel(a_lin=float("nan"), alpha=0.5)}).ok
    assert not BM.open_content_base_row(mug, np.zeros((0, 2)), {"turn": Accel(a_lin=50.0, alpha=0.5)}).ok
    import pytest
    with pytest.raises(ValueError):
        Accel(a_lin=-1.0)


def test_caps_bind_when_rows_are_loose():
    loose = {"r": lambda w, al, a=0.0: dict(line=math.inf, alpha=math.inf, w=math.inf)}
    b = BB.bound(loose, CAP)
    assert b.ok and b.a_lin == CAP.a and b.alpha == CAP.alpha and b.v == CAP.v and b.w <= CAP.w


def test_refused_row_and_nan_and_empty():
    assert not BB.bound({"r": lambda w, al, a=0.0: dict(line=-math.inf, alpha=1.0, w=1.0)}, CAP).ok
    assert not BB.bound({"r": lambda w, al, a=0.0: dict(line=float("nan"), alpha=1.0, w=1.0)}, CAP).ok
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
    loose = {"r": lambda w, al, a=0.0: dict(line=3.0, alpha=5.0, w=4.0)}
    b = BB.bound(loose, CAP)
    assert b.a_lin == CAP.a and b.rows["line"] == 3.0 and b.rows["w_hi"] == 4.0 and b.rows["alpha_at_w"] == 5.0


def test_bound_inverses_take_the_com_corners_of_the_set_world(monkeypatch):
    """review 12-03 U1: the crate-pose COM corners come from the SET world (a size vertex has no COM box of its own), x every size vertex."""
    import numpy as np
    from world_model.v2.backends import base_envelope as BE
    setw = object()
    verts = [("small", object()), ("large", object())]
    monkeypatch.setattr(BE.CS, "is_set_world", lambda w: w is setw)
    monkeypatch.setattr(BE.CS, "size_vertices", lambda w: verts)
    monkeypatch.setattr(BE.CS, "com_offset_hw", lambda w: np.array([0.01, 0.02, 0.0]) if w is setw else np.zeros(3))
    monkeypatch.setattr(BE.CS, "contents_at", lambda c, w: c)
    monkeypatch.setattr(BE, "BaseEnvelope", lambda task, w: None)
    monkeypatch.setattr(BE.BT, "mass_model", lambda task, w: None)
    monkeypatch.setattr(BE.BT, "shift_mass_model", lambda mm, sh: None)
    monkeypatch.setattr(BE.BT, "polygons", lambda task: {})
    monkeypatch.setattr(BE.TK, "task", lambda t: type("T", (), dict(kind="box"))())
    c = BE.OB.Contents(0.5, 1.0, np.zeros((1, 3)), {})
    spec = type("S", (), dict(contents=c))()
    labs = [k for k in BE.bound_inverses("box_behind", spec, setw) if k.startswith("base_tip|")]
    n_corner = len(BE.OB.com_shifts(np.array([0.01, 0.02, 0.0])))
    assert n_corner > 1 and len(labs) == len(verts) * n_corner
