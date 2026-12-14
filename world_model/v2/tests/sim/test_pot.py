"""pot task (11-05): scene, weld at rest, closed_chain plan, one carry segment + stored backup, one probe rung.  SIMULATION ONLY, CPU.
    PYTHONPATH=. python -m pytest -q world_model/v2/nero/contents/tests/test_pot.py
The first closed_chain plan of the pot is computed (~40 s) and cached in stack/planners/plan_cache/."""
import mujoco
import numpy as np
import pytest

from world_model.v2.backends.carry import probe as PR
from world_model.v2.backends.carry import carry_cert as CC
from world_model.v2.backends.carry import carry as CR
from world_model.v2.backends.scenes import contents as SC
from world_model.v2.runs.probe_run import _rest_at_hold      # the probe rows on the arms the episode holds the object with


def _pot(**kw):
    return SC.PotWorld(puck_kg=kw.pop("puck_kg", 0.5), puck_uw=kw.pop("puck_uw", (0.03, 0.02)), **kw)


def test_scene_builds_and_settles():
    w = _pot()
    m = SC.compose(w); d = mujoco.MjData(m)
    SC.settle(m, d, 1.0)
    ob, lid, pk = m.body("obj").id, m.body("lid").id, m.body("contents").id
    assert abs(d.xpos[ob][2] - w.counter_top) < 2e-3
    R = d.xmat[ob].reshape(3, 3)
    assert np.degrees(np.arccos(np.clip(R[2, 2], -1, 1))) < 1.0
    rel = d.xpos[lid] - d.xpos[ob]
    assert np.linalg.norm(rel[:2]) < 1e-3 and abs(rel[2] - 0.0437) < 1e-3          # loose lid sits on the rim
    prel = R.T @ (d.xpos[pk] - d.xpos[ob])
    assert prel[:2] == pytest.approx(w.contents_xy, abs=2e-3)                       # puck at the placement (u, w) -> (x, y) = (-w, u)
    t = SC.object_truth(m, d)
    assert t["contents_mass"] == pytest.approx(0.5)
    m_e, c_e = SC.pot_empty_props(w)
    assert t["empty_mass"] == pytest.approx(m_e, rel=1e-6)                           # pot + lid, MODEL (volume x density) = compiled mass
    assert np.allclose(t["empty_com"], c_e, atol=2e-3)
    for s in ("obj_ref", "obj_grasp_left", "obj_grasp_right"):                      # the tab grasp points of the other tasks exist
        assert m.site(s).id >= 0


def test_handle_length_fixed_at_nominal_and_lid_friction_scaled():
    w = _pot(lid_mu_scale=0.5)
    assert w.handle_len == SC.POT_HANDLE_LEN == 0.11
    m = SC.compose(w)
    assert m.geom("pan_handle").size[0] * 2 == pytest.approx(0.11)
    assert m.geom("pan_handle2").size[0] * 2 == pytest.approx(0.11)
    assert m.geom("lid_disk").friction[0] == pytest.approx(0.6 * 0.5)


def test_lid_off_is_in_U():
    ep = CR.CarryEpisode(_pot())
    ep.d.qpos[ep.m.jnt_qposadr[ep.m.joint("lid_free").id] + 2] += 0.03               # lift the lid 3 cm off the rim
    mujoco.mj_forward(ep.m, ep.d)
    ep._check(0.0, 0.0)
    assert ep.track["viol"]["kind"] == "lid_off"
    assert "lid" in ep.in_R()[1]


def test_probe_ladder_runs_one_rung():
    assert __import__("world_model.v2.core.tasks", fromlist=["x"]).prior_box("pot") == (0.02, 1.5) and PR.prior_contents("pot") == (0.02, 1.5)
    assert PR.empty_mass("pot") == pytest.approx(SC.pot_empty_props()[0])
    sp = PR.interval_spec("pot", 0.1, 0.4)
    assert sp.contents.m_lo == 0.1 and sp.contents.m_hi == 0.4
    w = CC.sample_world("pot", (0.3, 0.3001), np.random.default_rng(2))
    ep = PR._episode(w)
    pr = PR.make_probe(ep, "pot", eps_lo=0.05, eps_free=0.05, noise=False, method="ladder")
    with _rest_at_hold("pot", w, ep):
        ok, rows = pr.admissible(pr.M_lo)
    assert ok
    ep.ctl.mass = 0.0
    ep.run_phases([("hold", 0.3)])
    L, nb, rise = pr.rung(pr.M_lo)                                                   # first rung: feedforward of the lightest object
    assert np.isfinite(L) and nb > 0
    assert ep.track["viol"] is None
