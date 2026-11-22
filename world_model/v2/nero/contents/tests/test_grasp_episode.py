"""Gate of the grasp as an executed step (11-20 plan series B4).  SIMULATION ONLY, CPU, no network.

  test_free_start_no_U               a free start: arms at the travel pose, welds off, payload model off, the load-state U rows not armed until set_hold
  test_default_start_is_held         the default start is unchanged (held, welded, payload model on)
  test_grasp_then_cert_binds         world 2 of box_bookcase, pre-grasp base_move (arms = pregrasp) + grasp step: the plan compiles with a grasp step, the executed grasp reaches the 1 mm / 1 deg
                                     tolerance, set_hold welds, ep.q0 = the NOMINAL hold and the carry plan key binds (inputs_for_world)
  test_no_boundary_read_after_grasp  no Rule-4 claw-load read (read_claw_load / boundary read) during the approach and the close
  test_snapshot_restore_pre_grasp    snapshot() / restore() carry `grasped` / `world_plan` / q0
  test_grasp_tolerance_miss_refuses  a servo that misses the tolerance stops safe: no weld, rec["grasp"]["refused"]

World 2 runs with the REAL checks (11-20 follow-up, planner approach.py of branch appr): the plan compiles with the approach clearance check on (axis, claw opening and travel method chosen by the
planner), the executor honours the planner's own claw_open.  test_grasp_tolerance_miss_refuses is a unit test of the executor with a fabricated segment.
"""
import numpy as np
import pytest

from world_model.v2.adapters.tests import test_pregrasp_world_gate as T
from world_model.v2.envs.table_behind import worlds as SM
from world_model.v2.nero.contents import carry as CR
from world_model.v2.executor import executor as EX
from world_model.v2.stack import tasks as TK
from world_model.v2.planners import approach as AP
from world_model.v2.planners import closed_chain as CCP

TASK = T.TASK
GOAL = TK.task(TASK).goal_support


@pytest.fixture(scope="module")
def w2():
    return SM.behind_world(TASK, 2)[1]


def _free(w, **kw):
    return CR.CarryEpisode(w, base="swerve", goal_support=GOAL, start="free", m_hat=0.0, fric_comp=True, **kw)


def test_free_start_no_U(w2):
    import mujoco
    ep = _free(w2)
    assert ep.start == "free" and ep.grasped is False and ep.ctl.on is False
    assert not any(ep.d.eq_active[ep.weld_id[s]] for s in ("left", "right"))
    for s in ("left", "right"):
        assert np.allclose(ep.q0[s], AP.TUCKED_Q[s])
        assert np.allclose(ep.d.qpos[ep.addr[s]], AP.TUCKED_Q[s], atol=1e-6)
    assert abs(ep.claw_frac() - 1.0) < 1e-9
    assert ep._ow_support, "the start support is latched (the object rests on counter 1)"
    ep.run_phases([("hold", 0.2)])
    assert ep.track["viol"] is None
    # the load-state rows are not armed before the grasp: a tilted object raises no obj_tilt U ...
    a = ep.m.jnt_qposadr[ep.m.body_jntadr[ep.obj]]
    q = ep.d.qpos[a + 3:a + 7].copy()
    th = np.radians(20.0)
    out = np.zeros(4)
    mujoco.mju_mulQuat(out, np.array([np.cos(th / 2), np.sin(th / 2), 0.0, 0.0]), q)
    sn = ep.snapshot()
    ep.d.qpos[a + 2] += 0.08                      # lifted clear of the table (no contact flag), tilted 20 deg
    ep.d.qpos[a + 3:a + 7] = out
    mujoco.mj_forward(ep.m, ep.d)
    ep._check(ep.k * CR.DT, 0.0)
    assert ep.track["viol"] is None
    # ... and are armed after set_hold
    ep.restore(sn)
    ep.set_hold(AP.tucked_q())
    ep.d.qpos[a + 2] += 0.08
    ep.d.qpos[a + 3:a + 7] = out
    mujoco.mj_forward(ep.m, ep.d)
    ep._check(ep.k * CR.DT, 0.0)
    assert ep.track["viol_all"].get("obj_tilt"), ep.track["viol_all"]


def test_default_start_is_held():
    import inspect
    sig = inspect.signature(CR.CarryEpisode.__init__)
    assert sig.parameters["start"].default is None            # None = "free" iff the plan has a grasp step, else "held" (byte-identical for every plan without one)
    ep = CR.CarryEpisode(CR.SC.BoxWorld(), m_hat=0.0)
    assert ep.start == "held" and ep.grasped is True and ep.ctl.on is True
    assert all(ep.d.eq_active[ep.weld_id[s]] for s in ("left", "right"))


def test_snapshot_restore_pre_grasp(w2):
    ep = _free(w2)
    sn = ep.snapshot()
    assert sn["grasped"] is False and sn["world_plan"] is None
    ep.set_hold(AP.tucked_q())
    assert ep.grasped and ep.world_plan is not None and ep.ctl.on and all(ep.d.eq_active[ep.weld_id[s]] for s in ("left", "right"))
    sn2 = ep.snapshot()
    ep.restore(sn)
    assert ep.grasped is False and ep.world_plan is None and ep.ctl.on is False
    assert not any(ep.d.eq_active[ep.weld_id[s]] for s in ("left", "right"))
    ep.restore(sn2)
    assert ep.grasped is True and ep.world_plan is not None and ep.ctl.on is True


def test_grasp_tolerance_miss_refuses(w2):
    from types import SimpleNamespace
    ep = _free(w2)
    q_off = {s: np.asarray(AP.TUCKED_Q[s], float) + 0.05 for s in ("left", "right")}          # a "hold" 0.05 rad away from where the arms stand
    sg = SimpleNamespace(meta=dict(phases=[("hold", 0.05), ("claw", 0.0, 1.0), ("weld", True), ("hold", 0.3)], q_hold=q_off))
    rec = dict(segments=[])
    ok = EX._run_grasp(ep, sg, rec)
    assert ok is False and "refused" in rec["grasp"] and rec["refused"].startswith("refuse (grasp)")
    assert rec["grasp"]["tcp_err_mm"] > EX.GRASP_TOL_MM
    assert ep.grasped is False and not any(ep.d.eq_active[ep.weld_id[s]] for s in ("left", "right"))      # stopped safe: nothing welded
    assert abs(ep.claw_frac() - 1.0) < 1e-9                                                                 # the claws never closed


def _run_pre(w2):
    """compile (real checks, no pre-grasp base move) -> free episode -> run the pre-grasp part."""
    cp = T._compile(w2, None)                                                       # build=True: approach clearance check ON
    inp = CCP.inputs_for_world(TASK, w2, cp.wp)
    ep = CR.CarryEpisode(w2, wp=cp.wp, base="swerve", goal_support=GOAL, m_hat=0.0, fric_comp=True)
    assert ep.start == "free"
    reads = []
    orig_read = ep.read_claw_load
    ep.read_claw_load = lambda *a, **k: (reads.append(1), orig_read(*a, **k))[1]
    ep.run_phases([("hold", 0.4)])
    rec = CR.run_segments(ep, dict(segments=[]), branch_backups=False, part="pre")
    return dict(cp=cp, inp=inp, ep=ep, rec=rec, reads=reads, w=w2)


def test_world2_real_checks_reach_within_settle(w2):
    """world 2, REAL compile checks, the planner's own claw opening (0.6), tolerance 1 mm / 1 deg: no contact, the right arm's joint servo creeps in after the short final leg (diagnosis 11-20:
    5 mm at the end of the leg, 2.7 mm after 5 s, friction stall + slow integral action), so the grasp is reached within GRASP_SETTLE_MAX_S (> 2 s) and welds."""
    r = _run_pre(w2)
    g = r["rec"]["grasp"]
    assert not r["rec"].get("refused") and r["ep"].grasped, (g.get("refused"), g.get("per_side"))
    assert g["tcp_err_mm"] <= EX.GRASP_TOL_MM and g["tcp_err_deg"] <= EX.GRASP_TOL_DEG and g["settle_s"] > 2.0, g


def test_grasp_miss_refuses_with_short_settle(w2, monkeypatch):
    """the refusal path on the real world 2 run: with the settle window cut to 0.5 s the right arm is still > 1 mm off -> refuse, nothing welded."""
    monkeypatch.setattr(EX, "GRASP_SETTLE_MAX_S", 0.5)
    r = _run_pre(w2)
    g = r["rec"]["grasp"]
    assert r["rec"].get("refused", "").startswith("refuse (grasp)") and g.get("refused") and not r["ep"].grasped
    assert g["per_side"]["right"]["mm"] > EX.GRASP_TOL_MM, g["per_side"]


@pytest.fixture(scope="module")
def pre_run(w2):
    """EXECUTOR UNIT TEST fixture (named bypass): the same real run with the tolerance relaxed to 10 mm / 2 deg, so the weld / binding path after a reached grasp is exercised."""
    mp = pytest.MonkeyPatch()
    mp.setattr(EX, "GRASP_TOL_MM", 10.0)
    mp.setattr(EX, "GRASP_TOL_DEG", 2.0)
    try:
        return _run_pre(w2)
    finally:
        mp.undo()


def test_grasp_then_cert_binds_unit_relaxed_tol(pre_run):
    """executor unit test (tolerance relaxed, see the fixture): weld, hold, certificate key binding."""
    cp, inp, ep, rec, w = (pre_run[k] for k in ("cp", "inp", "ep", "rec", "w"))
    assert cp.wp.grasp == (("same", None, 0.0),) and not cp.wp.pre_base and cp.steps[0]["name"].endswith("grasp")
    g = rec["grasp"]
    assert not rec.get("refused"), rec.get("refused")
    assert [s["seg"] for s in rec["segments"]] == ["grasp"] and not any(s["nominal"]["viol"] for s in rec["segments"])
    assert g["tcp_err_mm"] <= 10.0 and g["tcp_err_deg"] <= 2.0 and g["spec"]["side"] == "same"
    assert g["base_pose_measured"] is not None and g["q_residual_inf"] < 0.05          # no pre-grasp base move: no nominal end pose
    assert ep.grasped and ep.ctl.on and all(ep.d.eq_active[ep.weld_id[s]] for s in ("left", "right"))
    # the NOMINAL hold is ep.q0, and the carry plan binds to what compile / Rule 1 key on
    for s in ("left", "right"):
        assert np.allclose(ep.q0[s], inp.q0[s], atol=1e-12)
    cc = ep.closed_chain()
    k_cert = CCP.inputs_for_world(TASK, w, cp.wp).key()
    assert EX._plan_key_of(cc) == dict(geo_key=k_cert, a_plan=round(float(ep.a_plan), 6))
    assert ep.world_plan is not None and tuple(ep.world_plan.base_dpose) == (0.0, 0.0, 0.0)          # NET_ZERO route: the planning world is the run world


def test_no_boundary_read_after_grasp(pre_run):
    ep, rec = pre_run["ep"], pre_run["rec"]
    assert pre_run["reads"] == [] and ep._bread is None
    assert "boundary_reads" not in rec and "boundary" not in rec


# 11-21: the carry compile reads the measured `loaded:<task>/<level>` key of the END card (base_route.carry_tracking_margin); none is measured yet for this task.  SYNTHETIC TEST FIXTURE card
# (stack/tests/synthetic_card.py: margin 0, tagged SYNTHETIC) so this file tests its own logic; it asserts no production card value.  No production fallback.
from world_model.v2.stack.tests.synthetic_card import synthetic_loaded_card_module  # noqa: E402,F401


@pytest.fixture(scope="module", autouse=True)
def _synthetic_loaded_card(synthetic_loaded_card_module):
    return synthetic_loaded_card_module


# 11-21: the MEASURED arm-track card makes world 2's approach refuse (pinned in test_arm_track_margin.py); this file is plumbing, so it runs on a SYNTHETIC TEST FIXTURE arm-track card (margin 0), asserting no production card value.
from world_model.v2.stack.tests.synthetic_card import synthetic_arm_track_card_module  # noqa: E402,F401


@pytest.fixture(scope="module", autouse=True)
def _synthetic_arm_track_card(synthetic_arm_track_card_module):
    return synthetic_arm_track_card_module
