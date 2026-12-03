"""probe.py fails closed (fallback audit 2026-12-03 F05, F06, F07, F08): an unknown task raises, a task with no claw_guard calibration entry is refused,
l_admit_max / l_tau_admit_max return None (with a reason) instead of the empty mass / the search cap, and a model without the gripper body raises."""
import json
import types

import numpy as np
import pytest

from world_model.v2.backends import exact_torque as XT
from world_model.v2.backends.carry import envelope as E
from world_model.v2.backends.carry import probe as P
from world_model.v2.runs import probe_run as PRUN


def _claw(v=1.0):
    return {"EPS_CLAW": dict(value=0.03 * v, n=10), "K_STEP_CLAW": dict(value=2.0 * v, n=10)}


def _calib(tmp_path, per_task=None, pooled=None, tasks=("box",)):
    cl = dict(pooled if pooled is not None else _claw())
    if per_task is not None:
        cl["per_task"] = per_task
    f = tmp_path / "CALIB.json"
    f.write_text(json.dumps(dict(per_task={t: dict(n=20) for t in tasks}, CLAW=cl)))
    return f


# ---------------------------------------------------------------------------------------------------------- F05
@pytest.mark.parametrize("fn", [P.empty_mass, P.prior_contents])
def test_unknown_task_raises(fn):
    with pytest.raises(ValueError, match="nope"):
        fn("nope")


def test_empty_mass_and_prior_come_from_taskdef():
    from world_model.v2.core import tasks as TK
    assert P.empty_mass("box") == TK.task("box").empty_mass
    assert P.empty_mass("tray6") == TK.task("tray6").empty_mass
    assert P.prior_contents("box") == TK.prior_box("box")
    lo, hi = TK.prior_box("tray6")
    n, cup = TK.task("tray6").n_cups, P.OB.CUP["empty"]
    assert P.prior_contents("tray6") == pytest.approx((n * (cup + lo), n * (cup + hi)))
    assert P.prior_contents("box_behind") == TK.prior_box("box_behind")


# ---------------------------------------------------------------------------------------------------------- F06
def test_task_without_claw_entry_is_refused(tmp_path, monkeypatch):
    f = _calib(tmp_path, per_task={"box": _claw()})
    monkeypatch.setenv("PL_CLAW_CALIB", str(f))
    assert P._claw_calib("box")["K_STEP_CLAW"][0] == pytest.approx(2.0)
    with pytest.raises(ValueError) as e:
        P._claw_calib("tray6")
    assert "tray6" in str(e.value) and str(f) in str(e.value)
    assert P._claw_calib("box_behind") == P._claw_calib("box")             # a base task is probed on its fixed-base task's world


def test_missing_calibration_file_is_refused(tmp_path, monkeypatch):
    monkeypatch.setenv("PL_CLAW_CALIB", str(tmp_path / "absent.json"))
    with pytest.raises(ValueError, match="missing"):
        P._claw_calib("box")


def test_old_pooled_file_counts_only_for_its_calibrated_tasks(tmp_path, monkeypatch):
    f = _calib(tmp_path, tasks=("box", "pot"))                                  # CLAW has pooled values only
    monkeypatch.setenv("PL_CLAW_CALIB", str(f))
    assert P._claw_calib("pot")["EPS_CLAW"][0] == pytest.approx(0.03)
    for t in ("tray6", "tray6_behind"):
        with pytest.raises(ValueError, match=t):
            P._claw_calib(t)


def test_claw_probe_construction_refuses_without_entry(tmp_path, monkeypatch):
    monkeypatch.setenv("PL_CLAW_CALIB", str(_calib(tmp_path, per_task={"box": _claw()})))
    monkeypatch.setattr(P.PosLiftProbe, "__init__", lambda self, ep, task, eps_lo, *a, **k: (setattr(self, "task", task), setattr(self, "eps_lo", eps_lo)) and None)
    pr = object.__new__(P.ClawGuardProbe)
    with pytest.raises(ValueError, match="tray6"):
        P.ClawGuardProbe.__init__(pr, None, "tray6", 0.05, 0.01)


def test_pl_overrides_are_written_into_assumptions(tmp_path, monkeypatch):
    monkeypatch.setenv("PL_CLAW_CALIB", str(_calib(tmp_path, per_task={"box": _claw()})))
    for k in P.PL_ENV:
        if k != "PL_CLAW_CALIB":
            monkeypatch.delenv(k, raising=False)
    a = P.method_assumptions("claw_guard")
    assert "PL_CLAW_CALIB" in a["PL_env_overrides"] and set(a["EPS_CLAW"]) == {"box"}
    monkeypatch.setenv("PL_DZ", "0.002")
    assert "PL_DZ" in P.method_assumptions("poslift")["PL_env_overrides"]
    monkeypatch.delenv("PL_DZ")
    monkeypatch.delenv("PL_CLAW_CALIB")
    assert "PL_env_overrides" not in P.method_assumptions("poslift")


# ---------------------------------------------------------------------------------------------------------- F07
def _stub_u(monkeypatch, name, u_of_L):
    monkeypatch.setattr(P, name, lambda task, L, world=None: u_of_L(L))
    monkeypatch.setattr(P, "empty_mass", lambda task: 0.5)
    monkeypatch.setattr(P, "_L_ADMIT", {})
    monkeypatch.setattr(P, "_L_TAU", {})


def test_l_admit_max_finds_the_boundary(monkeypatch):
    _stub_u(monkeypatch, "rung_torque_u", lambda L: L / 4.0 * E.U_ADMIT)           # u = U_ADMIT at 4 kg
    assert P.l_admit_max("box") == pytest.approx(4.0, abs=1e-6)


def test_l_admit_max_none_when_empty_fails(monkeypatch):
    _stub_u(monkeypatch, "rung_torque_u", lambda L: 2.0 * E.U_ADMIT)
    assert P.l_admit_max("box") is None
    assert "empty" in P.L_ADMIT_WHY[("l_admit_max", "box", P._wk(None))]


def test_l_admit_max_none_when_top_passes(monkeypatch):
    _stub_u(monkeypatch, "rung_torque_u", lambda L: 0.1 * E.U_ADMIT)
    assert P.l_admit_max("box") is None                                              # not 30.0
    assert "cap" in P.L_ADMIT_WHY[("l_admit_max", "box", P._wk(None))]


def test_l_tau_admit_max_none_cases(monkeypatch):
    _stub_u(monkeypatch, "rung_tau_u", lambda L: 2.0 * E.U_ADMIT)
    assert P.l_tau_admit_max("box") is None
    _stub_u(monkeypatch, "rung_tau_u", lambda L: 0.1 * E.U_ADMIT)
    assert P.l_tau_admit_max("box") is None
    _stub_u(monkeypatch, "rung_tau_u", lambda L: L / 4.0 * E.U_ADMIT)
    assert P.l_tau_admit_max("box") == pytest.approx(4.0, abs=1e-6)


def test_tau_row_passes_to_distinguishes_cap_pass_from_empty_fail(monkeypatch):
    _stub_u(monkeypatch, "rung_tau_u", lambda L: 0.1 * E.U_ADMIT)                    # row passes everywhere: no limit below the cap
    assert P.l_tau_admit_max("box") is None and P.tau_row_passes_to("box") == 30.0
    _stub_u(monkeypatch, "rung_tau_u", lambda L: 2.0 * E.U_ADMIT)                    # empty object fails: not admitted
    assert P.tau_row_passes_to("box") is None
    _stub_u(monkeypatch, "rung_tau_u", lambda L: L / 4.0 * E.U_ADMIT)
    assert P.tau_row_passes_to("box") == pytest.approx(4.0, abs=1e-6)


def test_none_limit_gives_no_headroom_so_the_ladder_stops(monkeypatch):
    monkeypatch.setattr(P, "l_admit_max", lambda *a, **k: None)
    pr = object.__new__(P.PosLiftProbe)
    pr.task, pr.eps_lo = "box", 0.05
    h = pr._headroom(1.0, 0.01)
    assert h < 0 and P.adaptive_dz(h, 2.0) < P.DZ_MIN
    monkeypatch.setattr(P, "tau_row_passes_to", lambda *a, **k: None)
    monkeypatch.setattr(P, "claw_headroom", lambda *a: 5.0)
    cg = object.__new__(P.ClawGuardProbe)
    cg.task, cg.eps_lo, cg.eps_claw, cg.cap_kg = "box", 0.05, 0.03, 2.5
    cg._last_sides = dict(L=dict(left=1.0, right=1.0), nb=dict(left=0.0, right=0.0))
    assert cg._headroom(2.0, 0.01) < 0


# ---------------------------------------------------------------------------------------------------------- F08
def test_grip_mass_raises_without_the_body():
    class _M:
        body_subtreemass = np.zeros(3)

        def body(self, name):
            raise KeyError(name)
    with pytest.raises(ValueError, match="left_arm_gripper_base"):
        XT._grip_mass(_M())


# ---------------------------------------------------------------------------------------------------------- calibration summary
def test_claw_summary_is_per_task_and_pooled():
    def rung(L, truth, dz=1.0):
        return dict(L=sum(L.values()), dz_mm=dz, claw=dict(L=L, truth=truth))
    r = lambda task, scale: dict(task=task, M_true=10.0, rungs=[
        rung(dict(left=0.0, right=0.0), dict(left=0.0, right=0.0)),
        rung(dict(left=scale, right=0.1), dict(left=scale - 0.01 * scale, right=0.1))])
    s = PRUN.claw_summary([r("box", 1.0), r("tray6", 3.0)])
    assert s["per_task"]["box"]["K_STEP_CLAW"]["value"] == pytest.approx(1.0)
    assert s["per_task"]["tray6"]["K_STEP_CLAW"]["value"] == pytest.approx(3.0)
    assert s["K_STEP_CLAW"]["value"] == pytest.approx(3.0) and s["per_task"]["tray6"]["EPS_CLAW"]["value"] == pytest.approx(0.03)


def test_box_spec_refuses_world_without_box_outer():
    """a drawn world without box_outer gets no nominal crate (fallback audit 2026-12-03 F26); world None keeps the nominal crate."""
    import types
    import pytest
    from world_model.v2.backends.carry import carry_cert as CC
    from world_model.v2.backends.carry import probe as P
    with pytest.raises(ValueError, match="box_outer"):
        CC.cell_spec("box", (0.5, 1.0), types.SimpleNamespace())
    with pytest.raises(ValueError, match="box_outer"):
        P.interval_spec("box", 0.5, 1.0, world=types.SimpleNamespace())
    assert P.interval_spec("box", 0.5, 1.0) is not None


def test_new_method_assumptions_refuses_other_methods():
    import pytest
    from world_model.v2.backends.carry import probe as P
    with pytest.raises(ValueError):
        P._new_method_assumptions("ladder")


def test_probe_cache_keys_follow_settings(monkeypatch):
    """the probe's cached answers are keyed by the settings in force (fallback audit 2026-12-03 F17): a changed BIMANUAL_* variable is a new key."""
    from world_model.v2.backends.carry import probe as P
    monkeypatch.delenv("BIMANUAL_ZZ_TEST", raising=False)
    k0 = P._wk(None)
    monkeypatch.setenv("BIMANUAL_ZZ_TEST", "1")
    assert P._wk(None) != k0
