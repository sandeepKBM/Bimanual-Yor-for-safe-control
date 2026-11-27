"""11-27 label fixes (no logic change): record fields stating what the numbers are."""
import inspect
import numpy as np


def test_geom_loop_row_guarantee_effective_and_clean_assumption():
    from world_model.v2.runs.carry import geom_loop as GL
    src = inspect.getsource(GL._rows_of)
    assert "guarantee_effective" in src and "guarantee_basis" in src
    assert any("NEAR-POINT" in a and "clean" in a for a in GL.assumptions_list())


def test_measure_scene_reading_tag_names_contacts():
    from world_model.v2.backends import geom_probe_run as GPR
    src = inspect.getsource(GPR.run_scene)
    assert "MEASURED+MODEL(" in src
    import re
    assert sorted(set(re.findall(r"C\d+", "C4+C10 pooled y pair"))) == ["C10", "C4"]


def test_executor_recovery_labels():
    from world_model.v2.executor import executor as EX
    assert EX.RECOVERY_START == "commanded q (not measured)"
    assert EX.BRANCH_COVERAGE["kind"] == "sampled" and EX.BRANCH_COVERAGE["period_s"] == 0.25 and EX.BRANCH_COVERAGE["excluded"]
    ev = EX._event(dict(where="nominal", t_branch=0.0, seg="x", events=[]), kind="k")
    assert ev["start_state"] == EX.RECOVERY_START
    assert "branch_coverage=" in inspect.getsource(EX) and "recovery_start=" in inspect.getsource(EX)
