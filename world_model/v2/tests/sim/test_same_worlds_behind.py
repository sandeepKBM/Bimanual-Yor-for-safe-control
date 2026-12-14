"""same_worlds on the table-behind tasks: one world list for both methods, the base-level pick, the counter2 support row, the plan mapping.  SIMULATION ONLY, CPU, no model call.
The cross-method world test needs the AgentChord venv (run with /data/local/ss5772/agentchord/venv_nero/bin/python); it is skipped without it."""
import pytest

from world_model.v2.core import base_box as BX
from world_model.v2.backends import base_envelope as BE
from world_model.v2.backends import base_tip_model as BTM
from world_model.v2.envs.table_behind import worlds as SM
from world_model.v2.runs.carry import same_worlds as SW
from world_model.v2.backends.carry import probe as P
from world_model.v2.backends.carry import carry_cert as CC
from world_model.v2.core import tasks as TK

BEHIND = ("tray6_behind", "box_behind")


@pytest.mark.parametrize("task", BEHIND)
def test_one_world_list_for_both_methods(task):
    pytest.importorskip("langchain_core")
    from world_model.v2.proposer.agentchord_probe.nero import behind as BH
    for i in range(3):
        s1, w1 = SM.behind_world(task, i)
        s2, w2 = BH._world(task, i)                                     # AgentChord's runner builds its world through the same function
        assert s1 == s2 == P._seed("e2e", task[:-len("_behind")], i) and repr(w1) == repr(w2)
    assert repr(SM.behind_world(task, 0)[1]) != repr(SM.behind_world(task, 1)[1])
    if task == "box_behind":
        assert SM.behind_world(task, 0)[1].shelf is False


def test_pick_command_refuses_on_the_nominal_tray():
    """11-21: the nominal tray's default hold refuses (claw-vs-mug 5 mm), so the tray6_behind base-command pick cannot build its mass model."""
    from world_model.v2.backends.carry.nyu_hold import GraspUnreachable
    lo, hi = P.prior_contents("tray6")
    with pytest.raises(GraspUnreachable) as e:
        BE.pick_command("tray6_behind", P.interval_spec("tray6", lo, lo))
    ev = e.value.evidence
    assert ev["category"] == "cup" and any("cup" in g for g in ev["pair"]) and ev["clear_best_m"] < 0.005


@pytest.mark.parametrize("task,bt", [("box_behind", "box")])
def test_pick_command_rows_and_monotone_in_mass(task, bt):
    lo, hi = P.prior_contents(bt)
    lv_lo, rows_lo = BE.pick_command(task, P.interval_spec(bt, lo, lo))
    lv_hi, rows_hi = BE.pick_command(task, P.interval_spec(bt, hi, hi))
    for rows in (rows_lo, rows_hi):
        assert set(rows) == {x for x in BTM.card_commands() if x <= BX.ROUTE_CMD + 1e-9}     # USER 12-04 "Always 0.1": no faster command is offered
        names = {"base_tip", "base_torque", "claw_dynamic"} | ({"base_open_content"} if task.startswith("tray") else set())
        assert all(set(r) == names for r in rows.values())
        usable = set(BTM.usable_commands())
        assert all(r.guarantee == "sampled" for x, rr in rows.items() if x in usable for k, r in rr.items() if k in ("base_tip", "base_torque", "claw_dynamic"))  # measured card = sampled
        assert all(not rr["base_tip"].ok and rr["base_tip"].guarantee == "missing" for x, rr in rows.items() if x not in usable)    # no measured box: MISSING, refuses
    assert (lv_hi or 0.0) <= (lv_lo or 0.0)                              # a heavier contents set never gets a higher command
    best = lv_lo
    assert best is None or all(r.ok for r in rows_lo[best].values())


def test_support_row_is_on_counter2_for_behind_tasks():
    w = SM.task_world("tray6")
    spec = P.interval_spec("tray6", *P.prior_contents("tray6"))
    row = CC.support_row("tray6_behind", spec, spec.contents, w, None)
    from world_model.v2.backends.scenes import base_scene as BS
    c2 = BS.support_tops_behind(w)["counter2"]
    assert row["support"]["x"] == c2["x"] and row["support"]["y"] == c2["y"]       # counter 2, not counter 1
    assert row["ok"] in (True, False) and "margin_m" in row
    # box_behind: no shelf, no KeyError
    wb = SM.task_world("box")
    sb = P.interval_spec("box", *P.prior_contents("box"))
    assert "margin_m" in CC.support_row("box_behind", sb, sb.contents, wb, None)


def test_plan_map_and_summary_columns(tmp_path):
    assert SW._plan_map("a", ["x", "y"]) == {"x": "a", "y": "a"}
    assert SW._plan_map("x=d1,y=d2", ["y", "x"]) == {"y": "d2", "x": "d1"}
    with pytest.raises(SystemExit):
        SW._plan_map("x=d1", ["x", "y"])
    import json
    rec = lambda m, t, lv, ok: dict(task=t, method=m, i=0, any_U=False, outcome="carried", base_cmd=lv, theta_sound=True,
                                    result=dict(success=ok, unsafe=False, in_R=True, safe_success=ok, refused=False))
    (tmp_path / "trials.jsonl").write_text("\n".join(json.dumps(r) for r in [rec("ours", "tray6_behind", 0.5, True), rec("theirs", "tray6_behind", 1.0, False),
                                                                          rec("ours", "tray6_behind", None, False)]) + "\n")
    SW.summary(tmp_path)
    txt = (tmp_path / "SUMMARY.md").read_text()
    assert "base command (count)" in txt and "{'0.5': 1, 'none': 1}" in txt and "{'1.0': 1}" in txt
    assert TK.task("tray6_behind").base


def test_summary_new_columns_dash_for_old_records_values_for_new(tmp_path):
    """11-12: the appended columns print '-' for a record without the new keys (never 0) and the counts for one with them; the old columns are untouched."""
    import json
    seg_old = dict(seg="lift", nominal=dict(viol=None), family={"0.0": dict(n=3, n_bad=0)})
    seg_new = dict(seg="lift", nominal=dict(viol=dict(kind="obj_tilt", t=1.0), viol_all=dict(obj_tilt=dict(n=2), tau_sat=dict(n=1)), fl_n_infeas_torque=0, fl_n_infeas_speed_only=4),
                   family={"0.0": dict(n=3, n_bad=1)})
    base = dict(task="box_behind", method="ours", i=0, seed=1, outcome="carried", any_U=False, theta_sound=True, result=dict(success=True, safe_success=True, unsafe=False, in_R=True, refused=False))
    old = dict(base, carry=dict(segments=[seg_old], end_in_R=[True, ""], pre_hold_viol=None))
    new = dict(base, i=1, any_U=True, recovery=dict(lift=dict(n=3, n_bad=1)), recovery_bad=True, base=dict(U_flags_ever=["wheel_liftoff"]),
               carry=dict(segments=[seg_new], end_in_R=[True, ""], pre_hold_viol=None))
    for name, rows in (("old", [old]), ("new", [new])):
        d = tmp_path / name
        d.mkdir()
        (d / "trials.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
        SW.summary(d)
    row_old = [l for l in (tmp_path / "old" / "SUMMARY.md").read_text().splitlines() if l.startswith("| box_behind | ours")][0]
    row_new = [l for l in (tmp_path / "new" / "SUMMARY.md").read_text().splitlines() if l.startswith("| box_behind | ours")][0]
    assert row_old.endswith("| - | - | - |"), row_old
    assert "contents 1 (obj_tilt 1); base 1 (wheel_liftoff 1); rating 1 (tau_sat 1); other 0 [of 1]" in row_new
    assert row_new.endswith("| 1/1 | 0 / 1 [of 1] |"), row_new
    hdr = [l for l in (tmp_path / "new" / "SUMMARY.md").read_text().splitlines() if l.startswith("| task | method")][0]
    assert hdr.endswith("U any kind (worlds), by group | runs with a failed stored recovery | FL-MPC infeasible (torque / speed-only, worlds) |")
