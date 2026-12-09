"""runs/task_check.py -- does a registered task conform?  One line per item: PASS / FAIL(<reason>) / MISSING(<item>, <command that produces it>).  SIMULATION ONLY, CPU (no GL, no GPU, no VLM, no HPP server).

    python -m world_model.v2.runs.task_check box_bookcase_v2
    python -m world_model.v2.runs.task_check --all          # every carry task of the proposer set (core.tasks.task_set("proposer"))

Items 1-4 gate the exit code (0 only if every checked task passes 1-4); item 5 (measured data) is reported, never gating:
  1 yaml      envs/<task>/task.yaml loads (core.task_load) and the task is registered (core.tasks.TASKS).
  2 scene     the MuJoCo scene of world 0 compiles (backends/scenes: base_scene for a base task, contents for a fixed-base one).
  3 prompts   proposer/prompt.py builds the task's texts (system, task_spec, scene_facts, user_prompt) and, when the YAML has prompt.goal_text, the geometry prompts.
  4 mock      the mock fixture plan (proposer/mock.fixture_plan_v3, world 0; base tasks at command 0.25) compiles through proposer/compile.compile_plan.  A task the chain does not support yet FAILs here with the reason.
  5 measured  base end-error card entry (backends/base_route.carry_end_error, base tasks), claw_guard calibration (backends/carry/probe._claw_calib), truth classes for run3 scoring
              (TaskDef.truth_classes, envs/<task>/task.yaml), geometry noise error tables (runs/carry/geom_loop.err_table_path + backends/geom_probe_run.scene_tables).
Also checks (once, with --all) that nero/base/geom_prior.draw raises for a task without scene.draws (no silent {}).
"""
from __future__ import annotations

import argparse
import os
import sys

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

PASS, FAIL, MISSING = "PASS", "FAIL", "MISSING"
GATING = ("yaml", "scene", "prompts", "mock")


def _short(e, n=240):
    return f"{type(e).__name__}: {str(e)[:n]}".replace("\n", " ")


def _world(task, i=0):
    """world i of `task` as the e2e / prompt-hash tests build it (a base task: the table-behind world list; else the probe's seeded draw)."""
    from world_model.v2.core import tasks as TK
    if TK.is_base_task(task):
        from world_model.v2.envs.table_behind.worlds import behind_world
        return behind_world(task, i)[1]
    from world_model.v2.backends.carry import probe as PRB
    return PRB._world(task, PRB._seed("e2e", task, i))


def check_yaml(task):
    from world_model.v2.core import task_load, tasks as TK
    try:
        loaded = task_load.load_tasks()
    except Exception as e:  # noqa: BLE001
        return FAIL, _short(e)
    if task not in loaded:
        return FAIL, f"no envs/{task}/task.yaml"
    if task not in TK.TASKS:
        return FAIL, f"{task} is not in core.tasks.TASKS"
    return PASS, ""


def check_scene(task):
    from world_model.v2.core import tasks as TK
    try:
        w = _world(task)
        if TK.is_base_task(task):
            from world_model.v2.backends.scenes import base_scene as BS
            m = BS.compose(w)
        else:
            from world_model.v2.backends.scenes import contents as SC
            m = SC.compose(w)
        return PASS, f"world 0 {type(w).__name__}, {m.nbody} bodies"
    except Exception as e:  # noqa: BLE001
        return FAIL, _short(e)


def has_goal_text(task):
    from world_model.v2.core import tasks as TK
    from world_model.v2.proposer import prompt as PR
    return "goal_text" in dict(PR.prompt_map(TK.task(task)))


def check_prompts(task):
    from world_model.v2.core import geometry as GM
    from world_model.v2.proposer import prompt as PR
    try:
        w = _world(task)
        n = 0
        for f in (lambda: PR.system(task), lambda: PR.task_spec(task, w), lambda: PR.scene_facts(task, w), lambda: PR.user_prompt(task, None, w)):
            r = f()
            assert r, "empty prompt"
            n += 1
        if has_goal_text(task):
            gs = GM.GeometrySet()
            for f in (lambda: PR.geo_first_prompt(task), lambda: PR.geo_plan_prompt(task, gs)):
                assert f(), "empty geometry prompt"
                n += 1
        return PASS, f"{n} prompts"
    except Exception as e:  # noqa: BLE001
        return FAIL, _short(e)


def check_mock(task):
    from world_model.v2.core import tasks as TK
    from world_model.v2.proposer import compile as PC, mock as MK
    try:
        import dataclasses
        from world_model.v2.core import base_box
        w = _world(task)
        if hasattr(w, "bc_dxy"):
            # the fixture's route is written for the nominal scene: judge it there, not on the sampled bookcase offset of world 0
            w = dataclasses.replace(w, bc_dxy=(0.0, 0.0), bc_yaw=0.0)
        plan = dict(MK.fixture_plan_v3(task), status="ok", task=task)
        cmd = None
        if TK.is_base_task(task):
            cmd = base_box.ROUTE_CMD                        # USER 2026-12-04 ("Always 0.1"): the command every loaded route is checked at
        cp = PC.compile_plan(plan, task, world=w, build=False, cmd=cmd)
        return PASS, f"steps {list(getattr(cp, 'names', []))}"
    except Exception as e:  # noqa: BLE001
        return FAIL, _short(e)


def measured(task):
    """[(name, status, text)] of the item-5 data of `task`; MISSING text = '<item>, <command that produces it>'."""
    from world_model.v2.core import tasks as TK
    td = TK.task(task)
    out = []
    mod = "python -m world_model.v2.runs"
    # base end-error card
    if TK.is_base_task(task):
        from world_model.v2.backends import base_route as BR
        from world_model.v2.core import base_box
        got = None
        for cmd in base_box.CARD_GRID:
            err, why, _src = BR.carry_end_error(cmd, task, None)
            if err is not None:
                got = (cmd, err)
                break
        if got:
            out.append(("end_error_card", PASS, f"loaded:{task}/{got[0]:g} end error {got[1]:.4f} m"))
        else:
            out.append(("end_error_card", MISSING, f"loaded end-error card entry loaded:{task}/<cmd> ({str(why)[:90]}), {mod}.end_error_card all --arms loaded --task {task} --out <dir>"))
    else:
        out.append(("end_error_card", PASS, "n/a (fixed base)"))
    # claw calibration
    from world_model.v2.backends.carry import probe as PRB
    try:
        PRB._claw_calib(task)
        out.append(("claw_calib", PASS, ""))
    except ValueError as e:
        tk = PRB._base_key(task)
        out.append(("claw_calib", MISSING, f"claw_guard calibration of {tk} ({str(e)[:70]}), {mod}.probe_run calibrate --method claw_guard --tasks {tk} --n 20 --out <dir>"))
    gt = has_goal_text(task)
    # truth classes
    if not gt:
        out.append(("truth_classes", PASS, "n/a (no prompt.goal_text: no geometry run)"))
    else:
        from world_model.v2.core import tasks as TK
        ok, mv = TK.task(task).truth_class_sets() or (frozenset(), frozenset())
        if ok or mv:
            out.append(("truth_classes", PASS, f"{len(ok)} default_ok + {len(mv)} base_move worlds"))
        else:
            from world_model.v2.runs.carry import grasp_search as GS
            if task in GS.TASKS:
                cmd = f"{mod}.carry.grasp_search --task {task} --worlds 0-49 --out <dir>, then copy the classes into truth_classes of envs/{task}/task.yaml by hand"
            else:
                cmd = f"no producer (runs/carry/grasp_search.py --task takes only {sorted(GS.TASKS)})"
            out.append(("truth_classes", MISSING, f"run3 truth classes for {task} (every world scores 'unscored'), {cmd}"))
    # geometry noise error tables
    if not gt:
        out.append(("noise_tables", PASS, "n/a (no prompt.goal_text)"))
    else:
        import json
        from world_model.v2.backends import geom_probe_run as GPR
        from world_model.v2.runs.carry import geom_loop as GL
        kind = GPR.scene_kind(task)
        path = GL.err_table_path("clean") if kind is None else GL.scene_err_table_path("clean")
        try:
            tab = json.loads(path.read_text())
            has = ("crate" in tab) if kind is None else any(k.startswith(kind + ":") for k in tab)
        except (OSError, ValueError):
            has = False
        if has:
            out.append(("noise_tables", PASS, f"{path.name}: keys of kind {kind!r}"))
        else:
            out.append(("noise_tables", MISSING, f"geometry error table keys {'<kind>:' + str(kind) + ':<target>' if kind else 'plain'} in {path}, {mod}.geom_noise_study --task {task} --out <dir> (then --aggregate <dir>)"))
    return out


def check_draw_guard():
    """nero/base/geom_prior.draw of a task without scene.draws raises ValueError (step 3.3), never returns {}."""
    from world_model.v2.core import tasks as TK
    from world_model.v2.nero.base import geom_prior as GP
    no = [t for t in TK.TASKS if t not in GP.GEOM_PRIOR]          # every registered task without scene.draws (the carry tasks all have draws; tray0 / pan / coffee_tray do not)
    if not no:
        return FAIL, "every task has draws: cannot exercise the guard"
    try:
        r = GP.draw(no[0], 0)
        return FAIL, f"draw({no[0]!r}, 0) returned {r!r} (silent)"
    except ValueError as e:
        return PASS, f"draw({no[0]!r}) raises: {str(e)[:80]}"
    except Exception as e:  # noqa: BLE001
        return FAIL, _short(e)


def run_task(task, out=print):
    """-> {item: status}; prints one line per item."""
    res = {}
    for name, fn in (("yaml", check_yaml), ("scene", check_scene), ("prompts", check_prompts), ("mock", check_mock)):
        if name != "yaml" and res.get("yaml") != PASS:
            st, txt = FAIL, "skipped: the YAML did not load"
        else:
            st, txt = fn(task)
        res[name] = st
        out(f"{task:16s} {name:14s} {st}" + (f"({txt})" if st == FAIL else (f"  {txt}" if txt else "")))
    if res["yaml"] == PASS:
        try:
            for name, st, txt in measured(task):
                out(f"{task:16s} {name:14s} {st}" + (f"({txt})" if st == MISSING else (f"  {txt}" if txt else "")))
        except Exception as e:  # noqa: BLE001
            out(f"{task:16s} {'measured':14s} {FAIL}({_short(e)})")
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(prog="task_check")
    ap.add_argument("task", nargs="?")
    ap.add_argument("--all", action="store_true", help="every task of core.tasks.task_set('proposer')")
    a = ap.parse_args(argv)
    from world_model.v2.core import tasks as TK
    tasks = list(TK.task_set("proposer")) if a.all else ([a.task] if a.task else [])
    if not tasks:
        ap.error("give a task or --all")
    ok = True
    for t in tasks:
        r = run_task(t)
        ok &= all(r.get(k) == PASS for k in GATING)
    if a.all:
        st, txt = check_draw_guard()
        print(f"{'(all)':16s} {'draw_guard':14s} {st}" + (f"({txt})" if st == FAIL else f"  {txt}"))
        ok &= st == PASS
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
