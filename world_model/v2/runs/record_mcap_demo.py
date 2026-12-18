"""runs/record_mcap_demo.py -- record one short sim run to a Foxglove .mcap (SIMULATION ONLY, CPU, offline file).

  python -m world_model.v2.runs.record_mcap_demo [OUT_DIR] [--task tray|box_stand] [--seconds S] [--cmd X (required with --task box_stand)]

Default OUT_DIR = /common/users/ss5772/bimanual_data/results/mcap_demo_<YYYY-MM-DD>/ ; writes OUT_DIR/run.mcap.
tray = fixed-base tray world, hold + lift.  box_stand = swerve base + box: hold + lift, then a short base line.
Open the file in Foxglove Studio / Lichtblick (see backends/run_recorder.py for the panels).
"""
from __future__ import annotations

import datetime
import sys
from pathlib import Path

import numpy as np

import world_model.v2.core.base_box as BX
from world_model.v2.backends import run_recorder as RR
from world_model.v2.backends.carry import carry as CR
from world_model.v2.backends.scenes import contents as SC

RESULTS = Path("/common/users/ss5772/bimanual_data/results")


def build(task="tray", seed=0):
    """cheap episode: tray = test_carry.py's construction; box_stand = the swerve-base box world."""
    if task == "tray":
        return CR.CarryEpisode(SC.sample_tray_world(2, np.random.default_rng(seed)))
    if task == "box_stand":
        from dataclasses import replace
        from world_model.v2.core import tasks as TK
        w = replace(SC.BoxWorld(contents_kg=TK.prior_box("box_stand")[0]), **dict(TK.task("box_stand").world_kw))
        return CR.CarryEpisode(w, base="swerve", goal_support="counter2")
    raise ValueError(f"task must be tray or box_stand, got {task!r}")


def run(out_dir, task="tray", seconds=3.0, every=RR.EVERY_STEPS, seed=0, cmd=None):
    out_dir = Path(out_dir)
    ep = build(task, seed)
    phases = [("hold", 0.4), ("move", (0, 0, 0.05), 0.8), ("hold", max(0.1, seconds - 1.2))]
    rec = RR.attach(ep, out_dir / "run.mcap", every=every, meta=dict(task=task, seed=seed, plan=phases))
    ep.run_phases(phases)
    if task == "box_stand":
        if cmd is None:
            raise ValueError("record_mcap_demo: task box_stand drives the base: pass cmd (a base command, core/base_box.box_of)")
        ref = dict(route=[["line", -0.1]], box=BX.as_dict(BX.box_of(cmd)))
        rec.event("base_route", route=ref["route"], base_cmd=float(cmd))
        ep.base_move(ref)
    meta = rec.close()
    return rec.path, meta


if __name__ == "__main__":
    args = [a for a in sys.argv[1:]]
    task, seconds, cmd = "tray", 3.0, None
    for flag in ("--task", "--seconds", "--cmd"):
        if flag in args:
            i = args.index(flag)
            v = args[i + 1]
            del args[i:i + 2]
            if flag == "--task":
                task = v
            elif flag == "--seconds":
                seconds = float(v)
            else:
                cmd = float(v)
    out = args[0] if args else RESULTS / f"mcap_demo_{datetime.date.today().isoformat()}"
    path, meta = run(out, task, seconds, cmd=cmd)
    print(path, path.stat().st_size, "bytes")
    print("message_counts", meta["message_counts"])
    print("missing_topics", meta["missing_topics"])
    print("duration_s", meta["t_last_s"] - meta["t_first_s"])
