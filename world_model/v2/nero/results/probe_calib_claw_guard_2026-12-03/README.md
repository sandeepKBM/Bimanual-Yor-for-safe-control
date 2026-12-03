CALIB.json for probe method "claw_guard" (per-claw load guard), MEASURED in simulation on 2026-12-03 (USER 2026-12-03: "claw calibration let us doo it now nad put i nthe vlaues").
- Source: /common/users/ss5772/bimanual_data/contents/probe_calib_claw_guard_2026-12-03/CALIB.json (copied unchanged); per-rung records: /common/users/ss5772/bimanual_data/contents/probe_calib_claw_guard_2026-12-03/calib.jsonl (100 worlds, not copied).
- Code: commit e0b6538 (frozen checkout .claude/worktrees/calib-1203), command: python -m world_model.v2.runs.probe_run calibrate --method claw_guard --tasks box,tray2,tray4,tray6,pot --n 20 --procs 16.
- n = 20 calibration worlds per task (box, tray2, tray4, tray6, pot), 0 errors. Base tasks (box_behind, tray6_behind, box_bookcase, box_bookcase_v2) use the entry of their fixed-base task.
- Total load: EPS_LO 0.0855 kg, EPS_FREE 0.031 kg. Per claw (CLAW.per_task): EPS_CLAW, K_STEP_CLAW, JUMP_CLAW per task. All MEASURED, max over n (in-sample; not bounds).
  The joint-torque read noise (TAU_NOISE +-0.05 Nm per joint) is ASSUMED and added per read. Calibration reads use eps 0, so one tray6 world (i=7) has the truth
  0.0078 kg below its interval: that residual is what EPS_LO covers.
sha256: 01cc1edea38de265496f5ec82e84983e46d4c06ceb8c4651c07268f2c7cadd87
