# Where the base acceleration peaks come from (Part C step 1, 2026-12-03)

SIMULATION ONLY. Code: fix-1202 at 119c9f9 plus `runs/base_peak_diag.py`. Runs: the G0 loaded route (`envs/table_behind/base_episode.run_loaded`,
unchanged), box and tray6, light and heavy, L1-L3; output `/common/users/ss5772/bimanual_data/results/base_peak_diag_2026-12-03/`. The three
tray6-light runs refuse at the grasp (`grasp_unreachable`, also on route-1126), so n = 9 runs. Achieved acceleration: the G0Monitor filter
(0.05 s finite difference of the freejoint velocity). Lag = |measured - commanded| base velocity.

| Run | Linear peak achieved / commanded [m/s^2] | Lag before -> after the peak [m/s] | Angular peak [rad/s^2] | Lag before -> after [rad/s] |
|---|---|---|---|---|
| box_heavy_L1 | 0.80 / 0.25 | 0.049 -> 0.003 | 1.19 | 0.048 -> 0.002 |
| box_heavy_L2 | 1.56 / 0.50 | 0.073 -> 0.000 | 1.47 | 0.033 -> 0.001 |
| box_heavy_L3 | 1.90 / 0.77 | 0.375 -> 0.345 | 0.35 | 0.012 -> 0.002 |
| box_light_L1 | 0.62 / 0.25 | 0.048 -> 0.007 | 1.23 | 0.038 -> 0.001 |
| box_light_L2 | 1.29 / 0.50 | 0.080 -> 0.031 | 1.52 | 0.042 -> 0.002 |
| box_light_L3 | 1.80 / 1.00 | 0.128 -> 0.084 | 1.48 | 1.613 -> 1.539 |
| tray6_heavy_L1 | 0.77 / 0.25 | 0.051 -> 0.010 | 1.28 | 0.044 -> 0.004 |
| tray6_heavy_L2 | 1.40 / 0.50 | 0.043 -> 0.005 | 1.32 | 0.036 -> 0.002 |
| tray6_heavy_L3 | 2.88 / 0.07 | 0.176 -> 0.009 | 0.49 | 0.012 -> 0.005 |

Finding: the peaks are a catch-up. The base lags the rate-limited command (the limit acts on the open-loop commanded twist, `swerve.PathFollower._limit`,
not on the measured velocity), then closes the lag faster than the limit; the angular peaks inside the lines are the same on yaw. No wheel reversal near
any peak; steer error <= 0.2 rad except tray6_heavy_L2 (0.47 rad). At L3 the base does not follow the command (the lag stays). Ruled out as the main
cause: steer swing, wheel reversal, drive-torque clipping. Consequence for the base MPC: plan from the MEASURED velocity each step (no catch-up), and
keep the command box inside what the base follows (the L3 lag). Peaks are max over one run each (n = 1 per cell), in-sample; not bounds.
