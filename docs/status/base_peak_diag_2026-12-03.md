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

## The base MPC on the same loads (Part C step 3, SIMULATION ONLY)
Code: `controllers/base_mpc.py` (`MPCFollower`), driven through `runs/base_peak_diag.py --follower mpc` at each level's numbers as the command box.
Scratch outputs (not kept): session scratchpad `peakdiag/g*`.

- First version (velocity state = measured velocity, command v_meas + 0.05 s x a): fails. At rest the turn command is 0.025 rad/s, below what
  moves the wheels; once the wheel-speed integral (`ki_wheel`) breaks the base free, the command follows the measured velocity (positive
  feedback): 1.5 m/s in a 0.25 m/s box, 2 m off the route. Fixed in `9961fd7`: the velocity state is the last sent command, the pose is measured.
- Weights: Q_P 4 ended 25-37 mm short on a servo model (time constant 0.03 s, fitted from the sim runs: gain 0.98); Q_P 100 / Q_V 20 / R_D 5
  ended within 1.4 mm with a 0.3 s lag, static friction at 0.05 m/s, or neither (`tests/fast/test_base_mpc.py`). ASSUMED.

| load, box | PathFollower ach lin / ang | MPC ach lin / ang | MPC cmd lin / ang | MPC segment end err mm | timeouts |
|---|---|---|---|---|---|
| box light L1 | 0.618 / 1.234 | 0.727 / 1.036 | 0.231 / 0.5 | 2.0, 1.7, 5.9 | 0 |
| box light L2 | 1.294 / 1.521 | 1.008 / 1.105 | | 7.3, 2.1, 7.9 | 0 |
| box light L3 | 1.801 / 1.477 | 1.508 / 1.555 | | 7.0, 2.9, 9.1 | 0 |
| box heavy L1 | 0.797 / 1.193 | 0.637 / 1.137 | | 2.0, 3.8, 9.0 | 0 |
| box heavy L2 | 1.557 / 1.472 | 1.028 / 1.360 | 0.462 / 1.0 | 7.3, 6.3, 9.3 | 0 |
| box heavy L3 | 1.901 / 0.350 | 1.576 / 0.364 | | | 1 (164 mm) |
| tray6 heavy L1 | 0.767 / 1.278 | 0.546 / 0.911 | | 2.1, 2.6, 8.3 | 0 |
| tray6 heavy L2 | 1.401 / 1.323 | 0.837 / 1.363 | | 7.3, 4.7, 9.2 | 0 |
| tray6 heavy L3 | 2.876 / 0.494 | 9.044 / 7.556 | | 12.7 | 1 (156 mm) |
| tray6 light | GraspUnreachable (pre-existing; the default tray6_behind world refuses the grasp on this branch) | | | | |

n = 1 per cell (examples, not rates). No MPC fallback in any run. The commanded acceleration stays inside the box (0.231 = 0.25 cos(pi/8) at L1).

Where the remaining achieved peaks come from (falsify-and-bisect):
- Angular: a 40-56 Hz yaw oscillation of the base (std 0.008-0.015 rad/s, peak-to-peak up to 0.075 rad/s), strongest after the turn; it reads as
  about 1 rad/s^2 in the 0.05 s window while the angular command is constant. Present under the PathFollower too, so it belongs to the simulated
  base, not to the follower. Not the wheel-speed integral: with `ki_wheel` 0 it is still there (seg0 std 0.0019 rad/s at 52 Hz) and the turn then
  stops short and times out (2.7-5.2 mm); with 10 the peaks are 0.52-0.62 m/s^2 / 0.69-0.89 rad/s^2. `ki_wheel` stays 30.
- Linear: the top peaks sit at a segment start with the steers realigning (steer error 0.16-0.26 rad) at a commanded speed under 0.1 m/s.
- L3 box: the base does not follow it with either follower.

Cause of the 50 Hz oscillation (USER 2026-12-03: find the cause first; box light, L1 box, MPC; std of the yaw rate in the 35-70 Hz band in seg2,
after the first 0.5 s of the segment; baseline 0.0100 rad/s; `runs/base_peak_diag.py --phys`, diagnosis only):
- Not the controller: the steer targets, steer angles and drive commands are quiet in that band (steer std <= 1.7e-3 rad); the wheel speeds
  oscillate (std 0.06-0.07 rad/s, correlation with the yaw rate up to -0.57) while their commands do not.
- Not the steer limit: the steers sit near 0 rad, not near +-(pi - margin); the only slew-limited steps are the first 0.2 s of realignment.
- Not the integrator: physics substeps 20 (0.25 ms) gives 0.0093.
- Wheel-floor contact: tyre friction 0.5 / 2 gives 0.0046 / 0.0125; wheel contact solref 0.05 s (softer) gives 0.0020 but raises the G0 peaks
  (1.06 m/s^2, 2.67 rad/s^2); solref 0.005 gives the baseline numbers exactly (probably the model's own value; not checked); drive servo kv
  0.5 / 3 gives 0.0086 / 0.0061.
Cause: the wheel collision shape. Each YOR tyre collides as its convex hull, a 72-facet prism (rim radius ripple 0.045 mm; the support function's
dominant harmonic is 72 per revolution). The oscillation frequency follows the wheel speed at 72 per revolution: 52 Hz at 4.5 rad/s, 42 Hz at
3.2 rad/s, 22 Hz at 1.85 rad/s in the turn (box light, 0.5 s windows of the logged series). Tyre friction, contact stiffness and the drive servo only
change its size (above).
Change (USER 2026-12-03 "Change wheel contact"): the swerve scene collides each tyre as a round cylinder fitted to the mesh (radius = the hull's
circumradius about the axle, contact parameters copied; `backends/scenes/base_geometry.wheel_cylinders`, `backends/scenes/base_scene.round_wheels`,
`WHEEL = "cylinder"`; "mesh" = the YOR model as shipped). One run (box light, command x = 0.25, MPC), round / mesh: 35-70 Hz yaw-rate std after the
turn 0.0002 / 0.0072 rad/s, in the turn 0.0016 / 0.0027 rad/s; achieved peak |a_xy| 0.39 / 0.52 m/s^2, |alpha| 1.21 / 1.33 rad/s^2 (the angular peak
sits in the turn, not in the oscillation); route end error 9.4 / 8.4 mm; no timeouts, no flags. Example, n = 1.