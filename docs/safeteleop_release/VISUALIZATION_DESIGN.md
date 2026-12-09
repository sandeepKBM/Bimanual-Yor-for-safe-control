# SafeTeleop motion-magnitude visualisation

Scope: simulation only. The visualisation is a display. It does not enter the shield, the controllers or the physics.

Source (paths relative to `world_model/v2/`): `backends/house/teleop/ghost.py` (constants, `Predictor`, `ArmIntent`, `Drawer`), `runs/house/teleop/web/server.py` (`ghost_frame`, `viz_telemetry`, `viz_meta`), `backends/house/teleop/web/render_proc.py`, `house/teleop/web/static/app.js` (legend). Commit 759def6 added the colours; 52985c8 added the legend horizon. Tests: `tests/fast/test_viz_magnitude.py` (15 tests).

Tags: MODEL = derived from the simulation model (formula given). ASSUMED = a display choice made by the developer. Display choices are not safety bounds.

## 1. What the display shows

For each of six channels, the display shows how far the robot would move in the next H = 0.8 s (`H_LOOK`, `ghost.py`), under two commands:

- the requested command: what the operator asks for (`u_op`, the raw jog);
- the permitted command: what the shield lets through (`u_safe`, the safe jog).

The prediction holds each command constant over H (zero-order hold). It starts from the measured state on every tick, so errors do not add up.

The magnitude says how much motion. It does not say how safe the motion is. The legend says so.

Channels (`VIZ_CHANNELS`): `base_t` (base translation), `base_r` (base rotation), `lift`, `arm_l` (left hand), `arm_r` (right hand), `tray`.

## 2. Magnitude definitions

Translation and rotation use different units. The code never adds metres to radians. Each part is divided by its own reference, then the larger normalized part is used.

| Channel | Translation part m_t | Rotation part m_r | Source in `Predictor.step` |
|---|---|---|---|
| `base_t` | `hypot(x, y)` of the base rollout over H [m] | none | `rollout(v, u, H)` = `BaseSim.advance` (the sim's slew-limited integrator) |
| `base_r` | `abs(yaw)` of the base rollout over H [rad] (its own reference is in rad) | none | same rollout |
| `lift` | `abs(h(H) - h0)` [m] | none | `lift_rollout(h, v, u, H)` |
| `arm_l`, `arm_r` | norm of the predicted hand displacement [m] | norm of `log(dR * dR0^T)`, the tray-frame rotation change [rad] | `ArmIntent._disp` |
| `tray` | norm of `dp - dp0`, the tray offset change [m] | the same rotation change [rad] | `ArmIntent._disp` |

For the arm and tray channels, the hand and tray offsets are advanced through `ObjectFrame`'s own clamps (`box`, `tilt_cap`, `yaw_cap`) for `H / dt` steps (`ArmIntent._offset`). The arm hand displacement uses the same target formula as `ObjectFrame.hand_targets`. `ArmIntent` works on a private `MjData`. It never calls `ObjectFrame.jog` or `ObjectFrame.solve`, so it cannot change the controller reference.

## 3. Reference magnitudes

Each reference is the largest displacement the model can give over H under the full command. The values below are computed from the code with `H = 0.8 s`, `dt = 0.02 s`.

| Channel | Value | Unit | MODEL source |
|---|---|---|---|
| `base_t` | 0.805 | m | `abs` of `rollout` over H from `v = u = (V_STICK vx, V_STICK vy, 0)` = (0.9, 0.45, 0) m/s; `A_HW` slew (`base_refs`) |
| `base_r` | 0.960 | rad | `abs(yaw)` of `rollout` over H from `v = u = (0, 0, V_STICK wz)` = 1.2 rad/s (`base_refs`) |
| `lift` | 0.096 | m | `lift_rollout` over H from `v = u = LIFT_V_MAX` = 0.12 m/s, from mid-range so the `[0, H_MAX]` clamp is off (`lift_ref`) |
| `arm_l`, `arm_r` (translation) | `jog_v_max * H + 2 r sin(jog_w_max * H / 2)` | m | `arm_refs`. `r` = largest `abs(hand0 - G0p)` of the live `ObjectFrame` (MODEL). With no `ObjectFrame` the lever is 0.30 m (ASSUMED, `ARM_LEVER_DEFAULT`) and the value is 0.0998 m |
| `arm_l`, `arm_r` (rotation) | `jog_w_max * H` = 0.12 | rad | `arm_refs` |
| `tray` (translation) | `jog_v_max * H` = 0.064 | m | `arm_refs` (single-axis full jog) |
| `tray` (rotation) | `jog_w_max * H` = 0.12 | rad | `arm_refs` |

`jog_v_max = 0.08 m/s` and `jog_w_max = 0.15 rad/s` equal `ShieldCfg.jog_v_max` and `jog_w_max` in `backends/house/teleop/shield.py`. A test asserts the equality.

`V_STICK`, `A_HW` and the lift constants are copied from `robots/yor_base/house/teleop/base.py` and `backends/house/teleop/sim.py`. The server sends every reference with its unit and source string in the `hello` message (`Predictor.viz_meta`).

A full command from rest gives n below 1, because the base has not reached full speed within H. A cruise at full speed gives n = 1. Test: `test_full_command_from_rest_is_below_one_and_cruise_is_one`.

## 4. Normalization

For each channel and each command:

```
n_t = clamp(m_t / ref_t, 0, 1)
n_r = clamp(m_r / ref_r, 0, 1)      (only arm_l, arm_r, tray have an m_r)
n   = max(n_t, n_r)
```

For the base and lift channels, `n = n_t`. For the arm and tray channels, `n` is the larger of the two normalized parts. A channel with no rotation reference uses `n_r = 0`.

## 5. Colour map

`C(n)` is `viz_color(n)` in `ghost.py`. It interpolates in Oklab between three stops, evenly spaced in n:

| n | sRGB | Name |
|---|---|---|
| 0.0 | `#2f6bff` | blue |
| 0.5 | `#d94fe0` | magenta |
| 1.0 | `#ffe45c` | yellow |

The path is piecewise linear in Oklab. The same n gives the same colour in every view. Lightness rises from blue to yellow (test: `test_path_is_monotone_in_lightness_from_blue_to_yellow`). The browser legend (`oklabStops` in `app.js`) uses the same matrices and draws 16 samples of the same path.

The feasibility colours used by the pick boxes are green `#22c55e`, red `#ef4444` and grey `#9ca3af` (`FEAS` in the test file). The smallest Oklab distance from any colour on the path to each of them is:

| Feasibility colour | Minimum Oklab distance | Source |
|---|---|---|
| green | 0.236 | commit 759def6 |
| red | 0.181 | commit 759def6 |
| grey | 0.121 | commit 759def6 |

The test requires every distance to be above 0.12 (`test_colours_stay_far_from_the_feasibility_colours`). The grey distance passes with little margin.

The colour stops, the stop count and the 0.12 test threshold are ASSUMED display choices.

## 6. Temporal smoothing

Each of the 12 values (6 channels, requested and permitted) passes a first-order filter on the sim tick (`Predictor._smooth`):

```
a = 1 - exp(-dt / tau)
n_smooth += a * (n - n_smooth)
```

- `dt` = 0.02 s (`TICK`, one sim tick).
- `tau` = 0.20 s (`VIZ_TAU`, ASSUMED display choice). The server flag `--viz-tau` sets it. A value of 0 or less turns the filter off.
- The filter is exact for any `dt`: the step response has time constant `tau` whatever the tick length. Test: `test_step_response_has_time_constant_tau_independent_of_dt`.
- Flicker in the input is attenuated. Test: `test_release_decays_and_flicker_is_attenuated`.

The ghost copy has its own smoothing constant (`TAU` = 0.15 s). It is separate from `VIZ_TAU`.

The legend shows the horizon (`hello.viz.horizon_s` = 0.8 s) and the smoothing time (`hello.viz.tau_s`) as two separate numbers.

## 7. Requested and permitted

- The requested arrow is thin (shaft radius 0.012 m) and translucent (alpha 0.45).
- The permitted arrow is thick (shaft radius 0.030 m) and opaque (alpha 0.95).
- Each arrow takes its colour from its own smoothed n. A big gap between the two colours shows that the shield changes the command.
- The magnitude is not safety. A large permitted magnitude does not mean the motion is safe. A small one does not mean it is unsafe.
- The ghost copy of the robot is unchanged. It shows the requested motion minus the permitted motion: `ghost = pose (+) [p_safe(H)^-1 (+) p_raw(H)]`. It is hidden when the two commands match.
- The display never writes `u_op`, `u_safe`, the shield flags or the sim state. Tests: `test_requested_and_permitted_are_independent_and_do_not_change_the_shield_flags`, `test_step_does_not_mutate_inputs`, `test_drawer_draws_arrows_without_ghost_and_never_writes_mjdata`.

What each arrow draws (`Drawer._arrows`):

| Channel | Arrow | Drawn when |
|---|---|---|
| `base_t` | floor arrow from the base to the predicted end point | n above `VIZ_DRAW_MIN` and length at least 0.02 m |
| `base_r` | arc around the base, swept angle = predicted yaw change (clamped to 2.5 rad); radius 0.55 m, the requested arc 8 % larger; up to 6 segments | n above `VIZ_DRAW_MIN` and `abs(yaw)` above 0.03 rad |
| `lift` | vertical arrow beside the torso, tail at z = 0.90 m, length = 4 x predicted lift change | n above `VIZ_DRAW_MIN` and `abs(dlift)` above 0.005 m |
| `arm_l`, `arm_r` | arrow from the current hand along the predicted hand displacement, length = 4 x displacement | n above `VIZ_DRAW_MIN` and scaled length at least 0.02 m |
| `tray` | none (the tray value feeds the legend and telemetry only) | not applicable |

`VIZ_DRAW_MIN` = 0.02 (ASSUMED display choice).

## 8. Snap to zero and reset

The magnitudes snap to 0 at once, with no decay, when the operator command is not live. `ghost_frame` in `server.py` sets `armed` to false when any of these holds:

- the hub is disarmed (`hub.enabled` is false);
- the hub is latched (Esc);
- the watchdog tripped;
- a pick is running (`pick.status` in `INTERLOCK`);
- the episode is in OUTCOME (`episode.blocks_motion`).

The shield being off (`active` false) also snaps them to 0. Test: `test_disarm_snaps_to_zero_and_reset_clears`.

Reset: `Predictor.reset` clears the smoothed values. The server calls it on the ghost toggle (key O). It builds a new `Predictor` on every episode reset (rebuild).

## 9. Rendering integration

- The sim thread builds one `GhostFrame` per tick, before `sim.tick`, from the same state (`server.py:330`). `GhostFrame.to_vec` packs it into a vector of `G_LEN` = 61 floats. `G_LEN` = 3+3+12+1+1+1+2+2+2+3+3+12+2+2+12; the viz block is 12 floats (requested x 6, then permitted x 6).
- In process render mode, the vector is written into the shared-memory header after the nine header values (`GH0` = 9 in `render_proc.py`). The render process rebuilds the frame with `GhostFrame.from_vec` and draws it with its own `Drawer`. In thread mode, the server draws it (`server.py:_render_one`).
- Views:

| View | Ghost copy | Magnitude arrows | Arrow height |
|---|---|---|---|
| ego | arms only | yes | z = 0.02 m (`Z_ARROW_EGO`, on the floor) |
| chase | full robot | yes | z = 1.45 m (`Z_ARROW_CHASE`) |
| top | full robot | yes | z = 1.45 m |
| wrist left, wrist right | no | no | not applicable |

- The arrows are drawn when any smoothed n is above `VIZ_DRAW_MIN`. They do not need the ghost copy to be visible.
- Extra geoms per frame: each command (requested, permitted) can add 1 base arrow, up to 6 arc segments, 1 lift arrow and 2 hand arrows. That is at most 10 per command and 20 per frame by the code. All are decor geoms. The test allows 4 to 40 (`test_drawer_draws_arrows_without_ghost_and_never_writes_mjdata`).
- Telemetry: `hello.viz` = `{cmap, tau_s, ref, channels, draw_min, horizon_s}`. `tel.viz` = `{channel: {req, perm}}` each tick, smoothed, in [0, 1], 3 decimals. The legend in `app.js` (`initViz`, `updateViz`) shows the channel with the largest value, with markers for requested and permitted on the colour bar, and the reference value and source.

## 10. Computational overhead

The two timings are MEASURED with a scratch benchmark in the release session (median over repeated calls on westeros). No committed script reproduces them. The geom count is a code bound.

| Part | Cost | Note |
|---|---|---|
| `Predictor.step` | +0.1 ms median | extra cost of the magnitude code |
| `ArmIntent.intent` | 3.5 ms median | when the requested and permitted jogs are equal and not zero; the IK is skipped only when the jogs are equal (`same`) or `ik=False`, and the offset pass still runs |
| Extra geoms | up to 20 by the code (section 9); 13 counted with every channel active in the benchmark | decor only |

The sim tick is 20 ms of sim time. Measured wall time per tick (10-minute scripted soak, p50): 95 ms on westeros under load 42-72 and 59.5 ms on rlab3 under load ~10. See VALIDATION_RESULTS.md.

## 11. ASSUMED display constants

These are display choices. They are not safety bounds. The user has not yet approved them.

| Constant | Value | Meaning |
|---|---|---|
| `VIZ_TAU` | 0.20 s | magnitude smoothing time constant |
| `VIZ_STOPS` | `#2f6bff`, `#d94fe0`, `#ffe45c` | colour map stops |
| `VIZ_DRAW_MIN` | 0.02 | draw an arrow above this smoothed n |
| `ARM_ARROW_SCALE` | 4.0 | hand arrow length = displacement x 4 |
| `LIFT_ARROW_SCALE` | 4.0 | lift arrow length = displacement x 4 |
| `LIFT_ARROW_Z0` | 0.90 m | height of the lift arrow tail |
| `ARC_RADIUS` | 0.55 m, 6 segments | base rotation arc |
| `ARROW_W_REQ`, `ARROW_W_PERM` | 0.012 m, 0.030 m | shaft radius |
| `ARROW_A_REQ`, `ARROW_A_PERM` | 0.45, 0.95 | alpha |
| `ARM_LEVER_DEFAULT` | 0.30 m | hand lever arm when no `ObjectFrame` is given (tests only) |
| `H_LOOK` | 0.8 s | look-ahead horizon |

The reference magnitudes (section 3) are MODEL values, not ASSUMED, except the default arm lever.

## 12. Known limitations

- Arrow length is not smoothed. Colour and the n value are smoothed. The arrow length follows the raw predicted displacement.
- No magnitude display when the ghost is off. The key O (or `--no-ghost`) sets `self.gf` to `None`, so no arrows are drawn and `tel.viz` is zero.
- The assist gate is not part of `armed`. The assisted grasp (keys G / H) does not snap the magnitudes to 0.
- The grey margin is thin: the colour path comes within 0.121 Oklab of the feasibility grey.
- The `tray` channel has no arrow. It shows in the legend only.
- The wrist views show no ghost and no arrows.
- The magnitude is a prediction under a held command over 0.8 s. It is not a guarantee about the path.
