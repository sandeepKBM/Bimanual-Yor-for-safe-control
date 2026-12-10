# SafeTeleop release notes (2026-11-24)

SafeTeleop is a browser teleoperation interface for the simulated YOR mobile bimanual robot. It runs only in simulation.
The server listens on 127.0.0.1 only. It imports no robot driver, no ROS and no joystick library.

| Item | Value |
|---|---|
| Branch | `feature/safeteleop-release` (local) |
| Release tag | `safeteleop-release-2026-11-24` (local) |
| Previous snapshot | tag `safeteleop-beta-2026-11-12` = `0fe88a5` (branch `feature/safeteleop-beta`, unchanged) |
| Source package | see `RELEASE_HANDOFF.md`, section "Package" |
| Validation | `VALIDATION_RESULTS.md` |

## What did not change

The physics, the FL-MPC arm controller, the base safety filter (shield QP), the planners and the server interfaces are the
same as in the Beta snapshot. The ghost and the motion-magnitude colours are display only: they read the commands and never
change them.

## Changes

### Picking

- A missed grasp is reported as `NO_GRASP`, not `SLIP`. The CLOSE state judges the gripper gap only after the fingers stop
  moving (`557e76e`).
- A cancel during planning discards the plan result. A late plan can no longer start a pick after a cancel (`557e76e`).
- One select rule for keyboard and mouse. A selection is refused with a reason when the scan is stale, the object is not in the
  scan, the object is infeasible, a pick is running or an object is held (`e4382e9`).
- Staleness is measured from the base pose of the scan that produced the boxes on screen. Before this change, a rescan that
  had not finished could make old boxes look fresh, and the pick used the scan from before the base moved (`e4382e9`).
- A failed pick shows a short message and the next step to take (`error_help`) (`e4382e9`, `1bc298b`).
- A pick that fails after the arm leaves READY opens the hand and returns the arm to READY before the status becomes
  `failed`. The status during that motion is `recovering`. Operator motion is blocked while it runs. Before this change the arm
  stayed at the object and every retry collided in transit (`b4318e7`).

### Server

- Server memory no longer grows at episode resets. The server pins glibc's mmap threshold at 128 KiB, a reset frees the
  old scene before it builds the new one, and old saved render models are removed (`eee67d5`). Measured on rlab1: main RSS
  1006.6 to 1034.1 MB over 12 resets in 10 minutes; `VALIDATION_RESULTS.md`, section 5.

### Display

- Continuous colours for the size of the requested and the permitted motion over the 0.8 s prediction horizon. The colours
  are interpolated in Oklab from blue to magenta to yellow. Each channel is normalised by a fixed reference magnitude (MODEL).
  The display is smoothed with `alpha = 1 - exp(-dt / tau)`, tau = 0.20 s (ASSUMED display choice, flag `--viz-tau`). The
  requested motion is a thin translucent arrow; the permitted motion is a thick opaque arrow. Design: `VISUALIZATION_DESIGN.md`
  (`759def6`).
- The legend states the horizon (0.8 s) and says that magnitude is not a safety level (`52985c8`).

### Browser page

- A controls reference grouped by task, generated from the input map. The `/` key or the "Controls (?)" button opens it
  (`6d89935`).
- A start card before the first arm and an outcome card at the end of an episode (`6d89935`).
- A two-column layout that stacks below 1100 px; keys shown in pairs (W/S, A/D, Q/E, R/F, G/H) (`52985c8`).
- After the browser connects, the page shows "DISARMED - press Enter (or pad Start) to start", not a stale disconnect reason
  (`52985c8`).

### Validation tools

- `world_model/v2/runs/house/teleop/validate/run_validation.py`: 21 scripted scenarios through the WebSocket, with pass rules read from telemetry only
  (`6e1badf`, `fbf0825`, `2ef019b`, `f7f04ef`).
- `world_model/v2/runs/house/teleop/validate/soak.py`: a scripted session of N minutes with per-window performance and memory figures (`6e1badf`).
- `world_model/v2/runs/house/teleop/validate/browser_capture.py`: screenshots and screen recordings through headless Chrome on the local page (`6e1badf`).

## Known issues

Each item says what was measured or seen, and where.

1. **Reset stalls the page.** At each episode reset the video stream stops and input acknowledgements stall for about 10 s
   (rlab3) to 26 s (westeros). Telemetry continues. MEASURED, 10-minute soaks.
2. **Speed is below the Beta handoff figures.** Real-time factor p50 0.21 (westeros, load 42-72) and 0.34 (rlab3, load about 10)
   against 0.77 in the handoff. Host load explains part of the gap. The rest is not explained.
3. **The base overshoots zero after a release.** The shield's cup-jerk rows make the braking ring once. Peak 0.031 to 0.034 m/s,
   settled by 0.58 s. Kept as designed (user ruling 2026-11-24, "settled overshoot").
4. **The picture-in-picture inset can cover a proposal box.** In the pick scene the mug's box lies under the inset in the ego
   view, so it cannot be clicked. Keyboard selection still works. Seen in `capture/pick/05_pick_scanned_boxes.png`.
5. **"feasible" on a box is not a reachability guarantee.** It is a coarse check made at scan time. The planner can still return
   `UNREACHABLE` (seen: IK residual 8 mm and 215 mm for the mug; 308 mm after a base nudge).
6. **Small base moves reuse the old scan.** A move under 2 cm or 1 degree (ASSUMED thresholds, user-approved 2026-11-12) does
   not mark the scan stale.
7. **Disarm while holding does not release the object.**
8. **A failure in TRANSIT ends at once in `failed`, without the retreat.** A retry then starts from the pose where the arm
   stopped.
9. **A cancel during `recovering` ends in `failed`, not `idle`.** The retreat completes and the failure code is kept.
10. **Motion colours are off while the ghost is off.** Arrow length is not smoothed; only the colour is. The Oklab distance from
    the colour map to the feasibility grey is 0.121 (the smallest margin).
11. **The infeasible-object refusal is not exercised by the validation.** The test scenes contain no infeasible object.
12. **Some UI text is agent-written and not reviewed by the user:** the start-card objectives and the failure messages.
13. **The pick scene's HUD shows a rising "bumps" count for the free tray** (2483, then 4337, while idle). Not investigated.
14. **The moving fingers are not drawn, so a held object looks as if it floats.** The finger links (`*_arm_link7`, `*_arm_link8`)
    have only collision boxes, in geom group 3, which the renderer does not draw. The grasp is real: in a simulator check of the
    mug pick the mug touched only the two finger pads (normal forces 8 to 17 N), rose 100 mm and touched nothing else. Seen in
    `05_pick.mp4` from about 39 s.
