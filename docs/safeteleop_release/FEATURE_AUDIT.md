# SafeTeleop release: feature audit

Scope: simulation only. No robot is connected.

Source: the code in `world_model/v2/house/teleop/` and `world_model/v2/house/pick/` at the head of branch `feature/safeteleop-release`. The nine release commits are listed after the tag `safeteleop-beta-2026-11-12`.

## How to read this table

- **Status** says what the code does. `complete` = the feature is in the code and has a unit test. `partial` = a part is missing or not tested. `not done` = no code.
- **Evidence** names a test (`file::test`), a commit, or a validation scenario. Scenario results are those under the final rules (commit `f7f04ef`); the runs, hosts and rule changes are in `VALIDATION_RESULTS.md`.
- The unit tests named here exist in the repository. This document does not report that they were run.
- Paths are relative to `world_model/v2/house/`. Test paths are relative to the same folder.
- "Changed in release" marks an item whose behaviour differs from the Beta tag.

Release commits:

| Commit | Subject |
|---|---|
| 557e76e | a missed grasp is NO_GRASP, not SLIP; cancel during planning discards the plan |
| 6d89935 | grouped controls reference, start and outcome cards, motion-magnitude legend |
| e4382e9 | one select rule, gated scans, scan pose of the boxes on screen, readable failures |
| 759def6 | continuous motion-magnitude colours for requested and permitted motion |
| 1bc298b | pick panel shows the failure help text and the scanning state |
| 52985c8 | legend horizon 0.8 s, two-column layout, pair labels, start banner |
| b4318e7 | a failed pick opens the hand and retreats to READY before a retry |
| 6e1badf | validation harness (20 scenarios, soak) and headless-Chrome capture |

## 1. Simulation, control and safety

| Feature | Implementation | Status | Evidence |
|---|---|---|---|
| Simulation (MuJoCo, 5 ms physics step, 4 substeps = 20 ms tick) | `teleop/sim.py:29-31` (`DT`, `N_SUB`, `TICK`), `TeleopSim.tick` at `sim.py:355` | complete | `teleop/tests/test_door_live.py`; validation scenario 1 (PASS, VALIDATION_RESULTS.md section 3) |
| FL-MPC arms (feedback-linearized, tray-frame jog through `ObjectFrame`) | `teleop/arm.py:26` (`ArmCtl`), `arm.py:95` (`ObjectFrame`), `arm.py:156` (`jog`), `arm.py:167` (`solve`) | complete | `teleop/tests/test_ghost.py::test_arm_intent_never_moves_the_controller_reference`; validation scenario 6 (PASS, VALIDATION_RESULTS.md section 3) |
| Base safety QP (stick-normalised projection, cup rows, keep-out rows, person rows, hardware slew) | `teleop/shield.py:46` (`ShieldCfg`), `shield.py:153` (`Shield`), `shield.py:419` (`filter_base`) | complete (not changed in release) | `teleop/tests/test_teleop_unit.py::test_ir_set_ratio`; validation scenario 2 (PASS, VALIDATION_RESULTS.md section 3) |
| Tray jog governor and lift governor | `teleop/shield.py:558` (`filter_jog`), `shield.py:577` (`filter_lift`) | complete (not changed in release) | validation scenario 6 (PASS, VALIDATION_RESULTS.md section 3) |
| Shield on/off toggle (key V, pad X) | `teleop/web/server.py:241` (`handle_server_events`), `teleop/web/inputs.py` (`KBD_EVENTS`, `PAD_EVENTS`); `Passthrough` at `shield.py:600` | complete | validation scenario 9 (PASS, VALIDATION_RESULTS.md section 3) |
| Object-frame teleop (hands move as one tray frame; box, yaw and tilt caps) | `teleop/arm.py:103` (`ObjectFrame.__init__`: `box`, `yaw_cap`, `tilt_cap`) | complete | `teleop/web/tests/test_tuck.py::test_tuck_drives_jog_to_target_and_stops` |
| Tray tuck and carry poses (keys N / M, pad D-pad) | `teleop/web/inputs.py:428-468` (`tuck_target`, `_tuck_cmd`) | complete | `teleop/web/tests/test_tuck.py::test_keys_mapped`, `::test_tuck_cancel_and_gates`, `::test_pad_tuck_needs_deadman` |
| Interlocks: arm / disarm, latched stop, watchdog, pad deadman | `teleop/web/inputs.py:281` (`InputHub`), `inputs.py:360` (`_stop`); `CONFIG["watchdog_s"]` | complete | `teleop/web/tests/test_inputs.py::test_watchdog_zeroes_and_auto_disarms`, `::test_pad_deadman_and_signs`, `::test_blur_and_space_and_esc`; validation scenario 10 (PASS, VALIDATION_RESULTS.md section 3) |
| Interlock: pick running (motion zeroed while the skill runs) | `teleop/web/pick_link.py:23` (`INTERLOCK`), `pick_link.py:49` (`zero_cmd`), `pick_link.py:193` (`interlock`) | complete; `recovering` added in release | `teleop/web/tests/test_pick_link.py::test_interlock_zeroes_motion_only_while_running_and_does_not_mutate`, `::test_recovering_is_interlocked_not_selectable_and_not_ready_and_stop_paths_do_not_cancel_again` (b4318e7); validation scenario 19 (PASS, VALIDATION_RESULTS.md section 3) |
| Interlock: episode OUTCOME (motion zero until reset) | `teleop/web/episode.py:50` (`blocks_motion`) | complete | `teleop/web/tests/test_episode.py::test_outcome_is_terminal_blocks_motion_until_reset` |

## 2. Operator input and browser UI

| Feature | Implementation | Status | Evidence |
|---|---|---|---|
| Keyboard input (hold to move, REP-103 signs) | `teleop/web/inputs.py:180` (`WebKeyboardSource`), maps `KBD_AXES`, `KBD_EVENTS` | complete | `teleop/web/tests/test_inputs.py::test_keyboard_signs_rep103_and_hold_semantics`, `::test_opposite_keys_cancel_and_ramp` |
| Gamepad input (standard mapping, deadzone, tray mode with LB + RB) | `teleop/web/inputs.py:224` (`WebGamepadSource`), `PAD_EVENTS`, `PAD_BASE`, `PAD_TRAY` | complete | `teleop/web/tests/test_inputs.py::test_pad_deadzone_dpad_lift_and_tray_mode`, `::test_pad_buttons_events_and_disarm`, `::test_pad_nonstandard_warns_and_disables_triggers` |
| Speed presets (keys 1-3, Z / X) | `teleop/web/inputs.py:389-395` (`scale`, `preset_name`) | complete | `teleop/web/tests/test_inputs.py::test_speed_presets_and_zx` |
| Browser UI (canvas, HUD, strip, cards, legend, pick panel) | `teleop/web/static/index.html`, `teleop/web/static/app.js`; the server serves only `/` and `/app.js` (CSS is inline) | complete; layout changed in release (6d89935, 52985c8) | `teleop/web/tests/test_static_ui.py::test_every_looked_up_id_exists`, `::test_node_check` |
| Two-column layout (canvas left; HUD, cards, legend, pick panel right; stacked below 1100 px) | `teleop/web/static/index.html` | complete | commit 52985c8; browser capture (not run for this document) |
| WebSocket stream and telemetry (`/ws`: `hello`, `tel` every 50 ms, JPEG frames, `ping` / `pong`) | `teleop/web/server.py:462-530` (`/ws` handler and `writer`), `server.py:402` (`make_telemetry`) | complete | `teleop/web/tests/test_validate_harness.py` (client parts); validation scenario 1 and soak (VALIDATION_RESULTS.md section 4) |
| Telemetry rate 20 Hz | `teleop/web/server.py:500` (`now - last_tel >= 0.05`) | complete at 20 Hz (the Alpha target of 30 per second is not met) | see Known limitations |
| Render process (separate process, shared-memory snapshot, JPEG out) | `teleop/web/render_proc.py:55` (`Snapshot`), `render_proc.py:100` (`render_main`), `render_proc.py:194` (`RenderLink`) | complete (not changed in release) | soak (VALIDATION_RESULTS.md section 4) |
| Cameras: ego, chase, top, wrist left, wrist right (key C, pad RS click, inset key B) | `teleop/web/server.py:44-45` (`CAMERAS`, `WRIST`), `server.py:192` (`_render_one`), `render_proc.py:125` (`one`) | complete | validation scenario 12 (PASS, VALIDATION_RESULTS.md section 3) |
| Controls reference (grouped, basic / frequent / advanced, keyboard and pad; full panel on `?`) | `teleop/web/static/app.js:241` (`initControls`), `app.js:264` (`toggleControls`) | complete; new in release (6d89935) | `teleop/web/tests/test_static_ui.py::test_every_mapped_key_in_reference`, `::test_reference_keys_exist_in_inputs`, `::test_pad_reference_mentions_real_pad_buttons`, `::test_toggle_key_unmapped_and_never_forwarded` |
| Start card (task, objective, shield state, basic controls, begin / stop / reset) | `teleop/web/static/app.js:295` (`updateEpisode`, IDLE branch) | complete; new in release (6d89935) | `teleop/web/tests/test_static_ui.py::test_every_looked_up_id_exists`; validation scenario 1 (PASS, VALIDATION_RESULTS.md section 3) |
| Outcome card (success / failed / ended by operator, reason, metrics with units, Reset button) | `teleop/web/static/app.js:283` (`fmtMetric`), `app.js:295` (OUTCOME branch) | complete; new in release (6d89935) | `teleop/web/tests/test_episode.py::test_metrics`; validation scenario 20 (PASS, VALIDATION_RESULTS.md section 3) |

## 3. Visualisation and telemetry

| Feature | Implementation | Status | Evidence |
|---|---|---|---|
| Ghost over a 0.8 s horizon (requested minus permitted motion) | `teleop/ghost.py:36-40` (`H_LOOK`), `ghost.py:223` (`Predictor`), `ghost.py:441` (`Drawer`) | complete; horizon shown in the legend since 52985c8 | `teleop/tests/test_ghost.py::test_blocked_forward_command_puts_the_ghost_ahead`, `::test_pass_through_ghost_coincides_and_is_hidden`; validation scenario 4 (PASS, VALIDATION_RESULTS.md section 3) |
| Ghost toggle (key O) | `teleop/web/server.py:249` | complete | `teleop/tests/test_ghost.py::test_ghost_eases_back_when_input_stops_and_reset_clears`; validation scenario 8 (PASS, VALIDATION_RESULTS.md section 3) |
| Requested vs permitted (two arrows per channel) | `teleop/ghost.py:501` (`Drawer._arrows`) | complete; new in release (759def6) | `teleop/tests/test_viz_magnitude.py::test_requested_and_permitted_are_independent_and_do_not_change_the_shield_flags`; validation scenario 4 (PASS, VALIDATION_RESULTS.md section 3) |
| Continuous magnitude colours (Oklab, blue to magenta to yellow; six channels) | `teleop/ghost.py:57-58` (`VIZ_CHANNELS`, `VIZ_STOPS`), `ghost.py:136` (`viz_color`) | complete; new in release (759def6). Design: `VISUALIZATION_DESIGN.md` | `teleop/tests/test_viz_magnitude.py::test_colour_is_continuous_and_stops_are_exact`, `::test_colours_stay_far_from_the_feasibility_colours`; validation scenarios 5, 6, 7b (PASS, VALIDATION_RESULTS.md section 3) |
| Magnitude legend (colour bar, requested / permitted markers, reference value) | `teleop/web/static/app.js:354` (`initViz`), `app.js:360` (`updateViz`) | complete; new in release (6d89935, 52985c8) | `teleop/web/tests/test_static_ui.py::test_viz_contract_consumed` |
| Smoothing and snap-to-zero | `teleop/ghost.py:260` (`_smooth`), `ghost.py:316` (snap branch) | complete | `teleop/tests/test_viz_magnitude.py::test_step_response_has_time_constant_tau_independent_of_dt`, `::test_disarm_snaps_to_zero_and_reset_clears`; validation scenario 7 (PASS, VALIDATION_RESULTS.md section 3) |
| Intervention telemetry (`interv_now`, shield label, fallback count) | `teleop/web/server.py:402-444` (`make_telemetry`) | complete | `teleop/web/tests/test_episode.py::test_metrics`; validation scenario 2 (PASS, VALIDATION_RESULTS.md section 3) |
| Clearance telemetry (`wall_clr`, `person_clr`) | `teleop/web/server.py:402-444` | complete | `teleop/web/tests/test_episode.py::test_non_finite_clearances_are_skipped` |
| Separation telemetry (ghost-to-robot gap, metres and radians) | `teleop/web/server.py:395` (`ghost_telemetry`), `teleop/ghost.py` (`GhostFrame.gap`) | complete | `teleop/tests/test_ghost.py::test_lift_ghost_and_frame_vector_roundtrip`; validation scenario 3 (PASS, VALIDATION_RESULTS.md section 3) |
| Shield tier in telemetry | none | not done | see Known limitations (handoff issue 10) |

## 4. Scanning and assisted picking

| Feature | Implementation | Status | Evidence |
|---|---|---|---|
| Scanning and proposals (ego-camera render, instance masks, oriented boxes) | `pick/propose.py:33` (`EgoCam`), `propose.py:97` (`estimate_obb`), `propose.py:135` (`proposals_from_frame`); `pick/session.py:93` (`propose`) | complete | `pick/tests/test_propose_geometry.py::test_top_face_footprint_is_unbiased_by_visible_side_faces`, `::test_outliers_are_rejected`; validation scenario 13 (PASS, VALIDATION_RESULTS.md section 3) |
| Scan gate (armed, ACTIVE with episodes on, no pick running; reason in `last_reject`) | `teleop/web/pick_link.py:117` (`_gate`), `pick_link.py:127` (`_propose`) | complete; changed in release (e4382e9) | `teleop/web/tests/test_pick_link.py::test_scan_is_gated_like_select`, `::test_scan_refused_while_a_pick_runs` |
| Scan pose of the boxes on screen | `pick/session.py:114` (`proposals_pose`) | complete; changed in release (e4382e9) | `teleop/web/tests/test_pick_link.py::test_dropped_scan_keeps_the_pose_of_the_scan_that_runs`, `pick/tests/test_session_protocol.py::test_propose_while_scan_runs_is_dropped_and_pose_is_kept` |
| Feasibility boxes (single arm, bimanual, infeasible with a reason) | `pick/assign.py:94` (`assign`), `assign.py:68` (`single_feasible`), `assign.py:78` (`bimanual_axis`); drawn in `teleop/web/static/app.js:433` (`updatePick`) | complete | `pick/tests/test_assign.py::test_small_object_single_arm_side`, `::test_wide_or_heavy_is_bimanual`, `::test_infeasible_reasons`; validation scenario 15 (PASS, VALIDATION_RESULTS.md section 3) |
| Feasibility boxes use ASSUMED inputs (jaw margin, density prior, payload derate) | `pick/assign.py` (header: `JAW_MARGIN_M`, `DENSITY_PRIOR`, `SINGLE_MAX_KG`) | complete; the inputs are ASSUMED | `pick/tests/test_assign.py::test_spec_constants` |
| Select (one rule: accepted in idle and failed; refused while held or running) | `teleop/web/pick_link.py:24` (`SELECTABLE`), `pick_link.py:138` (`_select`) | complete; changed in release (e4382e9) | `teleop/web/tests/test_pick_link.py::test_select_accept_and_reject_rules`, `::test_select_allowed_from_idle_and_failed_and_without_episode`, `::test_select_refused_while_an_object_is_held`, `::test_ready_flag_matches_what_select_accepts` |
| Infeasible or vanished object cannot start | `pick/session.py:255` (`request`) | complete; changed in release (e4382e9) | `pick/tests/test_session_protocol.py::test_infeasible_proposal_cannot_be_requested`, `::test_plan_job_for_a_vanished_object_fails_cleanly`; validation scenario 15 (PASS, VALIDATION_RESULTS.md section 3) |
| Stale boxes (base or lift moved since the scan) | `teleop/web/pick_link.py:19-21` (`STALE_POS_M`, `STALE_YAW_DEG`, `STALE_LIFT_M`), `pick_link.py:107` (`is_stale`) | complete; thresholds ASSUMED, user-approved 2026-11-12 | `teleop/web/tests/test_pick_link.py::test_stale_thresholds`; validation scenario 16 (PASS, VALIDATION_RESULTS.md section 3) |
| Assisted picking (plan, transit, approach, squeeze, close, lift, hold) | `pick/skill.py:327` (`PickSkill`), `pick/planner.py`, `pick/session.py:293` (`_plan_job`), `session.py:349` (`step`) | complete | `pick/tests/test_state_machine.py::test_single_arm_sequence`, `::test_bimanual_stall_contact_squeeze_lift`; validation scenarios 14, 17 (PASS, VALIDATION_RESULTS.md section 3) |
| Close check judges only the settled finger gap | `pick/skill.py:505-520` | complete; changed in release (557e76e) | `pick/tests/test_close_settle.py` (2 tests); validation scenario 18 (PASS, VALIDATION_RESULTS.md section 3) |
| Assist grasp / place (friction weld, keys G / H) for the coffee task | `teleop/web/static/app.js:142` (`updateAssist`), `teleop/sim.py:311` (`grasp`), `sim.py:327` (`release`) | complete (not changed in release) | `teleop/web/tests/test_inputs.py::test_grasp_ignored_when_disarmed_and_arbitration` |

## 5. Episodes, outcomes and recovery

| Feature | Implementation | Status | Evidence |
|---|---|---|---|
| Episodes (IDLE, ACTIVE, OUTCOME) | `teleop/web/episode.py:31` (`Episode`), `episode.py:117` (`update`); `teleop/web/server.py:356` (`episode_tick`) | complete (episode.py not changed in release) | `teleop/web/tests/test_episode.py::test_idle_until_armed_then_active`, `::test_operator_end_only_while_active`, `::test_timeout` |
| Outcomes (success, fail, ended by operator; reason; metrics) | `teleop/web/episode.py:95-116` (`_failure`, `_success`), `episode.py:82` (`_metrics`) | complete | `teleop/web/tests/test_episode.py::test_carry_success_needs_goal_stop_and_cup_ok`, `::test_failure_cup_lost_and_spill_all_tasks`, `::test_pick_success_on_holding_or_done_and_failed_is_not_terminal`; validation scenario 20 (PASS, VALIDATION_RESULTS.md section 3) |
| Success goal radius and stop speed | `teleop/web/episode.py:17-18` (`GOAL_R`, `STOP_V`) | complete; ASSUMED, user-approved 2026-11-12 | `teleop/web/tests/test_episode.py::test_goal_radius_and_stop_speed_are_inclusive_exclusive` |
| Failure feedback (code, message, next action in telemetry and pick panel) | `teleop/web/pick_link.py:26-44` (`FAIL_HELP`, `fail_help`); `teleop/web/static/app.js:433` (`updatePick`) | complete; new in release (e4382e9, 1bc298b). The wording was written by agents and is not reviewed by the user | `teleop/web/tests/test_pick_link.py::test_failure_help_for_every_code`; validation scenario 18 (PASS, VALIDATION_RESULTS.md section 3) |
| Retry (select again after a failure) | `teleop/web/pick_link.py:24` (`SELECTABLE` includes `failed`) | complete; changed in release (e4382e9) | `pick/tests/test_session_protocol.py::test_failed_pick_reports_recovering_then_failed_and_a_retry_is_accepted`; validation scenario 18 (PASS, VALIDATION_RESULTS.md section 3) |
| Failed pick opens the hand and retreats to READY before a retry | `pick/skill.py:378-386` (recovery after a failure); status `recovering` in `pick/session.py:349` | complete; new in release (b4318e7) | `pick/tests/test_state_machine.py::test_failure_in_close_recovers_to_ready_and_keeps_the_code`; commit b4318e7 reports one real-sim retry that held (n = 1) |
| Cancel (RELEASE then RETREAT; cancel during planning discards the plan; cancel during recovery keeps the retreat) | `pick/session.py:328` (`cancel`), `session.py:283` (`_commit_plan`), `pick/skill.py:378-386` | complete; changed in release (557e76e, b4318e7) | `pick/tests/test_session_cancel.py` (3 tests), `pick/tests/test_state_machine.py::test_cancel_releases_and_retreats`, `::test_cancel_during_recovery_continues_the_retreat`; validation scenario 19 (PASS, VALIDATION_RESULTS.md section 3) |
| Reset (Backspace: rebuild the sim, clear the episode, disarm) | `teleop/web/server.py:254-263`; `teleop/web/pick_link.py:178` (`PickLink.reset`) | partial: `PickSession.reset` exists and is tested but the server does not call it (the rebuild creates a new session) | `pick/tests/test_session_protocol.py::test_reset_clears_everything_and_discards_a_running_plan`, `teleop/web/tests/test_pick_link.py::test_reset_restores_the_pick_state`; validation scenario 11 (PASS, VALIDATION_RESULTS.md section 3) |
| Validation harness (20 scenarios plus 7b, soak, headless-Chrome capture) | `teleop/web/validate/` (`client.py`, `scenarios.py`, `run_validation.py`, `soak.py`, `browser_capture.py`, `checks.py`) | complete; 21 of 21 scenarios pass under the final rules | `teleop/web/tests/test_validate_harness.py` (10 tests), `teleop/web/tests/test_browser_capture.py` (6 tests). Every pass threshold is an ASSUMED harness choice printed in its check row (commit 6e1badf) |

## 6. Validation scenarios (names from `validate/scenarios.py`)

All 21 pass under the final rules (`f7f04ef`). Earlier runs and rule changes: `VALIDATION_RESULTS.md`, section 3.

| N | Name | Group |
|---|---|---|
| 1 | safe teleop without intervention | carry |
| 2 | safety-filter intervention | carry |
| 3 | recovery after intervention | carry |
| 4 | requested vs permitted visualization | carry |
| 5 | base translation and rotation ghost / viz | carry |
| 6 | arm / tray and lift viz | carry |
| 7 | release response: smooth decay | carry |
| 7b | motion magnitude with graded input (pad) | carry |
| 8 | ghost toggle (O) | carry |
| 9 | shield toggle (V) | carry |
| 10 | emergency stop (Esc) and re-arm (Enter) | carry |
| 11 | episode reset (Backspace) | carry |
| 12 | camera switching | carry |
| 20 | end-to-end transport to the episode goal | carry |
| 13 | scanning: proposals and boxes | pick |
| 14 | feasible selection to holding to episode success | pick |
| 15 | infeasible / unavailable selection is refused with a reason | pick |
| 16 | stale invalidation and rescan | pick |
| 17 | successful assisted grasp (phase timings) | pick |
| 18 | grasp failure and retry (nudge then pick) | pick |
| 19 | pick cancellation and interlock | pick |

## 7. Known limitations

Rows 1-20 are the Beta known-issues table (`/common/users/ss5772/bimanual/docs/safeteleop_handoff/SAFE_TELEOP_MASTER_HANDOFF.md` section 13, untracked in the main checkout; not part of this release). "Not verified" means no release commit touches the named code and this audit did not check the text.

| # | Issue | Current state |
|---|---|---|
| 1 | A missed grasp is reported as SLIP | Fixed in 557e76e. A real-sim bisect gave NO_GRASP at a gap of 0.1 mm for the missed grasp |
| 2 | The first pick after a base move misses | Cause found and fixed in e4382e9: after a nudge the boxes on screen came from the pre-move scan and the select was planned from them. Counts: 4 of 4 missed before the fix (2 in the handoff, 2 in the session), 2 of 2 held at head (small n). Still open: why an estimate 3.8 cm old misses, and a move below `STALE_POS_M` (0.02 m) still uses the old scan |
| 3 | `cancel()` during planning is undone by the plan job | Fixed in 557e76e (plan generation counter) |
| 4 | Select allowed from `holding` or `done` in the doc but refused by the session | Fixed in e4382e9: one rule, refused while an object is held |
| 5 | `ready_to_pick` true only in `idle` while select works in `failed` | Fixed in e4382e9 |
| 6 | Scan not gated on armed or ACTIVE | Fixed in e4382e9 |
| 7 | A dropped scan overwrote the scan pose | Fixed in e4382e9 (`proposals_pose`) |
| 8 | Browser boxes offset (centre-eye ego view) | Fixed before the release in `0fe88a5` |
| 9 | Telemetry 20 Hz, Alpha target 30 per second | Still open |
| 10 | Shield tier not in telemetry; `infeasible` is the last substep only | Still open |
| 11 | A stop is a command zero; the base coasts 0.13-0.18 m; disconnect freezes the sim with velocity kept | Still open |
| 12 | README and HUD text contradictions | Controls text is generated from `inputs.py` since 6d89935. README and the HUD line "shield passes the command" not verified |
| 13 | Comment says the language panel refreshes every 1 s | Not verified |
| 14 | `bye` banner overwritten by the disconnect text; no auto-reconnect | Not verified |
| 15 | Static grid lacks the pick table, counter and desk slabs | Still open |
| 16 | Arms are 6-joint YOR arms; payload 0.75 kg ASSUMED from a Piper datasheet | Still open (a stated scope choice) |
| 17 | `label_conf` unused; `ground()` writes a temp PNG to `/tmp` | Not verified |
| 18 | `--split` is not bit-identical (M, c at the clean state) | Still open (documented) |
| 19 | Render temp `.mjb` files leak after two or more resets | Fixed in `eee67d5`: at most two files stay (`tests/test_render_link.py`) |
| 20 | The token is in the page URL | Still open |

Open items found in the release work:

| Item | Current state |
|---|---|
| Disarm while holding an object does not release it | Still open |
| `PickSession.reset` is not called by the server | Still open (the rebuild makes a new session) |
| After a failed pick the arm stayed at the grasp pose and every retry plan collided in transit (2 of 2) | Fixed in b4318e7 (hand opens, arm retreats to READY, then FAILED) |
| Failure help text and start-card objective wording were written by agents | Open: the user has not reviewed the wording |
| Magnitude arrow length is not smoothed; no magnitude display when the ghost is off; the pick-assist gate is not part of `armed`; the grey margin in the colour map is thin | Still open. See `VISUALIZATION_DESIGN.md` section 11 |
| Beta performance on this host differed (RTF 0.21, tick 95 ms, render 10.5 fps against RTF 0.77, 22 ms, 29.9 fps in the handoff) | Cause not tested (hypothesis: host load) |
