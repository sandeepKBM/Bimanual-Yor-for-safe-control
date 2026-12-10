# SafeTeleop Beta: episode lifecycle + pick guidance (protocol and rules)

Scope: Assignment 5 essentials. Simulation only. All additions are opt-in or additive. With `--episode off` and a task other
than `pick`, the server's physics and commands are the same as the Alpha branch head. The `--episode on` default adds
telemetry, plus one behaviour: a disarm when an episode ends.

## 1. Episode lifecycle (`world_model/v2/backends/house/teleop/web/episode.py`, pure logic, no MuJoCo)

States: `IDLE -> ACTIVE -> OUTCOME -> (reset) -> IDLE`.

| From | Event | To | Effect |
|---|---|---|---|
| IDLE | operator arms (hub `enabled` goes False -> True) | ACTIVE | start the clock (sim time) and the metric accumulators |
| ACTIVE | success predicate true | OUTCOME | result `success`; the server disarms the hub (not latched) |
| ACTIVE | failure predicate true | OUTCOME | result `fail`; disarm |
| ACTIVE | operator `end` event (key `K`) | OUTCOME | result `ended` (reason "operator"); disarm |
| ACTIVE | `--episode-timeout S` > 0 elapsed | OUTCOME | result `fail` (reason "timeout") |
| any | `reset` (Backspace; existing rebuild) | IDLE | metrics cleared; the server disarms the hub (not latched), so the new episode starts on the next Enter / Start |

The sim keeps ticking in every state; motion needs arming as before. In OUTCOME, arming (Enter / Start) is ignored by
the episode: the hub may arm again, but the server keeps every motion command zero until a reset.

Predicates (evaluated once per tick from the same values the telemetry uses):
- all tasks, failure: cup `LOST`, or `beads_out > 0` (spill).
- `carry`, success: distance from the base to waypoint `cafe_counter_pick` <= `GOAL_R`, base speed < `STOP_V`, cup ok.
- `coffee`, success: with `--grasp-mode friction`, the assist reports a successful place (`assist.place is True`).
  Otherwise there is no automatic success: the operator ends with `K`.
- `pick`, success: pick status `holding` or `done`. A failed pick is not terminal: the operator can select again.

Constants (ASSUMED, user-approved 2026-11-12): `GOAL_R = 0.30 m`, `STOP_V = 0.05 m/s`.

Outcome metrics (`episode.outcome.metrics`): `duration_s` (sim), `wall_s`, `interv_frac` (fraction of ACTIVE ticks with
intervention_norm > 0.02), `min_wall_clr`, `min_person_clr`, `beads_out`, `n_estop`, `n_shield_fallback` (ticks labelled
brake_fallback / escape_fallback), `max_cup_tilt`, `dist_to_goal` (carry / coffee).

Telemetry key `episode`: `{state, t_active, goal, outcome: null | {result, reason, metrics}}`.

## 2. Pick guidance (`--task pick`; `world_model/v2/backends/house/teleop/web/pick_link.py`)

Server flags: `--task pick` (new choice), `--pick-props default` (`world_model/v2/backends/house/pick/props.py` set name), `--pick-planner rule|vlm|vlm+veto`
(default `rule`), `--pick-backend mock|auto|live` (default `mock`; `live` needs the VLM service and is never used in tests).
With `--task pick` the server builds `TeleopSim(task="pick", pick_props=..)` and one `PickSession`. The mock backend gets
the same `mock_labels` dict as `world_model/v2/runs/house/pick/smoke.py` (a documented privileged shortcut for offline use).

Threading rule: WebSocket handlers only enqueue requests. The sim thread drains the queue between ticks and calls
`PickSession.propose(sim, blocking=False)`, `request_with_snapshot(sim, id)` and `cancel()`. It calls `ps.step(sim)` once
per tick, before `sim.tick()`.

Client -> server messages:
- `{"type":"pick_propose"}`: refresh proposals (worker thread renders the head camera; non-blocking). Same gate as select: server
  ready, episode ACTIVE (or `--episode off`), hub enabled; also refused while a pick plans or runs (`planning|ready|executing|
  cancelling|recovering`) and while a scan is still running. Otherwise it is ignored and the reason goes to `pick.last_reject`.
- `{"type":"pick_select","id":N}`: start the pick of proposal N. Accepted only when ready, episode ACTIVE (or `--episode off`),
  hub enabled, pick status in `idle|failed` (a failed pick is not terminal: select again), proposal N exists in the current
  scan, is feasible, and the boxes are not stale. While an object is held (`holding|done`) select is refused with "object held:
  cancel to release it first"; while a pick runs it is refused with "pick busy (status)". A rejected request is ignored and the
  reason goes to `pick.last_reject`. A select right after a cancel during planning can be refused ("previous plan still
  finishing, try again") until the cancelled plan job ends.
- `{"type":"pick_cancel"}`: `ps.cancel()` (release + retreat if a skill runs; the way to release a held object).
- `{"type":"pick_query","text":"the mug"}`: pick by name. The server matches the text against the proposals of the latest
  telemetry (`proposer/house/lang/pick_query.py`, pure phrase matcher, no VLM) and answers at once with
  `{"type":"pick_query_result","text":..,"status":"CHOSEN|NO_SCAN|NO_MATCH|AMBIGUOUS","chosen_id":N|null,
  "candidates":[{"id","label"}],"labels":[..],"rule":"exact|synonym|attribute"|null,"why":".."}`.
  Order: exact label word (plural and case folded), then the synonym table (mug ~ cup ...), then `left` / `right` (box centre
  against the image centre) and colour words (need a `color` on the proposal; the telemetry carries none today). A tie is
  `AMBIGUOUS` (`candidates` = the tied proposals; the HUD shows them as buttons that send `pick_select`); an unknown word is
  `NO_MATCH` (`labels` = what the scan holds); no proposals is `NO_SCAN`. On `CHOSEN` the server enqueues
  `pick_select` with `chosen_id` on the same queue as a click, so every select gate above still applies; a refusal
  (not armed, infeasible, stale, busy) appears in `pick.last_reject`, not in the reply. Text is cut at 200 characters.

Failed picks recover first: if a pick fails after the arm left READY (approach, squeeze/close, lift or hold: a slip, a stall, a
timeout), the skill opens the fingers and retreats the arm reference to READY, the same release and retreat as a cancel, and
the status is `recovering` (the error text is already set) while it does. When the retreat is done the status is `failed`, with
`error` and `error_help`, and select works again, so a retry plans its transit from READY and not from the failed grasp pose.
A transit failure and a plan failure end in `failed` at once. Esc, disarm, the watchdog stop, a disconnect and `pick_cancel`
during `recovering` do not change the status or move the arm differently: the retreat just continues. `recovering` is not
selectable and `ready_to_pick` is false.

Interlock (sim thread, every tick): while pick status is `planning|ready|executing|cancelling|recovering`, the operator's base twist, lift
velocity and tray jog are set to zero before the shield filter. The skill expects a still base (`world_model/v2/executor/house/pick/skill.py`). Esc
(latched stop), disarm, the watchdog stop and a client disconnect call `ps.cancel()` if a skill is running; the interlock stays
on while it retreats (`cancelling`, `recovering`) and is released when the status leaves `planning|ready|executing|cancelling|recovering` (holding, done,
failed, idle). A held object is not dropped by a disarm; cancel releases it. A new episode (Backspace) rebuilds the sim and the
pick session: proposals, selection, error, stale flag, skill and interlock are all fresh and the status is `idle`.

Telemetry key `pick` (only with `--task pick`): `{status, selected, error, skill: null|{state, phase info..}, proposals:[{id, label,
box2d:[x0,y0,x1,y1], mode, arm, feasible, why}], frame:[640,360], snap_pose:[x,y,yaw,lift], stale: bool, ready_to_pick: bool,
last_reject, error_help, scanning, backend, planner}`.
- `box2d` is in pixels of the 640x360 head camera, the ZED **left eye** (`ocs/fp_render.head_cam_base(left=True)`: the mount
  centre + 0.06 m along base +y, half the 0.12 m baseline). With `--task pick` the browser `ego` view is rendered from that eye
  (`render_proc.EGO_LEFT_EYE_DY`), so the boxes line up; other tasks keep the centre view. Scale by `width/640, height/360` for
  another `--width/--height`.
- `stale` = the base moved > 0.02 m or > 1 deg, or the lift moved > 0.01 m, since the snapshot (ASSUMED, user-approved 2026-11-12). Stale boxes are drawn
  grey and are not clickable.
- `snap_pose` is the base pose and lift of the snapshot behind the proposals on screen (set when a scan finishes; a scan request
  that is dropped does not change it). `scanning` = a scan is running.
- `ready_to_pick` = episode ACTIVE, hub enabled, status `idle` or `failed`, at least one feasible proposal, not stale: exactly
  the conditions under which select is accepted for a feasible, current proposal.
- `error` = raw `CODE: message` of the last failure. `error_help` (only while status is `failed`) = `{code, message, action}`, one
  short operator text per code: UNREACHABLE (move the base closer, rescan), COLLISION (path blocked, move the base, rescan),
  NO_GRASP (jaws closed on nothing, rescan), SLIP, TIMEOUT, CANCELLED, PLAN_ERROR, INFEASIBLE (select another object),
  UNAVAILABLE (object no longer in the scan). An unknown code gets a generic text.
- Episode outcome: pick success is status `holding|done`. An operator cancel (status returns to idle) and a failed pick
  (`failed`) never end the episode; only the pick success, `K`, the timeout, or the common failure predicates do.

`hello` gains `pick: {planner, backend} | null` and `episode: true|false`.

## 3. Browser (static/app.js, index.html)

- Episode banner: IDLE "Press Enter / Start to begin". ACTIVE: timer, goal. OUTCOME: result card (success / fail / ended,
  reason, metrics) and "Backspace = new episode".
- Pick panel (when `hello.pick`): Scan button (pick_propose), proposal list (label, mode, arm, feasible / why), Cancel button,
  status / skill phase / error, a READY TO PICK indicator, last_reject.
- Pick-by-name box (below the Scan row): a text field and a "Pick by name" button send `pick_query`; the reply line shows the
  chosen object, or NO_SCAN / NO_MATCH with the reason, or the tied candidates as buttons (normal `pick_select`). Typing in the
  field never drives the robot (same rule as the language box); Enter = send, Esc = leave the box.
- Box overlay: a canvas over the video, drawn only when `tel.cam == "ego"`. Boxes scale from 640x360 to the displayed image
  size. Feasible boxes are drawn green, infeasible red with the reason, stale ones grey; the selected box is thicker. Clicking
  inside a non-stale feasible box sends `pick_select`.
- Key `K` = end the episode (an entry in `inputs.KBD_EVENTS`: `"KeyK": "episode_end"`, a server event).
