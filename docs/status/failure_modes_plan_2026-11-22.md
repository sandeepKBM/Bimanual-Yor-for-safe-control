# Plan: `failure_modes` replaces `phenomena` (USER 11-22), to build AFTER Run 3b

Rulings (USER 11-22):
- Fixed kinds, one per checker row.
- `failure_modes` REPLACES `phenomena`. The PH ids become `depends_on` values.
- A missed failure is logged only.
- Order: Run 3b on the current code first (baseline), then build this, then Run 3c on the same worlds.

The owner wrote this plan; nothing below is built. Paths are under `world_model/v2/`.

## Reply format (schema v3)
`{failure_modes, probes, steps, recoveries, fallback}`. `failure_modes` is a list of entries:

| Field | Rule |
|---|---|
| `id` | unique string (`f1`, `f2`, ...) |
| `kind` | in `KINDS` (one per checker row), or `"no_row"` (then `name` is required) |
| `steps` | indices into `steps`, or `"all"` |
| `why` | text of at most `MAX_WHY` characters. It states the physical cause. Advice words are linted, as for the cards. |
| `depends_on` | a list; each value is a PH id (`skills/catalog.PHENOMENA`), a geometry field name, or `"none"` |
| `handle` | exactly one of: `{probe: skill}`, where the skill must be built and must measure one of the PH ids in `depends_on` (today's rule, moved); `{choice: text}`, where the text names the plan field that addresses it (level, grasp side, ...); `{recovery: id}`, where the id must exist in `recoveries`; `{accept: reason}` |

- v2 replies (`phenomena`) stay parseable, so the old records still replay. New prompts ask only for v3.

## Code changes
1. **Kinds registry: new `world_model/v2/checks/kinds.py`.**
   - It holds `KINDS = {name: dict(checks=<one line, from the row's docstring>, unit, source="file:function")}`.
   - Step 0: a Haiku search lists every Row name the checker code produces (`Row(name=...)` and `Row("...")` in `stack/checks`,
     `adapters`, `nero/contents`) with file:line. The owner then fixes the list.
   - New test `stack/tests/test_kinds_registry.py`: every Row name produced in a set of reference runs is in `KINDS`.
2. **`world_model/v2/proposer/schema.py`.**
   - `V3_KEYS`; `_failure_modes_probes(raw_fm, raw_pr, errs)` replaces `_phenomena_probes` for v3.
   - `phenomena_of(failure_modes) -> list` in the old v2 shape (`id`, `why`, `handle` `measure` / `unmeasurable`). The probe skills
     of the entries give `measure`; PH ids with no probe give `unmeasurable` (with the entry's `why`).
   - `TaskPlan` keeps a `phenomena` attribute filled by `phenomena_of`. Then `probing.py`, `checks/coverage.py`,
     `probe_select.py`, `runtime_rules.py`, `proposer_compare.py` and `same_worlds.py` need no change.
     The checker's own coverage list (`TaskDef.phenomena`) is unchanged.
3. **`world_model/v2/proposer/prompt.py`.**
   - `SYSTEM_V3` format section for `failure_modes`.
   - A kinds card rendered from `KINDS` (mechanism and unit only, no advice). It goes next to the robot card.
   - `prompt_version` "v3fm".
4. **Grading: new `stack/checks/grade.py`** (pure).
   - `grade(failure_modes, rows) -> dict(named_failed, missed, false_alarm, no_row)`:
     - `named_failed`: a named kind whose row refused, with the margin and the step;
     - `missed`: a row refused that the list did not name. It is logged only (ruling).
     - `false_alarm`: a named kind whose row passed. It is logged.
     - `no_row`: entries with no checker row. They are flagged to the owner as possible model gaps.
   - Callers: the admission phase of `probe_select` (after Rule 1 and the rows), and the planner rejection path. The result goes
     to `rec["failure_modes"]`.
5. **Re-ask evidence.** `reask_evidence_block` and `rejection_prompt` add one line per `named_failed` entry. For example:
   `you named claw_dynamic at step 4; its handle (choice: L2) still fails by 3.1 N`.
   - `missed` entries are NOT added to the evidence (ruling: logged only).
   - The checker's own refusal reasons stay as they are today, so a missed row is still shown as a refusal. It is simply not
     marked as "you did not name it".
6. **`world_model/v2/proposer/mock.py`:** the fixtures emit v3 `failure_modes`, mapped from their v2 `phenomena`.
7. **T1 stays** (a reading shows a PH unknown that no failure mode depends on). It is about an unknown, not a failure, so the
   "logged only" ruling does not cover it. The owner will raise this with the user before building.

## Tests
- Schema: valid and invalid v3 entries (unknown kind, a probe that does not measure `depends_on`, a missing recovery id,
  `no_row` without a name).
- `phenomena_of`: every v2 mock fixture, converted to v3 and back, gives the same probe selection and the same Rule 2 triggers.
- `grade`: named_failed, missed, false_alarm and no_row cases.
- Prompt gate: no advice words in the kinds card; the kinds card equals `KINDS`.
- `tests/fast/test_dependency_rules.py` stays green (`grade.py` and `kinds.py` import no physics).

## Waves
| Wave | Who | What |
|---|---|---|
| 0 | Haiku search | Row name list with file:line |
| 0 | owner | fix `KINDS`; raise T1 with the user |
| 1 | Sonnet A | 1, 2, 3, 6 (+ tests) |
| 2 | Sonnet B | 4, 5 (+ tests) |
| 3 | owner | full suite on rlab4; commit; Run 3c (mock, then live) on the Run 3b worlds |

## Records
- `rec["failure_modes"] = dict(list, graded=dict(named_failed, missed, false_alarm, no_row), prompt_version)`.
- Run 3c summary: per world, the counts of the four grades, next to the Run 3b outcome.

## Appendix: KINDS, fixed by the owner from the wave-0 row search (11-22)
One kind per physical failure. Each checker row name maps to one kind through `kind_of(row_name)` (the exact name or a prefix
before `[` / `.` / `:`). Rows that are not a physical failure go in `NON_FAILURE`; they are never graded.

| Kind | Rows and refusal reasons that map to it |
|---|---|
| arm_torque | torque_payload, rest_payload, base_torque, base_stop.torque, base_stop.landing_hold, exact-torque rows, stop / hold_after_stop / retrace / advance / decel_to_target / hold_poses torque rows |
| claw_force | claw_dynamic, claw_payload |
| base_tip | base_tip, pre_base_tip_unloaded, base_stop.tip |
| open_content | open_content, base_open_content, base_stop.open_content |
| object_tilt | obj_tilt |
| support | support_dest, landing[...], landing.not_supported, base_stop.goal_support |
| collision | collision, base_sweep, base_sweep_pre, pre_base_sweep, base_stop.continuation, approach_clearance, roof_clearance, base_height |
| joint_limits | joint_pos, joint_speed, retreat_speed |
| reach | reach, unreachable, grasp_unreachable, disconnected, fk, "no in-limit solution", approach_standoff, approach_via, approach_rrt, retreat |
| closed_chain | closed_chain |
| grasp | grasp_capture, grasp_approach, grasp_hold |
| base_stop | base_stop.in_route, base_stop.at_rest, base_stop.recovery, base_stop.next_step |
| recovery | dynamic[...], R_K..., not_executable |
| base_route | base_route_form, base_route_range, base_plan |
| timing | toppra |
| goal | goal, plan_shape |

- `NON_FAILURE`: coverage, probe_rung, missing_card, theta_t, rule1, U, R, compile, plan_geometry, plan_timing, plan,
  static_action, a_le_a_admit, no motion.
- Names the search could not resolve (parameterised names in exact_torque, rule1_contents, rule4, z3_oracle, static_admission)
  are caught by the registry test on reference runs. An unknown name fails that test.
