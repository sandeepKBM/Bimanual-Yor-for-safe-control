# VLM target states: the proposer names the goals, planners make the motion (design, 2026-12-06)

Status: design, not built. Paths are under `world_model/v2/` unless they start with `docs/`. Nothing below is a user ruling
except the quotes in section 0; section 10 lists the open questions.

## 0. What the user asked (2026-12-06)

- "I feel like we will have to keep writing more of the skills and that is redundant we go back tothe waypoint system the VLm writes
  the goals steps to finsih said goal and uses tools to tie those steps to something in the physical work object states arobot states
  and then we have planners to follow them, probing skills to figure out the belief states in the plan and accordingly go back to the
  vlm or directly update the planner to move accordingly"
- "we wil lofc still like plan all and also the recoveries preemptively that is there my only thing is with the motion skills
  currently the vlm just saying those it is limiting"
- "HPP is one of the planners it cna use closed chain remains a option"
- "the system desing needs to be such that we could add a another planner if needed later"

So: the whole plan and its recoveries are still planned and admitted before any motion. What changes is the step format: the VLM
stops writing motion skills with numbers and writes target states. Tools ground those states in the measured world; a planner from
the registry makes the motion; the checkers admit it.

## 1. How it works today

| Part | Today | Where |
|---|---|---|
| Reply | schema v3: `failure_modes, probes, steps, recoveries, fallback` | `proposer/schema.py` |
| Steps | motion skills with numbers: `lift dz` (0.02-0.20 m), `move dx dy dz` (±0.30, ±0.20 m), `place support`, `base_move` route (lines, turns), `grasp` (side, roll, pitch), `release`; ranges ASSUMED | `proposer/schema.py:74-91` |
| Recoveries | `hold`, `retrace`, `set_down`, `let_go` | `proposer/schema.py:91` |
| Compile | steps -> `WaypointPlan(names, deltas, backups, base, grasp, pre_base)`; object deltas in metres | `proposer/compile.py`, `planners/closed_chain.py:74` |
| Planner | closed_chain only on the VLM path; HPP is registered but takes `SkillCall(cmd, a_plan, ...)` and a fixed problem (P1 lift, P2 carry, P3 place to the goal pose) | `core/registry.py:25`, `planners/hpp_planner.py:261` |
| Admission | static rows, Rule 1 (one recovery viable for every θ from every branch point), planned-path rows | `checks/`, `backends/rule1_contents.py` |
| Re-ask | failing rows tagged FIXABLE / FIXABLE_GEOMETRY / NOT_FIXABLE; FIXABLE means "the plan's move dx, dy, lift dz, waypoints or recovery kind" | `checks/fixability.py` |
| HPP on the carry path | refused by `carry_planner()`; HPP has no Rule 1 (the 11-30 design, `backends/rule1_hpp.py`, is not built) | `backends/carry/carry.py:158`, `docs/design/hpp_recovery_plan_2026-11-30.md` |

What limits it:
1. Every new behaviour needs a new skill: its arguments, ranges, schema entry, compile code and fixability tags.
2. The VLM writes metres (dx, dz, base routes). The re-ask loop then asks the VLM to tune those numbers.
3. The step format is closed_chain's input (`WaypointPlan`). HPP cannot be used from the VLM, and a third planner would need its own
   compile path.

## 2. The design in one line per layer

```
VLM (task level)          reply v4: roles, hypotheses (ordering only), query batches, failure modes, probes,
                          steps as TARGET STATES (incl. observed), recoveries as target states, fallback
  -> validator            proposer/schema.py (v4), strict, never repaired
  -> query batch          run locally in order, one budget charge per batch; answers (candidate ids + margins) back to the VLM
  -> grounder (tools)     each target -> a GoalSpec on the measured set (object goal region, grasp mode, base region, viewpoint,
                          path constraints)
  -> planner registry     closed_chain | hpp | <later planners>, one interface: plan(goals) and plan_recovery(branch, goal)
  -> PathData             the planner-independent timed path the checkers read
  -> checkers             static rows, Rule 1 on every branch point, planned-path rows (unchanged; they read PathData only)
  -> executor             run_segments with the stored recoveries
  -> probes + router      belief update -> continue | next candidate | next planner | re-ask the VLM
```

## 3. The reply: target states (schema v4)

```json
{
  "roles": {"carried": "<object id>", "goal_support": "<support id>"},
  "hypotheses": [{"about": "carried", "text": "contents likely liquid", "use": "probe choice"},
                 {"about": "goal_support", "text": "lower compartment is free", "use": "candidate order"}],
  "queries": [ ... a query batch, section 4 ... ],
  "failure_modes": [ ... as v3 ... ],
  "probes": [ ... as v3 ... ],
  "steps": [
    {"id": "s1", "target": {"holding": "carried", "grasp": "<grasp mode id>"}, "why": "..."},
    {"id": "s2", "target": {"on": "carried", "support": "goal_support", "region": "<region id>"},
     "keep": ["level"], "why": "..."},
    {"id": "s3", "target": {"released": "carried"}, "why": "..."}
  ],
  "recoveries": {"s2": [{"target": {"on": "carried", "support": "<support id>"}}, {"target": "hold_still"}]},
  "fallback": {"target": "hold_still"}
}
```

Hypotheses: the VLM may state guesses in words about any role or variable. A hypothesis only orders choices: which probes to run first,
which candidates the grounder tries first, which viewpoint to look from. No checker row reads a hypothesis, and a hypothesis never
narrows Θ or the measured set (AGENTS.md bounds rule 4). Each variable is then in one of three states: prior (the task's box), hypothesis
(the VLM's words, used for ordering only), or measured / certified (a probe reading or a tool answer with its guarantee type). The record
keeps every hypothesis with the reading that later confirmed or contradicted it.

Roles: the VLM assigns roles to object and support ids that come from code (fixed ids, types, measured boxes). It never invents
object names. The grounder checks each role against its geometry; a mismatch refuses (layout rule). Until perception gives the ids,
the present binder (`geom_bind`, privileged segmentation, ASSUMED stand-in) maps the model's names to ids.

Starting target vocabulary (relations from `core/object_state.Relation`: on, in, held_by, near):

| Target | Meaning | Grounded by |
|---|---|---|
| `holding(obj, grasp)` | both claws hold obj with a grasp mode the tool offered | grasp-mode query |
| `on(obj, support, region?)` | obj rests on the support, inside the named region if given | placement query |
| `in(obj, compartment)` | obj rests inside the compartment | placement query |
| `base_at(region)` / `base_facing(entity)` | optional; when absent the planner chooses the base | region query |
| `observed(entity, view?)` | the entity has a reading from a viewpoint (occlusion, a geometry field with no reading) | viewpoint query |
| `released(obj)` | claws open, obj stays where it is | none |
| `hold_still` | stop and hold the current pose (recovery, fallback) | none |
| `back_to(step id)` | return to the state at the start of that step (recovery) | the plan itself |

Path constraints per step: `keep: ["level"]` (object stays level). Speed is never the VLM's: admission picks it (a*, base command).

Where numbers come from: the grounder (goal regions on the measured set), the planner (motion), admission (speed), the probes (belief).
The VLM sees numbers only in tool answers (margins, distances) and picks among ids the tools return; question 2 in section 10.

What leaves the VLM's vocabulary: `lift dz`, `move dx dy dz`, `base_move` routes, the pre-grasp `arms` pose, and `place` as a motion.
What stays: grasp (as a mode choice), release, the probes, the recovery kinds (now as targets), failure modes, fallback, the request
budgets (plan 8, call-back 4; a query batch is one charge), the response cache and offline replay, the mock specs.
What is new besides targets: hypotheses (ordering only), query batches, and looking as a planned step (`observed`).

## 4. Grounding tools

The present model queries stay (`backends/model_query.py`: `arm_room`, `reach_room`, `grasp_room`, `path_clear`). The grounder adds
queries that return CANDIDATES with ids, so the VLM picks instead of writing metres:

| Query | Returns |
|---|---|
| `supports()` | support ids, their free areas, heights, and which can take the object's footprint |
| `placements(obj, support or compartment)` | region ids on that support with clearance margins |
| `grasp_modes(obj)` | grasp mode ids (side, roll, pitch) with their hold margins |
| `regions(entity)` | base region ids near an entity (for `base_at` / `base_facing`) |
| `viewpoints(entity)` | viewpoint ids (base pose, lift height, camera) from which the entity is in view, with the expected occlusion |

Looking is a planned step: `observed(entity)` is a target like any other. The grounder resolves it to a viewpoint, the planner moves
the base and lift there, and the probe takes the reading. It is planned and admitted with the rest of the plan, recoveries included.

Query batches: one reply may carry a list of queries in which a later query names an earlier answer (`{"id": "q2", "skill":
"grasp_room", "args": {"base_pose": {"from": "q1", "pick": "best"}}}`). The batch runs locally, in order, and is charged to the
planning budget once per batch, not once per query. It is JSON checked by `proposer/geo_schema.py` (structure, references to earlier
ids only, the per-batch query cap of `check_caps`); no model-written code runs. A failed query stops the batch at that point and the
answers so far go back to the VLM. Run 3 live ended 3 of its 4 worlds at `request_cap` (`bimanual_data/results/run3_live_2026-12-05`);
batches cut the number of requests a world needs.

`resolve(target, world_set) -> GoalSpec`:
- object goal region (pose set: position box + yaw interval) on the measured set, not the truth world;
- grasp mode; optional base region; path constraints (`level`);
- provenance: the query, its answer, the guarantee type (`proof`, `sampled` with n, `missing`) and the MEASURED / MODEL / ASSUMED
  tag of every number it used.

Grounding is a check too: a target that resolves to an empty set refuses with the reason, and the reason goes back to the VLM.

Perception option: the binder that maps entities to ids uses privileged sim segmentation today (`backends/geom_bind.py`, ASSUMED
stand-in). SAM 3 masks on the room photos are a candidate replacement; its residual (wrong or missed ids over n worlds) would be
MEASURED and the result re-run on the same worlds (AGENTS.md bounds rule 5).

## 5. The planner interface (closed_chain, HPP, later planners)

Today `core/types.Planner` is `plan(ws, task, sim, theta) -> BimanualPlan`, but each planner reads a different `task`:
closed_chain a `WaypointPlan`, HPP a `SkillCall(cmd, a_plan, ...)`. The interface below gives every planner the same input and the
checkers the same output, so a planner is added by registering it.

```
class Planner(Protocol):
    name: str
    def capabilities(self) -> Capabilities: ...
        # which target kinds and constraints it plans: e.g. closed_chain = object moves with the base held per segment, level;
        # hpp = whole body (base, lift, both arms), base free at both ends, grasp leg
    def plan(self, ws, goals: list[GoalSpec], sim, theta, opts) -> BimanualPlan: ...
    def plan_recovery(self, ws, plan, branch: BranchPoint, goal: GoalSpec, sim, theta, opts) -> BimanualPlan: ...
```

Output contract: every `BimanualPlan` carries `PathData` per segment, on the DT grid: time, path parameter, base x y yaw, lift,
14 arm joints, object pose and velocity, the planned limits, branch keys, stop-end keys, and `plan_key`. This generalises closed_chain's
path samples and the `HppPathData` of the 11-30 design. The checkers (static rows, Rule 1, planned-path rows) read only `PathData`,
never a planner's internals.

Selection: the task (`TaskDef`) or the run config names an ordered planner list, e.g. `["hpp", "closed_chain"]`. The first planner
whose capabilities cover the goals plans. A `PlanRefused` moves to the next planner on the list; the record names the planner that
planned and every refusal before it. No silent substitution: a planner that cannot plan a goal kind is skipped with its reason.

Adding a planner later:
1. implement `capabilities`, `plan`, `plan_recovery`, emitting `PathData`;
2. register it in `core/registry.PLANNERS`;
3. pass the contract test (`tests/fast/test_contracts.py`) and a planner conformance test (`tests/sim/`): the same goals on the
   golden worlds produce `PathData` the checkers accept, and a refusal is a `PlanRefused` with a reason.

Adapters inside `planners/`:
- closed_chain: `GoalSpec` list -> `WaypointPlan` (deltas from the current object pose to each goal region's centre; the base move
  from `base_at`). Its IK, branch DP, TOPP-RA timing and backups are unchanged.
- hpp: `GoalSpec` -> the problem goal (`backends/hpp_problem.build_problem` takes the goal pose, goal support and base region from
  the GoalSpec instead of the task's fixed goal). P1 / P2 / P3 stay as HPP's internal parts.

`carry_planner()` stops refusing HPP once HPP emits `PathData` and Rule 1 for HPP exists (build step 10).

Candidate further planners (none chosen): cuRobo (GPU collision-aware IK and motion generation for the arms; its licence must be checked
before use). A cuRobo planner would enter through the three methods above and the conformance test, like any other. Grasp generators
(e.g. GraspGen) are out of scope while the grasp is a rigid weld.

## 6. Recoveries planned ahead (the rule does not change)

Rule 1 stays: for every motion step, at every branch point, one recovery is admitted for every θ in Θ_t, before motion. What changes is
how a recovery is written and planned:
- The VLM writes recoveries as targets (`on(carried, <support>)`, `hold_still`, `back_to(s1)`).
- The grounder resolves each recovery target per branch point (the nearest support that fits can differ along the path).
- The planner's `plan_recovery` makes the motion from that branch point: closed_chain through `backup_phases_for`; HPP through the
  path-clock stop and `wb_retrace` / `wb_advance` of the 11-30 design.
- The checkers admit each one; the executor stores them as the segment's backups.

## 7. Run time: probes and the router

Probes update Θ_t; a reading never shrinks the world set (AGENTS.md bounds rule 4). After each update the router decides with the
fixability tags, retagged for the new knobs:

| Tag | The failing rows depend on | Action |
|---|---|---|
| covered | nothing fails: the admission still covers Θ_t | continue (Rule 3 cover) |
| PLANNER_FIXABLE | choices the planner or grounder makes inside the same targets: path, timing, base stand-off, grasp sample, placement candidate inside the region | without the VLM, cheapest first: (a) the grounder's next candidate (placement, grasp mode, viewpoint), (b) the next planner on the list; then re-admit. When (a) and (b) are spent, the row is treated as TARGET_FIXABLE |
| TARGET_FIXABLE | the targets themselves: the support, the grasp mode, a missing set-down and regrasp | re-ask the VLM with the evidence (readings, failing rows, worst vertex, the hypotheses a reading contradicted); the VLM may give another plan, new hypotheses, or an `observed` step |
| NOT_FIXABLE | a missing row or an ASSUMED value no plan can change | refuse; run the fallback |

During motion the executor first switches to a stored, admitted recovery. Re-planning starts from rest after that, not live: HPP solve
time for this use is not measured. Question 4 in section 10.

## 8. Old runs

Schema v3 (motion skills) stays loadable so that old runs replay. The schema version is a `core/config.py` setting, not a new
`BIMANUAL_*` flag.

## 9. Build order (one commit and one test per step, smallest first)

1. `GoalSpec`, `Capabilities`, `BranchPoint`, `PathData` types in `core/types.py`; contract test.
2. Query batches in `proposer/geo_schema.py` and the geometry loop (references to earlier ids only, per-batch cap, one charge per
   batch). Works on today's v3 replies too. Test: a batch with a bad reference is rejected; a batch costs one request.
3. Grounder in `backends/` with the present queries plus `supports`, `placements`, `grasp_modes`, `regions`, `viewpoints`; candidates
   carry ids, margins and the guarantee type; fast tests on set worlds.
4. closed_chain adapter `GoalSpec -> WaypointPlan`. Gate: the fixture plan written as targets reproduces today's goldens (SAME).
5. The planner interface on closed_chain and hpp; ordered selection from `TaskDef` / config; contract test.
6. HPP problem goal from `GoalSpec`. Gate: the drawn `box_bookcase` worlds give the same HPP plans as today.
7. `observed` steps: a viewpoint goal (base pose, lift, camera; no object motion) planned by the planner list, then the probe at
   that pose. Test: an occluded entity gets a reading after the step; the step is admitted like any motion step.
8. Schema v4 (roles, hypotheses, query batches, targets incl. `observed`), prompt, `mock:v4` fixtures; validate and compile; v3 kept
   for replay. Test: no checker row reads a hypothesis; the record keeps each hypothesis with the reading that confirmed or
   contradicted it.
9. Router: retag `checks/fixability.py`; the escalation order of section 7 (next candidate, next planner, then the VLM). Test: a
   PLANNER_FIXABLE refusal with a spare candidate makes no VLM request.
10. Rule 1 for HPP (`backends/rule1_hpp.py`, the 11-30 design); after it `carry_planner()` admits HPP.
11. Mock run on Run 3 worlds 0-9 (`mock:geo:oracle` in v4) against v3 on the same worlds, seeds and perception; reported per world:
    outcome, `refused_by`, requests used, batches, candidates tried, planners tried. A live screen only when the user asks.

Options after step 11 (question 7): SAM 3 masks in the binder in place of privileged segmentation (residual MEASURED, re-run on the
same worlds); cuRobo as a further planner (licence check first).

## 10. Questions for the user

1. Is the starting vocabulary (holding, on, in, base_at, base_facing, released, hold_still, back_to; keep level) the right start?
2. Does the VLM pick only among ids the tools return, or may it also give a number (for example a placement offset) that the grounder
   then checks?
3. Planner order: one list per task in `TaskDef`, one list per run, or may the VLM name the planner per step?
4. May the router re-plan without the VLM during a carry (from rest, after a stored recovery), or only before motion?
5. Does v3 (motion skills) stay as a baseline in comparisons, or only for replay?
6. Query batches: what per-batch query cap (a new ASSUMED value)?
7. SAM 3 for the binder and cuRobo as a further planner: look at them now, or after build steps 1-11?

Mechanisms taken from others' work: per-variable prior / hypothesis / certified states, the query graph per request, the escalation order
and perception as a planned action follow TAMPAgent (arXiv 2611.03584; notes in `docs/status/literature_notes.md`, section "TAMPAgent").

## 11. Risks and what this does not cover

- HPP plans cannot be admitted with recoveries until Rule 1 for HPP exists (step 10).
- The grounder is a new source of error. Its candidates are sampled; each answer states its guarantee type and n.
- The binder is an ASSUMED stand-in until perception supplies object ids.
- The target vocabulary can also grow, but one target kind covers many motions.
- A planner whose capabilities do not cover a target refuses where a hand-tuned waypoint plan works today.
- HPP open issues carry over: back-edge wheel liftoff (drawn worlds 3, 5, 9), grasp freedom (worlds 4-8), the world-9 probe misreads.
- No new ASSUMED value is set in this doc. Every value a step introduces (candidate counts, region sizes, tolerances) is raised to
  the user when it is introduced, before any result rests on it.
