# docs/ index

The one list of every document under `docs/`, with its status. Built 2026-11-05; updated 2026-11-17. Keep it up to date when you add,
supersede or archive a doc. If two docs disagree: user rulings in `docs/status/decisions.md` win, then `docs/paper/claims_2026-11-02.md`,
then the code for facts about the code. Simulation only; hardware rules are in `AGENTS.md`.

## Read first

1. `AGENTS.md` (repo root): how to operate here; robot limits point to `world_model/v2/robots/nero_arm/config.py`.
2. `docs/status/current_state_2026-11-17.md`: what is built, wired and tested, what is not, open findings, pending work.
3. `docs/status/decisions.md`: user rulings in one table, newest first, with status; the questions still open.
4. `docs/paper/claims_2026-11-02.md`: the four claims; §3 = the problem statement (user, 11-05); §8 = open decisions.
5. `docs/status/checker_design_2026-11-05.md`: the checker design; partly built (its 11-17 status note maps design to code).
6. `docs/paper/proposal_2026-10-27.md`: the formulation basis (needs revision; read its status banner first).

## Current work, in one paragraph

Hidden-contents carry in `world_model/v2/nero/contents/`: a tray of 2/4/6 mugs (hidden fill), a closed box (hidden mass and centre of
mass) and the pot. The grasp is a rigid weld (ASSUMED) with the NYU gripper. The base-move demo is `box_bookcase` (USER 11-16): lift
the box, drive the swerve base about 2.5 m, turn, and place it in the lower compartment of a bookcase. The proposer (Codex
`gpt-5.6-sol:high`, `world_model/v2/proposer/pan/llm.py` DEFAULT) writes the plan from a goal-only prompt; the run path is `world_model/v2/runs/carry/probe_select.py`
(probe, static admission, planned-path rows, Rule 1 through `world_model/v2/backends/rule1_contents.py`, then `world_model/v2/executor/executor.py` with Rules 3 and 4).
Probe default: `claw_guard` (`world_model/v2/backends/carry/probe.py` `PROBE_METHOD`). Rule 1 always plans with ClosedChainPlanner; elsewhere
ClosedChainPlanner plans every carry task (`carry.resolve_planner`, `world_model/v2/backends/carry/carry.py`; USER 11-24); a task it cannot plan is refused at planning; `BIMANUAL_PLANNER=scripted` or `planner="scripted"` reproduces old runs. Status
in detail: `docs/status/current_state_2026-11-17.md`.

## All documents

Status: **current** = use it; **superseded by X** = use X instead; **history** = record only, do not act on it.

### docs/paper

| Path | Purpose | Status | Date |
|---|---|---|---|
| `paper/claims_2026-11-02.md` | claims, evidence, scope, open decisions; §3 problem statement | **current** (headline, claims 1-3, Lemma 1, A1-A5 not yet restated for §3: user) | 11-02, §3 11-05 |
| `paper/demos_2026-11-01.md` | demo set and test-world method | current for the test-world method; main demo pending (claims §8 item 1); claim-5 and claw parts obsolete | 11-01 |
| `paper/proposal_2026-10-27.md` | thesis proposal: formulation, assumptions, baselines, metrics, references | current as formulation basis; **needs revision** for 11-01..11-05 (banner lists the superseded parts) | 10-27 |
| `archive/paper/claims_2026-10-27.md` | five claims, pan demo | superseded by `claims_2026-11-02.md` | 10-27 |
| `archive/paper/claims_2026-10-26.md` | claims C1-C6, Demo C | superseded by `claims_2026-11-02.md` | 10-26 |
| `paper/theorems_T1_T2_draft_2026-10-16.md` | T1 soundness, T2 monotonicity proofs (base rows) | history; proof techniques reusable for claim 1 / Lemma 1 | 10-16 |
| `paper/theorems_T3_T4_draft_2026-10-16.md` | T3 completion, T4 recovery existence (base carry) | history; proof techniques reusable for claims 2 / 3 | 10-16 |
| `paper/experiment_plan_2026-10-16.md` | experiments E1-E7 | superseded by `claims_2026-11-02.md` | 10-16 |
| `paper/YOR_Thesis_Full_Idea_and_Demonstration_Plan_2026-10-15.docx` | earlier thesis statement, demos A-F | superseded by `claims_2026-11-02.md` | 10-15 |
| `paper/Bimanual_Thesis_Literature_Journey_2026-10-13.docx` | literature narrative | history | 10-13 |
| `archive/paper/draft_2026-10-12/main.tex`, `main_v1.tex`, `main_v2.tex` | paper draft "Confidently Wrong" (VLM priors, perception) | history | 10-12 |
| `archive/paper/figs/zono_explainer.py`, `.png` | zonotope explainer figure | history | 10-12 |

### docs/status

| Path | Purpose | Status | Date |
|---|---|---|---|
| `status/current_state_2026-11-17.md` | built / wired / tested / not built; open findings; pending work | **current** | 11-17 |
| `status/decisions.md` | ledger of user rulings (one table, with status) and open questions | **current** | 12-02 |
| `design/architecture_2026-12-02.md` | the stack as built: layers, core types, the carry flow, where the code splits, target order | **current** | 12-02 |
| `design/house_attach_2026-12-02.md` | how the house stack attaches to the current architecture (design, not built) | **current** | 12-02 |
| `status/geometry_probe_design_2026-11-19.md` | Codex establishes scene geometry by probes: four lab cameras (photos to Codex, depth to the robot software), geometry structure, probe catalog, checker over the geometry set | draft design, not built; 6 ASSUMED values to rule | 11-19 |
| `status/checker_measured_set_plan_2026-11-19.md` | plan for the checker over the measured set (M1-M8) and the retire/delete list; for the user to read and tune | plan, not built (USER 11-19: later) | 11-19 |
| `status/2026-11-19_handoff_auto.md` | machine-written handoff | snapshot | 11-19 |
| `status/speed_envelope_design_2026-11-16.md` | speed modulator inside a certified bound | draft design, not built | 11-16 |
| `status/table_behind_design_2026-11-09.md` | table-behind task (swerve base, tray6 and box to the table behind): TaskDef, plan vocabulary, checker rows 3a-3g, tracker, AgentChord port, run protocol | current for the base rows and `tray6_behind`; `box_behind` dropped as a demo 11-16 (replaced by `box_bookcase`); base-stop rows are in `world_model/v2/checks/base_stop.py` (11-16/17); open questions Q1-Q8 | 11-09 |
| `status/tracker_skills_design_2026-11-09.md` | arm tracker skills T1-T4, skill cards, proposal aids | current; design only; AS1-AS8, Q1-Q8 open | 11-09 |
| `status/probe_selection_build_spec_2026-11-09.md` | probe selection build spec | current as the spec of `world_model/v2/runs/carry/probe_select.py` (later rulings in the ledger) | 11-09 |
| `status/probing_skills_research_2026-11-09.md` | literature on probing skills (system identification, information gain) | current (paper numbers not checked; prior art, not a claim) | 11-09 |
| `status/2026-11-03_handoff_notes.md` | planner decisions D1-D7, 11-03 snapshot | history (11-17 note at the top); current state: `current_state_2026-11-17.md` | 11-03 |
| `status/checker_design_2026-11-05.md` | task-agnostic checker design; Rules 1-4 as checker calls | current as the design; partly built (11-17 note maps it to code) | 11-05 |
| `status/probe_limits_2026-11-05.md` | what the NERO arms can probe from joint torques | **current** (MODEL; conditional on an ASSUMED torque-read error) | 11-05 |
| `status/literature_notes.md` | literature notes moved from session memory | current reference | 11-05 |
| `status/lit_probing_belief_2026-11-03.md` | literature on probing and online belief estimation | current (shallow search; adopted mechanisms, not a claim) | 11-03 |
| `archive/status/2026-11-03_handoff_auto.md` | machine-generated handoff snapshot | history | 11-03 |
| `status/coffee_tray_approach_2026-11-02/` (`.tex`, `.pdf`, `agentchord_plan.dot/.pdf`) | coffee-tray status note, AgentChord plan graph | history (scripted plan retired 11-03) | 11-02 |
| `status/pan_skills_rebuild_2026-10-30.md` | pan skills rebuild (mink, RoboTwin) | history | 10-30 |
| `status/pan_constraint_layer_vs_vizcoast_2026-10-28.md` | pan: our constraint layer vs VIZ-COAST | history (10-28 headline superseded inside) | 10-28 |
| `status/pan_grasp_two_arm_2026-10-28.md` | pan: one claw vs two, grasp proposer | history (grasp out of scope) | 10-28 |
| `status/2026-10-22_owner_notes.md` | owner notes, TAMP/gatekeeper | superseded by `claims_2026-11-02.md` | 10-22 |
| `archive/status/2026-10-22_handoff_auto.md` | machine handoff snapshot | history | 10-22 |
| `archive/status/2026-10-21_owner_notes.md` | owner notes, TAMP/gatekeeper | superseded by `claims_2026-11-02.md` | 10-21 |
| `archive/status/2026-10-21_handoff_auto.md` | machine handoff snapshot | history | 10-21 |
| `status/2026-10-17_tamp_status.md` | TAMP layer status | superseded by `claims_2026-11-02.md` and the 11-03 handoff notes | 10-17 |
| `archive/status/2026-10-17_handoff_auto.md` | machine handoff snapshot | history | 10-17 |
| `status/2026-10-16_report.md` | report and plan (10-16 frame) | superseded by `claims_2026-11-02.md` | 10-16 |
| `status/finetune_study_2026-10-16.md` | VLM fine-tuning study | history (VLM fine-tune not active) | 10-16 |
| `status/prior_art_2026-10-15.md` | prior-art web check | history (10-15 framing); rows still the prior-art list; claims §7 is newer | 10-15 |
| `status/observations_2026-10-15_pick_vlm.md` | live VLM pick test | history (small n) | 10-15 |
| `status/observations_2026-10-12.md` | lab notebook, teleop/perception/language | history | 10-12 |
| `status/molmospaces_integration_plan.md` | house-scale scene plan | history | 10-05 |
| `status/mpc_fl_abstraction_options.md` | FL-MPC constraint-abstraction options | history (FL-MPC is `world_model/v2/controllers/flmpc/`) | 10-05 |
| `status/pin_cup_fix_2026-10-08.md` | pin_cup carrier fix | history | 10-08 |
| `status/stale_inventory_2026-10-08.md` | stale-data inventory after the pin_cup fix | history | 10-08 |
| `status/vdirect_f_handoff_2026-10-01.md` | learned-WM falsifier handoff | history (learned WM dropped 10-15) | 10-01 |

### reports (study PDFs)

| Path | Purpose | Status | Date |
|---|---|---|---|
| `../reports/2026-11-13_fable_studies/` (`README.md`, `overview/overview.pdf`, `fable_studies_2026-11-13_all.pdf`) | four report-only studies: better demonstrations, recovery algorithm, VLM per-phase scene plan, unhandled cases | input for decisions; nothing in them is approved or built; questions open. Untracked: it exists only in the `contents-armside2` working tree | 11-13 |

### Code map: files added 11-16/11-17 (paths under `world_model/v2/`)

| Path | What |
|---|---|
| `world_model/v2/checks/base_stop.py` | Rule 1 rows of the base-stop recovery of a `base_move` step; program `base_stop_finish` |
| `world_model/v2/runs/carry/runtime_rules.py` | run-time Rule 3 / Rule 4 helpers; `rule4_hook` (offline mock target proposer) |
| `world_model/v2/robots/nero_arm/gjk_numba.py` | Numba GJK distance (the only path; the scipy switch was removed 11-19) |
| `nero/results/base_stop_card_2026-11-16/` | MEASURED stop card per level (L1, L2; no L3) |
| `nero/results/accel_k_2026-11-17/` | k = achieved / planned acceleration (before vref) |
| `nero/results/bookcase_codex_2026-11-16/` | live Codex runs 1 and 2 on `box_bookcase` |
| `nero/results/{assumed_sweep,tilt_table,speed_mono,z3_box,z3_stage0,box_place_video}_2026-11-16/` | sweeps of ASSUMED values, tilt tables, monotonicity, Z3 prototype, place video |
| gate tests | `world_model/v2/tests/fast/test_base_stop_rows.py`, `world_model/v2/tests/fast/test_remaining_route_gate.py`, `world_model/v2/tests/fast/test_base_stop_card_gate.py`, `world_model/v2/tests/sim/test_base_stop_gate.py`, `world_model/v2/tests/sim/test_vref_gate.py`, `world_model/v2/tests/sim/test_support_exempt_gate.py`; `world_model/v2/tests/sim/test_gjk_numba_gate.py` |

### docs/design (current: the 11-30 HPP recovery plan; the Sept-Oct docs are not current)

| Path | Purpose | Status | Date |
|---|---|---|---|
| `design/vlm_target_states_2026-12-06.md` | VLM writes target states instead of motion skills; hypotheses, query batches, looking as a planned step; grounding tools; one planner interface (closed_chain, HPP, later planners); router after probes; build order; open questions §10 | current (design, not built) | 12-06 |
| `design/vlm_v4_2026-12-07.md` | the v4 reply in plain words: who does what, the proposed three rounds (outline, steps, set-down places), vocabulary, a box_bookcase example, build state, open questions | current (rounds proposed, not approved) | 12-07 |
| `design/hpp_recovery_plan_2026-11-30.md` | HPP plans in the recovery pipeline (Rule 1/3/4, cascade) + the mid-carry weight-change scenario on world 6; the 11-30 HPP probe results; open questions §7 | current (plan, not built) | 11-30 |
| `design/MASTER.md` | old single source of truth (cooperative safety + learned WM) | superseded by `claims_2026-11-02.md`; history | 09-29 |
| `design/world_facts_interface_2026-10-22.md` | world-facts interface proposal | superseded; idea used in `world_model/v2/stack/` | 10-22 |
| `design/teleop_safeset_direction.md` | teleop safe-set direction | superseded (learned HJ dropped 10-15, teleop 11-04) | 09-18 |
| `design/baselines.md` | FL-MPC cup-collect baselines | history | 09-16 |
| `design/comparison_results.md` | FL-MPC cup-collect comparison results | history | 09-21 |
| `design/positioning.md` | FL-MPC cup-collect positioning | history | 09-21 |
| `design/comparison_plan.md` | comparison plan vs NeHMO/HaMMaR | history | 09-14 |
| `design/collision_fidelity.md` | collision audit of the old cup-collect model | history | 09-14 |
| `design/mpc_formulation.md` | mpc7 / JointMPCv7 formulation | superseded (mpc7 defunct; FL-MPC) | 09-08 |
| `design/method.md` | Piper-era method | superseded by `MASTER.md`, itself superseded | 09-06 |
| `design/state_spaces.md` | state spaces for the HJ / learned-WM layers | superseded (learned WM dropped 10-15) | 09-06 |

### docs/runbooks and top level

| Path | Purpose | Status | Date |
|---|---|---|---|
| `runbooks/add_a_task.md` | add a carry task or change its environment: the task YAML, its fields, task_check, what to measure | current | 12-07 |
| `runbooks/hpp_env.md` | the HPP planner env: create, versions, pyhpp settings, the 11-27 spike | current | 11-27 |
| `runbooks/slurm.md` | sbatch rule: generous `--time`, self-release | current as a general rule; who may submit where: `AGENTS.md` + user's compute rules | 09-06 |
| `runbooks/slurm_rules_vendor_skill.md` | vendor Slurm rules copy | superseded for node choice; history | 09-06 |
| `offload.md` | Box uploader + Slurm gateway adapter | reference; network actions need the user's approval | 09-21 |
| `safeteleop_release/` | SafeTeleop (browser teleop, simulation only): `RELEASE_HANDOFF.md` (install, start, check), `RELEASE_NOTES.md`, `VALIDATION_RESULTS.md`, `FEATURE_AUDIT.md`, `VISUALIZATION_DESIGN.md`, `PROTOCOL_BETA.md`; code in `world_model/v2/runs/house/teleop/` and the layer folders | current | 11-24 |
| `README.md` | this index | current | 11-17 |
