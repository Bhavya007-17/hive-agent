# Progress

One row per phase. A gate cell holds the date, the commit the self-check ran on, the profile and the
result of each self-check item. Raw output is kept under `runs/selfcheck/` on the machine that ran it.
A phase is closed only when every item of its gate passed.

| Phase | LAPTOP gate (date, commit) | DESKTOP gate (date, commit) |
|---|---|---|
| A0 laptop ready | 2026-11-14, `4925016`, profile laptop. **OPEN: item c not passed.** a) machine check PASS. b) Hive-side baseline PASS: `check.mjs` 8/8 on core patch v1 against the fake fleet, then no execute_skill servers in domain 77. c) LLM probe FAIL: no endpoint, model or key in `.env` yet. d) tree, CLAUDE.md, this file: done. | none in this phase (Phase D0 checks the desktop machine and the cars) |
| A0E car emulators | 2026-11-16, `4bf9a52`, profile laptop, emulated cars on CycloneDDS. **Items a to e of the plan PASS; one note on e, see Open items.** Run: `scripts/a0e_selfcheck.sh`, every gate first on a deliberately bad case; raw output `runs/selfcheck/a0e/20261116T125518/selfcheck.log`. a) PASS: spike (three contexts in one domain fail, the fleet's domains pass); with the emulator up each car's own topics are visible in its own domain only and `/emu/*` only in domain 99. b) PASS: rosbridge probe on 9091-9093 (fails with nothing running and with a `scan_stale` fault): topic lists with types, `/scan` 7.5 Hz through the websocket (38 messages in 5 s), 360 ranges, frame `laser`; one 640x480 `rgb8` camera frame saved. c) PASS with truth traces: one `{linear.x: 0.3}` drives 0.90 m until the stop; `{linear.x: 0.05}` is PWM 25 and moves 0.00 mm; during a `link_drop` a zero Twist is not counted and the car drives on. d) PASS: closed jaws carry the block 0.47 m, open jaws leave it. e) `git grep -n hive_car_emulator -- hive_agent/` is empty: PASS. Manifests: `knowledge/emulated/<robot_id>.json` for the three cars. Tests: 1212 passed, 97 % line coverage of `hive_car_emulator` and `scripts`. | none in this phase (Phase D0 diffs `knowledge/emulated` against the real cars) |
| A1 AgenticROS + cmd guard | 2026-11-17, `ce6bc1e`, profile laptop, emulated cars on CycloneDDS (not hardware). **Items a to g PASS.** Run: `scripts/a1_selfcheck.sh` on a clean tree, every item first on a deliberately bad case (18 rejected as they must be); raw output `runs/selfcheck/a1/20261117T232751/selfcheck.log`. It passed first on `2b1c7d5` (`runs/selfcheck/a1/20261117T193305/selfcheck.log`); a read-only audit of the motion paths then found that an override cutting a guard motion short owed no zeros (an operator who never published left the car with the guard's last command), fixed in `ce6bc1e` with its tests red first (9 failed), and this run is the rerun. a) PASS: a no-op core mutant survives (rejected), then 5 anchored mutants of `guard_core.py` (cap clamp, deadman, estop latch, override, precedence) each fail their tests; floor gate FAIL with a missing anchor, then `FLOOR FALSIFICATION: PASS`; 225 guard tests passed. b) PASS through the Python client: capabilities exactly what each profile allows (camera car `take_snapshot`, gripper car `gripper_set`, lidar car neither; no `drive_base`, no `publish_topic`); `/scan` 360 ranges; the camera read is reported as truncated (originalSize 1229010), the frame comes as a 640x480 PNG from `take_snapshot`; truth shows the jaws open, then closed. c) PASS: `timed_move` v 0.15 for 0.5 s through the capability, guard_state timed -> idle, completed, truth moved 0.039 m then PWM 0/0; v 0.05 without a floor: PWM 25, 0.0000 m (rejected), with the floor: lifted to 0.15, moved 0.038 m, stopped. d) PASS: SIGKILL of the MCP server while a direct command refreshed: first zero `/cmd_vel` 0.323 s after the kill (limit 0.5 s; 0.314 to 0.373 s over 5 runs), truth standing. e) PASS: `manual_publisher` -> override with foreign_pubs 1, a move sent during it refused, nothing published; idle 0.08 s after the clear. f) PASS: measure_deadband.py refuses a guard with a floor, then all three cars v_start 0.15 m/s, w_start 1.2 rad/s, wheel_start 0.15 m/s (emulated, = the motor model's prediction), BODY LINT OK. g) PASS: `--check` FAIL on a hand-edited config, then `CONFIG CHECK: OK (3 checked)`. Isolation PASS; nothing left running. Tests: scripts 1203 passed, hive_car_stack 225, hive_agent 224 (coverage: guard_core 100 %, cmd_guard 96 %, agenticros client 93 %, car_params / gen_agenticros_config 100 %, measure_deadband 98 %, a1_checks 92 %). Regression: `scripts/a0e_selfcheck.sh` on `2b1c7d5` PASS (`runs/selfcheck/a0e/20261117T193720/selfcheck.log`; its re-captured manifests differed only in time and measured rates and were not kept). | Phase D: items h to k (real cars; motion needs a MOTION REQUEST and "go") |

## Open items

- A0 c: `.env` holds `HIVE_FLEET=laptop`; `HIVE_AGENT_LLM_BASE_URL`, `HIVE_AGENT_LLM_MODEL` and
  `HIVE_AGENT_LLM_API_KEY` are empty. Fill them, run `.venv/bin/python scripts/llm_probe.py`, and
  update the A0 row with the date and commit of the passing run.
- A0E e, isolation gate: closed 2026-11-17. A1 builds the forbidden strings of `test_guard_core.py` from
  fragments; `scripts/a0e_selfcheck.sh` on `2b1c7d5` ended `A0E SELF-CHECK: PASS` with `ISOLATION: PASS`
  (`runs/selfcheck/a0e/20261117T193720/selfcheck.log`).
- A1, for Phase D: items h to k on the real cars. `scripts/measure_deadband.py`'s desktop path (MOTION
  REQUEST, `go`, operator y/n, `robots/<id>.measured.yaml`) is tested with fakes only and has never met a car.
- A1, for Phase D: once a measured overlay carries `deadband.*`, the emulated deadband block of the same robot
  shadows it and `body.py lint` refuses (`validate_shadowing`: an emulated value may only fill an unknown key).
  Decide then whether the emulated block is removed or the deadband group is exempt.
- A1: item f rewrites the deadband block of `robots/<id>.emulated.yaml`; on another day only the date in its
  notes changes, so a self-check run leaves a diff to commit or drop.
- A1, your call: while a foreign `/cmd_vel` publisher stays and never publishes (a teleop node waiting for a key),
  the guard is silent by the phase rule "override suppresses output", so a car whose motion the override cut short
  keeps the guard's last command until the operator publishes or leaves (then the zeros go out, `ce6bc1e`). The
  alternative is one zero on entering override from a motion, which would change that rule.
- A1, latent (not reachable with the committed configs): the client's `_published_by` reads a skill's topic and
  ignores its `tool` field, and `navigate_to_place` is not among the base-bypass capabilities it refuses.
- A0E, for Phase D0: the known differences listed in `docs/EMULATED_INTERFACE.md` and every ASSUMED
  value in `robots/<id>.emulated.yaml`.
