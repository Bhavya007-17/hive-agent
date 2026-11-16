# Progress

One row per phase. A gate cell holds the date, the commit the self-check ran on, the profile and the
result of each self-check item. Raw output is kept under `runs/selfcheck/` on the machine that ran it.
A phase is closed only when every item of its gate passed.

| Phase | LAPTOP gate (date, commit) | DESKTOP gate (date, commit) |
|---|---|---|
| A0 laptop ready | 2026-11-14, `4925016`, profile laptop. **OPEN: item c not passed.** a) machine check PASS. b) Hive-side baseline PASS: `check.mjs` 8/8 on core patch v1 against the fake fleet, then no execute_skill servers in domain 77. c) LLM probe FAIL: no endpoint, model or key in `.env` yet. d) tree, CLAUDE.md, this file: done. | none in this phase (Phase D0 checks the desktop machine and the cars) |
| A0E car emulators | 2026-11-16, `4bf9a52`, profile laptop, emulated cars on CycloneDDS. **Items a to e of the plan PASS; one note on e, see Open items.** Run: `scripts/a0e_selfcheck.sh`, every gate first on a deliberately bad case; raw output `runs/selfcheck/a0e/20261116T125518/selfcheck.log`. a) PASS: spike (three contexts in one domain fail, the fleet's domains pass); with the emulator up each car's own topics are visible in its own domain only and `/emu/*` only in domain 99. b) PASS: rosbridge probe on 9091-9093 (fails with nothing running and with a `scan_stale` fault): topic lists with types, `/scan` 7.5 Hz through the websocket (38 messages in 5 s), 360 ranges, frame `laser`; one 640x480 `rgb8` camera frame saved. c) PASS with truth traces: one `{linear.x: 0.3}` drives 0.90 m until the stop; `{linear.x: 0.05}` is PWM 25 and moves 0.00 mm; during a `link_drop` a zero Twist is not counted and the car drives on. d) PASS: closed jaws carry the block 0.47 m, open jaws leave it. e) `git grep -n hive_car_emulator -- hive_agent/` is empty: PASS. Manifests: `knowledge/emulated/<robot_id>.json` for the three cars. Tests: 1212 passed, 97 % line coverage of `hive_car_emulator` and `scripts`. | none in this phase (Phase D0 diffs `knowledge/emulated` against the real cars) |

## Open items

- A0 c: `.env` holds `HIVE_FLEET=laptop`; `HIVE_AGENT_LLM_BASE_URL`, `HIVE_AGENT_LLM_MODEL` and
  `HIVE_AGENT_LLM_API_KEY` are empty. Fill them, run `.venv/bin/python scripts/llm_probe.py`, and
  update the A0 row with the date and commit of the passing run.
- A0E e, isolation gate: `scripts/check_isolation.sh` (stricter than the plan's check, it also judges
  untracked files) passes on a clean clone of `4bf9a52` and FAILS on the live work tree at rule 3.
  The one matching line is not A0E's: `hive_car_stack/test/test_guard_core.py:935`, an untracked file
  of the A1 work in progress, spells control-channel names (`/emu/`, `EmulatorControl`, `emu_ctl`) in a
  list of forbidden strings. Because of it `scripts/a0e_selfcheck.sh` ended with
  `A0E SELF-CHECK: FAIL (items: e )` on 2026-11-16. A1 has to build those strings without spelling
  them, or drop them from that list; then rerun `scripts/a0e_selfcheck.sh`.
- A0E, for Phase D0: the known differences listed in `docs/EMULATED_INTERFACE.md` and every ASSUMED
  value in `robots/<id>.emulated.yaml`.
