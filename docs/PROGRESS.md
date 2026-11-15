# Progress

One row per phase. A gate cell holds the date, the commit the self-check ran on, the profile and the
result of each self-check item. Raw output is kept under `runs/selfcheck/` on the machine that ran it.
A phase is closed only when every item of its gate passed.

| Phase | LAPTOP gate (date, commit) | DESKTOP gate (date, commit) |
|---|---|---|
| A0 laptop ready | 2026-11-14, `4925016`, profile laptop. **OPEN: item c not passed.** a) machine check PASS. b) Hive-side baseline PASS: `check.mjs` 8/8 on core patch v1 against the fake fleet, then no execute_skill servers in domain 77. c) LLM probe FAIL: no endpoint, model or key in `.env` yet. d) tree, CLAUDE.md, this file: done. | none in this phase (Phase D0 checks the desktop machine and the cars) |
| A0E car emulators | **OPEN: in progress.** a) spike PASS 2026-11-14, `5d44dcd`, profile laptop, on CycloneDDS (see KNOWN_FLAKES.md): the all-in-one-domain case fails, the fleet's domains pass. b) to e) not run yet. | none in this phase (Phase D0 diffs `knowledge/emulated` against the real cars) |

## Open items

- A0 c: `.env` holds `HIVE_FLEET=laptop`; `HIVE_AGENT_LLM_BASE_URL`, `HIVE_AGENT_LLM_MODEL` and
  `HIVE_AGENT_LLM_API_KEY` are empty. Fill them, run `.venv/bin/python scripts/llm_probe.py`, and
  update the A0 row with the date and commit of the passing run.
