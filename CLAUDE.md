# HIVE instance agent: repo map

One reusable agent core that embodies whatever robot it is given. Three instances (camera_01,
lidar_01, gripper_01) each control one RC car through that car's AgenticROS server. On the laptop
the cars are emulators; on the desktop they are the real cars.
Plan: `docs/FABLE_PROMPTS.md` (work only on the pasted phase). Status: `docs/PROGRESS.md`.
Choices: `DECISIONS.md`. Flaky results: `KNOWN_FLAKES.md`.

## Start of every session

1. `scripts/machine_check.sh` prints the active profile and checks the machine. FAIL = stop.
2. `scripts/bootstrap_ws.sh --verify-only` checks the workspace layout and the pins.

## Paths (same on both machines; Linux filesystem only, never /mnt/c, never OneDrive)

| Name | Path | Pin |
|---|---|---|
| AGENT | `~/hive_ws/src/agent` | this repo |
| HIVE | `~/hive_ws/src/hive` | branch `exec` @ `ec1df83` (detached) |
| SYNAPSE | `~/hive_ws/ext/synapse` | AgenticROS (Corebrum Synapse) @ `6f7b7840e2b3345f66412a0fb800f294cb94667c` |

colcon output is `~/hive_ws/{build,install,log}`. The patched `@corebrum/core` is `~/.hive-bridge/core`.
Pins and paths are defined once, in `scripts/pins.sh`.

## Profiles

`HIVE_FLEET=laptop|desktop`, read from the environment, else from `.env`. It is never guessed.

| | laptop | desktop |
|---|---|---|
| Machine | Windows laptop, WSL2 Ubuntu 24.04 | native Ubuntu 24.04 |
| Cars | emulators on 127.0.0.1 (`hive_car_emulator`) | real cars |
| Fleet file | `fleet.laptop.yaml` | `fleet.desktop.yaml` (placeholders until filled) |
| Arena | `arena/arena.laptop.yaml` | `arena/arena.desktop.yaml` |
| Evidence | emulated | declared / observed / measured; emulated is refused |

`source scripts/fleet_env.sh <robot_id>` sets `ROS_DOMAIN_ID`, `ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST`
and, on desktop only, `ROS_STATIC_PEERS`. It refuses a robot that is still a placeholder.

## What lives where

| Path | Owns |
|---|---|
| `hive_agent/` | ament_python. The agent core. No car ids, no emulator imports, ever. |
| `hive_car_stack/` | ament_python. Per-car nodes that run on the agent machine, and launch files. |
| `hive_car_emulator/` | ament_python. The laptop's stand-in cars (A0E). Never imported by `hive_agent`. |
| `agenticros/` | Build script, generated per-car configs, local skill package. (empty until its phase) |
| `robots/` | One YAML per robot body: car facts with their evidence class; `<id>.measured.yaml` and `<id>.emulated.yaml` overlays. |
| `arena/` | `arena.<profile>.yaml`. The laptop arena exists only inside the emulator. |
| `knowledge/` | `cache/` holds read-only clones of the car repos (gitignored, never built: `COLCON_IGNORE`). `emulated/<id>.json` and `observed/<id>.json` are interface manifests; an emulated one is never filed under `observed/`. |
| `fleet.<profile>.yaml` | Robot ids, IPs, domain ids, rosbridge ports. Both files must agree on ids/domains/ports. Read them only through `scripts/fleet.py` (`robot_env`) or `fleet_env.sh`: a placeholder's numbers look real. |
| `scripts/` | Gates and tools, listed below. Tests in `scripts/tests/`. |
| `runs/` | Local run output and evidence. Gitignored. |
| `docs/` | The plan and the progress table. |

Scripts:

| Script | Does |
|---|---|
| `machine_check.sh` | Machine gate: OS, ROS, toolchain, repo location, profile, WSL memory cap. |
| `bootstrap_ws.sh` | Clones hive and synapse if missing, verifies pins. Never moves an existing checkout. |
| `build_ws.sh [all\|hive\|agent]` | colcon build into `~/hive_ws` with explicit base paths. |
| `hive_baseline.sh` | Hive-side gate: fake fleet + rosbridge :9090, `check.mjs` 8/8 on patched core, fleet stopped. |
| `fleet.py` | `profile`, `lint`, `env <robot_id>`: fleet file validator and resolver. |
| `fleet_env.sh` | Shell wrapper around `fleet.py env`. |
| `llm_probe.py` | Lists models, makes one JSON-schema-constrained call with the model from `.env`. |
| `pins.sh` | Pinned commits and paths, sourced by the others. |
| `ros_local_env.sh` | Sourced: Jazzy + CycloneDDS + LOCALHOST discovery for everything that talks to an emulated car. |
| `body.py`, `arena.py` | `lint` and resolvers for `robots/` and `arena/`. |
| `emulator_config.py` | Builds the one JSON config the emulator runs from (fleet + robots + arena, laptop files). |
| `emulators_up.sh`, `emulators_down.sh` | Start / stop the emulated cars: the world process and one rosbridge per car (9091-9093). State in `runs/emulators/`. |
| `emu_ctl.py` | Emulator control channel from the shell (domain 99): truth, reset, obstacles, blocks, faults. Test scripts only, never agents. |
| `graph_probe.py <domain>` | Topics of one ROS domain from a node of its own (no ros2 daemon). |
| `rosbridge_probe.py` | Every robot of the active fleet through its rosbridge: topics, scan rate, one camera frame. |
| `interface_manifest.py` | `capture <robot_id>` writes `knowledge/<evidence>/<robot_id>.json`; `diff a b` compares two. |
| `a0e_quirks.py` | Quirk demonstrations with truth traces and judges: hold, deadband, link_drop, gripper. |
| `check_isolation.sh` | Gate: agent code cannot reach the emulator or its control channel; no car id literal in core, emulator package or scripts. |
| `a0e_selfcheck.sh` | The A0E laptop gate, every item first on a deliberately bad case. Starts and stops the emulators itself. |

Tests: `.venv/bin/python -m pytest` from the repo root (source ROS first if a test needs rclpy).

## Frozen contracts (owned by HIVE; match exactly, never edit from here)

- `$HIVE/ros/hive_interfaces/action/ExecuteSkill.action`
- `$HIVE/ros/hive_interfaces/srv/FleetControl.srv`
- `hive.task-envelope.v1` (`$HIVE/backend/hive_exec/contracts.py`)
- every result and observation key in `$HIVE/backend/hive_exec/sim/fake_world.py`

Read before working, not from memory: the files above, `fake_fleet.py` (the server our agents
replace), `executive.py`, `bridge/server.mjs`, `docs/delivery-b-agenticros.md`,
`$SYNAPSE/docs/{missions,robot-profile,skills,mapping}.md`, `$SYNAPSE/packages/synapse-claude-code/src/tools.ts`.

## Ports and domains

| Port | What | | Domain | What |
|---|---|---|---|---|
| 8787 | manual backend | | 77 | Hive (LOCALHOST discovery) |
| 8788 | Executive | | 99 | emulator control: test scripts only |
| 8790 | AgenticROS bridge | | 91 | camera_01 (provisional) |
| 9090 | rosbridge, Hive domain | | 92 | lidar_01 (provisional) |
| 9091-9093 | rosbridge per car, same on both machines | | 93 | gripper_01 (provisional) |
| 9094 | sim robot | | | |

## Rules for every phase (short form; full text in docs/FABLE_PROMPTS.md)

1. Gates are evidence: paste raw output at SELF-CHECK, record date/commit/profile in `docs/PROGRESS.md`.
2. Falsification first: every validator, lint or gate rejects a deliberately bad case before it approves a real one.
3. Frozen contracts above are matched exactly and never edited.
4. Nothing is installed on, flashed to, or changed on the real cars. Car repos are parsed, never built or run.
5. One writer of ours per car `/cmd_vel`: the cmd guard (A1).
6. The LLM picks among options our code generated and validated. Success = a verifier passed.
7. No car-specific code in the core: `git grep -nE "camera_01|lidar_01|gripper_01" -- hive_agent/hive_agent` stays empty.
8. Unknown never satisfies a precondition and never defaults to a number. Evidence classes stay distinct.
9. Real-car motion: print `MOTION REQUEST: <car> <what> <max speed> <max duration>` and wait for "go".
10. Never run `hive_fake_robots` while agents run.
11. One line in `DECISIONS.md` per non-obvious choice. Fix commits separate from chore commits. Never label
    emulated, sim, fake, mock or Baseline output as hardware or as an LLM.
12. Code changes happen on the laptop. A desktop fix needs an emulator regression test in the same commit.
13. Secrets only in `.env`. Never print keys.

## Machine notes

- Scripts set their own ROS environment. On the laptop, interactive shells get `ROS_DOMAIN_ID=42`,
  CycloneDDS and another workspace from `~/.bashrc`; do not rely on an interactive shell's environment.
- Jazzy `ros2 action list` has no `--no-daemon`. An empty list is evidence only after the same command
  showed the servers (positive control). Direct view: `ros2 topic list --no-daemon --include-hidden-topics`.
- Laptop only (WSL2 mirrored networking): a connect to a closed localhost port is dropped, not refused.
  So `ros2 action list` / `ros2 daemon status|stop` hang ~145 s when no daemon runs in that domain: run
  `ros2 daemon start` first and wrap ros2 CLI calls in `timeout`. Our own clients (rosbridge 9090-9094,
  bridge 8790) must set an explicit connect timeout; "connection refused" cannot be relied on here.
- `check.mjs` exits 0 even when checks fail. Read its count or JSON, not its exit status.
- `build-core.sh` prints one tsc error (TS2307, `node-datachannel`). Expected; documented by HIVE.
- From Windows, run WSL commands as script files. Inline `wsl -- bash -c '...$VAR...'` expands twice.
- Node comes from nvm on the laptop; scripts source `~/.nvm/nvm.sh` when `node` is not on PATH.
