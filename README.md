# hive-agent

The HIVE instance agent: one reusable agent core that embodies whatever robot it is given. Three
instances (camera_01, lidar_01, gripper_01) each control one RC car through that car's AgenticROS
server, as the fleet behind the HIVE Executive. On the laptop profile the cars are emulators; on the
desktop profile they are the real cars.

## Getting it on a machine

Clone **hive-system**, which brings this repo in as its submodule `src/agent` next to Hive, Synapse
and the rosbridge it builds; do not clone this repo on its own into a workspace. hive-system owns the
workspace, the rosbridge fix and the whole-system bring-up.

## Where to read next

- `CLAUDE.md`: the repo map, profiles, scripts, ports and domains, and the rules of every phase.
- `docs/PROGRESS.md`: the gate of each phase (laptop and desktop) and the open items.
- `DECISIONS.md`: one line per non-obvious choice. `KNOWN_FLAKES.md`: known flaky results.
