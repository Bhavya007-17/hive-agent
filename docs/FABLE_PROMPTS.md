# FABLE_PROMPTS — the phase plan

This file holds the plan as it was pasted into the build sessions, verbatim. It is INCOMPLETE: only
the preamble and the first phase have been pasted so far. Later phases are appended here, unchanged,
when they are pasted. Nothing in this file is written from memory, and no phase is invented.

Phase ids: the pasted text of the first phase carries no id. It is filed as "A0" because the
preamble and the phase refer to A0E (emulators), A1 (cmd guard) and D0 (desktop check). That label
is inferred, not pasted.

---

## Preamble (every phase)

```text
You are building the HIVE instance agent: one reusable agent core that embodies whatever robot it is given.
Three instances — camera_01, lidar_01, gripper_01 — each control one RC car through that car's AgenticROS
server. On the laptop the "cars" are emulators (A0E); on the desktop they are the real cars. The plan is
docs/FABLE_PROMPTS.md. Work ONLY on the phase I paste.

MACHINE + PROFILE: HIVE_FLEET=laptop (Windows laptop, WSL2 Ubuntu 24.04, emulated cars) or HIVE_FLEET=desktop
(native Ubuntu 24.04, real cars). The profile selects fleet.<profile>.yaml, arena/arena.<profile>.yaml and the
body evidence overlay. Print the active profile at the start of every session.

PATHS (set in CLAUDE.md): AGENT = ~/hive_ws/src/agent (this repo); HIVE = ~/hive_ws/src/hive (branch exec @
ec1df83); SYNAPSE = ~/hive_ws/ext/synapse (AgenticROS @ 6f7b7840e2b3345f66412a0fb800f294cb94667c). On WSL these
live in the Linux filesystem — never /mnt/c, never OneDrive.

SOURCES OF TRUTH (read them; don't work from memory):
- $HIVE/ros/hive_interfaces (ExecuteSkill.action, FleetControl.srv)
- $HIVE/ros/hive_fake_robots/hive_fake_robots/fake_fleet.py (the server our agents replace)
- $HIVE/backend/hive_exec/sim/fake_world.py (exact result + observation shapes, rejection codes)
- $HIVE/backend/hive_exec/contracts.py, executive.py, bridge/server.mjs, docs/delivery-b-agenticros.md
- $SYNAPSE/docs/{missions,robot-profile,skills,mapping}.md, $SYNAPSE/packages/synapse-claude-code/src/tools.ts
- car repos under knowledge/cache/ (read-only)

RULES FOR EVERY PHASE:
1. Gates are evidence. At SELF-CHECK, stop and paste raw command output. "Should work" = failed phase.
   Every SELF-CHECK has a LAPTOP part and a DESKTOP part: run only the part for the active profile, and
   record the result in docs/PROGRESS.md (date, commit, profile).
2. Falsification first: every validator, lint or gate you write is shown REJECTING a deliberately bad case
   before it approves a real one. Never write a gate after the artifact it judges.
3. Frozen: ExecuteSkill.action, FleetControl.srv, hive.task-envelope.v1, and every result/observation key in
   fake_world.py. Match them exactly. Never edit them from this repo.
4. Nothing is installed on, flashed to, or changed on the real cars. Car repos are parsed, never built or run.
5. One writer of ours to each car's /cmd_vel: the cmd guard (A1). Nothing else of ours publishes /cmd_vel.
6. The LLM picks among options our code generated and validated. It never publishes a command, never
   invents a topic, limit, skill or object, and never declares success. Success = a verifier passed.
7. No car-specific code in the core: `git grep -nE "camera_01|lidar_01|gripper_01" -- hive_agent/hive_agent`
   stays empty, and nothing in hive_agent imports the emulator. Agents only ever see car topics. Car facts
   live in robots/*.yaml, fleet.*.yaml, arena/*.yaml.
8. Unknown never satisfies a precondition and never defaults to a number. Evidence classes stay distinct:
   declared (in source, file:line), observed (live graph of a real car), measured (commissioning on a real
   car), inferred (labelled), emulated (laptop emulator values — refused when HIVE_FLEET=desktop).
9. MOTION: before any command that can move a REAL car, print
   `MOTION REQUEST: <car> <what> <max speed> <max duration>` and wait for my "go". Emulated and sim robots
   are exempt.
10. Never run hive_fake_robots while agents run (duplicate /<id>/execute_skill servers).
11. One line in DECISIONS.md per non-obvious choice; flaky results go in KNOWN_FLAKES.md. Fix commits
    separate from chore commits. Never label emulated, sim, fake, mock or Baseline output as hardware or as
    an LLM. Emulator truth (true poses, world state) is for test scripts only, never for agents.
12. Code changes happen on the laptop. On the desktop, a code fix is allowed only with a matching emulator
    regression test in the same commit, pushed before the session ends. Never leave the desktop with
    uncommitted changes.
13. Secrets only in .env (gitignored). Never print keys.

ENV: Ubuntu 24.04, ROS 2 Jazzy, Python 3.12 (.venv with --system-site-packages so rclpy is visible),
Node >= 20 + pnpm, LF line endings everywhere. Hive domain 77, LOCALHOST discovery. Ports: 8787 manual backend,
8788 Executive, 8790 AgenticROS bridge, 9090 rosbridge (Hive domain), 9091-9093 rosbridge per car (same on both
machines), 9094 sim robot. Emulator control: domain 99, test scripts only.
```

---

## Phase A0 — laptop ready (id inferred, see top)

```text
TASK: Make the laptop ready: workspace, repo skeleton, fleet profiles, the Hive-side baseline and the LLM
probe. No cars and no agent logic in this phase.

CONTEXT YOU MUST LOAD FIRST: the "Executive" section of $HIVE/README.md; $HIVE/docs/delivery-b-agenticros.md
"Run it"; $HIVE/ros/run_fake_fleet.sh. Summarize what you found before running anything.

METHOD — in order; verify each item before the next:
1. MACHINE CHECK: lsb_release -a; uname -r (WSL shows "microsoft"); ROS_DISTRO; node/pnpm/python versions;
   nproc; RAM; GPU (nvidia-smi or "none"); `pwd -P`.
   Required: Ubuntu 24.04 + Jazzy, and the repo under the Linux filesystem (not /mnt/*).
   If WSL: print the [wsl2] memory setting from the Windows-side .wslconfig, and warn if none is set.
   Anything else -> STOP and tell me.
2. WORKSPACE, identical layout on laptop and desktop:
     ~/hive_ws/src/agent    this repo
     ~/hive_ws/src/hive     hive repo at exec ec1df83
     ~/hive_ws/ext/synapse  AgenticROS at 6f7b784 (outside src, so colcon ignores it)
   Repo skeleton:
     hive_agent/          ament_python package — the agent core (empty modules + test/)
     hive_car_stack/      ament_python package — per-car nodes on the agent machine + launch files
     hive_car_emulator/   ament_python package — the laptop's stand-in cars (A0E)
     agenticros/          build script, generated per-car configs, local skill package
     robots/  arena/  knowledge/  scripts/  runs/ (gitignored)
     fleet.laptop.yaml  fleet.desktop.yaml  .gitattributes (eol=lf)  .env.example
     docs/FABLE_PROMPTS.md  docs/PROGRESS.md  CLAUDE.md  DECISIONS.md  KNOWN_FLAKES.md
   CLAUDE.md = a hand-written repo map: packages and what each owns, frozen contracts, ports/domains, the
   HIVE/SYNAPSE paths, the two profiles, the preamble rules. Under 150 lines; update it every phase.
   docs/PROGRESS.md = one row per phase: LAPTOP gate (date, commit) | DESKTOP gate (date, commit).
3. FLEET PROFILES: both files list camera_01, lidar_01, gripper_01 with the same robot ids, domain ids and
   rosbridge ports (9091-9093).
     fleet.laptop.yaml   ip 127.0.0.1, emulated: true
     fleet.desktop.yaml  real IPs/domains (placeholders until I fill them), emulated: false
   scripts/fleet_env.sh <robot_id> exports ROS_DOMAIN_ID, ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST and — on the
   desktop profile only — ROS_STATIC_PEERS.
4. HIVE-SIDE BASELINE: follow delivery-b-agenticros.md "Run it" here:
     build hive_interfaces + hive_fake_robots into ~/hive_ws
     HIVE_CORE_PATCH=1 bash bridge/scripts/build-core.sh
     start the fake fleet (+ rosbridge :9090, domain 77)
     node bridge/check.mjs
   Then stop the fake fleet. It never runs next to agents.
5. LLM PROBE: .env holds HIVE_AGENT_LLM_BASE_URL, HIVE_AGENT_LLM_MODEL, HIVE_AGENT_LLM_API_KEY.
   scripts/llm_probe.py: list models, make one JSON-schema-constrained call, print model id + latency + parsed
   JSON. Use the model in .env; never pick a model name from memory.

SELF-CHECK — LAPTOP (paste output):
a. Machine check block.
b. check.mjs 8/8 (patch v1, fake fleet), then `ros2 action list` in domain 77 showing no execute_skill servers.
c. llm_probe.py output.
d. `tree -L 2`, the first 40 lines of CLAUDE.md, docs/PROGRESS.md.
SELF-CHECK — DESKTOP: none here; Phase D0 checks the desktop machine and the cars.

NEVER: put the workspace under /mnt/c or OneDrive; leave the fake fleet running; commit .env.
```
