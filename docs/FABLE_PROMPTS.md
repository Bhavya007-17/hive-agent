# FABLE_PROMPTS — the phase plan

This file holds the plan as it was pasted into the build sessions, verbatim. It is INCOMPLETE: only
the preamble (v1, v1.2 and v2.0) and the phases below (A0, A0E, A1, A2, A3, A4, A5, A6, A7, A9, A10, A11, A13, B0) have been pasted so far. Later phases are appended here,
unchanged, when they are pasted. Nothing in this file is written from memory, and no phase is invented.

Phase ids: the pasted phase texts carry no id. The first is filed as "A0" because the preamble and
the phase refer to A0E (emulators), A1 (cmd guard) and D0 (desktop check); the second is filed as
"A0E" because the preamble names the emulators "(A0E)"; the third is filed as "A1" because the preamble
names the cmd guard "(A1)" and that phase builds it; the fourth is filed as "A2" because Phase A1 says the
car params come "from the body file in A2" and that phase builds the body schema; the fifth is filed as "A3"
because it says its search "becomes a read-only LLM context tool in A4" and it follows A2; the sixth is filed as
"A4" because it builds that LLM context. The seventh is filed as "A5" because it follows A4 and names no id of its own. The eighth is filed as "A6" because the A1 guard input /hive/cmd_vel_nav reads "(Nav2, from A6)" and it follows A5. The ninth is filed as "A7" because it follows A6 and says "the Executive learns this kind in A8". Those labels are inferred, not pasted.

Missing from this file: Phase A0E tells the reader to load "Facts already established" in
docs/FABLE_PROMPTS.md. That section has never been pasted. The facts A0E needed were read from the
sources instead and are written down, with file:line, in docs/EMULATED_INTERFACE.md.
Phase A2 tells the reader to load 'the "Body file" reference at the end of docs/FABLE_PROMPTS.md'. That
reference has never been pasted either. The body schema of A2 was designed from the phase text itself and
the A0E/A1 body facts (scripts/body.py), and its choices are in DECISIONS.md.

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

---

## Phase A0E — car emulators (id inferred, see top)

```text
TASK: Build hive_car_emulator: stand-ins for the three RC cars that reproduce each car's ROS interface and its
known quirks, in the same per-car ROS domains, so every later phase can be built and gated on this laptop.
An agent must not be able to tell an emulated car from a real one by its topics.

CONTEXT YOU MUST LOAD FIRST: lid-bot-ws at 87ba556 (motor_commands.py: cmd_vel -> wheel PWM; motor_logic.ino:
holds the last command); "Facts already established" in docs/FABLE_PROMPTS.md (topics, types, gripper Bool,
camera preset); fleet.laptop.yaml; arena/arena.laptop.yaml. Write out the interface you will emulate for each
car before coding.

METHOD:
1. ONE WORLD, THREE CARS: one process (hive_car_emulator/world.py) holds the arena (boundary, walls,
   obstacles, colored blocks) and three car bodies. Each car's ROS interface lives in ITS OWN domain from
   fleet.laptop.yaml (LOCALHOST discovery): one rclpy Context per domain, one executor thread per context.
   Prove it first with a 30-line spike: each topic visible only in its own domain. If that fails, fall back
   to one process per car sharing world state over a local socket, and log the choice in DECISIONS.md.
2. DRIVE (all three cars): subscribe to cmd_vel (Twist) and copy motor_commands exactly — wheel speeds from
   wheel_base; PWM = min(int(|v_wheel| / 0.5 * 255), 255); a direction bit.
     - A wheel below pwm_start does not turn.
     - The car HOLDS the last command until a new one arrives, like the ESP.
     - No odom, no encoder topics.
     - Bodies collide with walls and obstacles: they stop, no tunnelling.
   Wheel params come from the body file plus any robots/<id>.measured.yaml. Anything still unknown
   (pwm_start, footprint, a small left/right asymmetry) comes from robots/<id>.emulated.yaml, labelled ASSUMED.
3. LIDAR CAR: /scan sensor_msgs/LaserScan, frame laser, ~7 Hz, 360 beams, 0.15-12 m, 1-2 cm noise, a few
   dropouts. Raycast against walls, obstacles, blocks and the other cars. Also publish /ros_data and
   /esp_data strings like the real bridge.
4. CAMERA CAR: the camera topic and type from fleet.laptop.yaml (default /camera/raw sensor_msgs/Image, the
   Hive preset), 640x480 at ~5 Hz. Render it with a pinhole model from the car's pose: floor, walls, blocks,
   cars (filled polygons, mild noise). It exists to exercise the HSV + ROI pipeline, not to claim realism.
5. GRIPPER CAR: subscribe to /gripper_open (std_msgs/Bool, true = open). Closing with a block inside the jaw
   region attaches the block (it moves with the car); opening releases it. Publish no gripper feedback topic —
   the real car has none.
6. CONTROL CHANNEL, for test scripts only (domain 99, never reachable by agents): add/remove an obstacle,
   place/remove a block, reset the world, truth (true poses, attachments), and faults:
     scan_stale <s>          the lidar stops publishing
     camera_blackout <s>     the camera publishes black frames
     link_drop <car> <s>     incoming commands are ignored and the car keeps its last command (the real failure)
     manual_publisher <car>  a second /cmd_vel publisher appears, like the Hive app connecting
7. LAUNCH: scripts/emulators_up.sh starts the world + the per-car rosbridges (9091-9093, as on the desktop).
8. INTERFACE MANIFEST: knowledge/emulated/<robot_id>.json — the emulator's topics, types, frame ids and rates,
   in the same format Phase D0 writes to knowledge/observed/<robot_id>.json, so the two can be diffed.

SELF-CHECK — LAPTOP (paste output):
a. Spike: three contexts in three domains; each emulated car's topics visible only in its own domain.
b. Per car, through its rosbridge: topic list with types; /scan hz; one camera frame saved (camera car).
c. Quirks, shown with truth traces:
     one cmd_vel {linear.x: 0.3} keeps the LiDAR car moving until a stop arrives
     {linear.x: 0.05} -> no motion (below pwm_start)
     link_drop -> commands ignored, the car keeps moving
d. Gripper: close near a block -> the block moves with the car; open -> it stays.
e. `git grep -n hive_car_emulator -- hive_agent/` is empty.
SELF-CHECK — DESKTOP: none here; Phase D0 diffs knowledge/emulated against the real cars.

NEVER: let agents reach truth or the control domain; publish odometry the real car doesn't have; tune a quirk
away to make an agent test pass; label emulated results as hardware.
```

---

## Phase A1 — AgenticROS and the cmd guard (id inferred, see top)

```text
TASK: Stand up AgenticROS as the per-car execution layer, and put a cmd guard in front of every car's
/cmd_vel. From A2 on, the agent touches cars only through these two.

CONTEXT YOU MUST LOAD FIRST: $SYNAPSE/packages/synapse-claude-code/README.md (config via SYNAPSE_CONFIG_PATH);
$SYNAPSE/packages/synapse-claude-code/src/tools.ts (exact tool input schemas);
$SYNAPSE/packages/core/src/config.ts (transport.mode rosbridge, robots[].profile/safety/transport);
$SYNAPSE/docs/robot-profile.md (frozen features + binding keys); $SYNAPSE/docs/skills.md (skillPaths,
synapse.capabilities[], external_ros_node, interruptible, requires);
$HIVE/bridge/patches/corebrum-core-rosbridge-actions.v1.patch and $HIVE/bridge/scripts/build-core.sh;
knowledge/emulated/*.json (laptop) or knowledge/observed/*.json (desktop). Quote the input schemas of
ros2_publish, ros2_subscribe_once, ros2_camera_snapshot, ros2_estop, run_mission, mission_cancel before writing
code.

METHOD:
1. BUILD: agenticros/build.sh builds $SYNAPSE at 6f7b784 with patch v1 applied to packages/core, then
   `pnpm --filter @corebrum/core build && pnpm --filter @corebrum/claude-code build`, using versions pinned by
   pnpm-lock.yaml. If the optional rclnodejs fails, build without it (we use rosbridge) and log that in
   DECISIONS.md. The patch matters here too: without it, cancelling a goal through this server misses the goal.
2. CMD GUARD hive_car_stack/cmd_guard.py — one per car, in that car's domain, the only publisher of ours on
   the car's /cmd_vel. Inputs:
     /hive/cmd_vel_timed  std_msgs/String JSON {v, w, duration_s, seq}  bounded move, then zero; duration <= 3 s
     /hive/cmd_vel_nav    geometry_msgs/Twist stream (Nav2, from A6)    deadman 0.4 s
     /hive/cmd_vel_in     geometry_msgs/Twist (the AgenticROS cmd_vel binding)
                          zero = stop + latch 1 s (estop and AgenticROS's zero-on-transport-loss land here)
                          nonzero = a 0.4 s pulse unless refreshed
   Output: /cmd_vel at 10 Hz while active; when going idle, publish zero x3, then stay silent.
   Applies:
     - body speed caps (a params yaml now; the active profile's body overlay from A2)
     - a per-wheel deadband floor: convert v,w to wheel speeds with wheel_base, lift each nonzero wheel to the
       start speed, convert back
   Precedence when inputs conflict: estop latch > timed > direct > nav.
   Manual override: when count_publishers('/cmd_vel') > 1, publish nothing; mode = override.
   /hive/guard_state std_msgs/String JSON at 2 Hz:
     {mode: idle|timed|nav|direct|estop|override, last, foreign_pubs, ts}
   Build it as a pure-function core (caps, deadband, arbitration, deadman) with unit tests, plus a thin rclpy
   wrapper.
3. PER-CAR AGENTICROS CONFIG agenticros/configs/<robot_id>.json, GENERATED by scripts/gen_agenticros_config.py
   from fleet.<profile>.yaml + params (from the body file in A2). Each config:
     transport  rosbridge -> that car's port
     robots[]   one entry {id: <robot_id>, kind,
                  profile: {schema: synapse.profile.v1, features (frozen vocabulary),
                            bindings: {cmd_vel: /hive/cmd_vel_in, lidar: /scan, camera.rgb: <camera topic>}},
                  safety caps}
     robot.cameraTopic  the same camera topic (ros2_camera_snapshot reads it)
     skillPaths -> agenticros/skills
   Never hand-edit; CI regenerates and fails on any diff.
4. LOCAL SKILL PACKAGE agenticros/skills/hive-rc/package.json, synapse.capabilities[]:
     timed_move  external_ros_node topic /hive/cmd_vel_timed  std_msgs/msg/String  requires [base]
     gripper_set external_ros_node topic /gripper_open        std_msgs/msg/Bool    requires [gripper]
   Confirm with ros2_list_capabilities that each car advertises only what its profile allows (the lidar car
   has no gripper_set).
5. PYTHON CLIENT hive_agent/hive_agent/act/agenticros.py: spawns one MCP stdio server per car (env
   SYNAPSE_CONFIG_PATH) and keeps an `mcp` ClientSession open. Typed async methods: capabilities(), topics(),
   read(topic, type, timeout_ms), snapshot(), publish(topic, type, msg), estop(), service(...),
   mission(steps) -> (mission_id, result), cancel(mission_id).
   Every call has a timeout and writes one JSONL log line {ts, robot_id, tool, args_digest, ms, ok, error}.
   Errors map to SERVICE_UNAVAILABLE or COMMAND_EXPIRED.
   Publish allowlist per instance: /hive/cmd_vel_timed, /hive/cmd_vel_in, /gripper_open. Any other topic
   raises before reaching MCP.
6. DEADBAND COMMISSIONING scripts/measure_deadband.py <robot_id>: timed moves v = 0.05 -> 0.30 m/s (w = 0),
   then w = 0.3 -> 2.0 rad/s (v = 0), 1 s each.
     LAPTOP:  answers come from emulator truth; results go to robots/<id>.emulated.yaml (class emulated).
     DESKTOP: MOTION REQUEST first; I answer y/n for "wheels turned"; results go to
              robots/<id>.measured.yaml (class measured) with date and method.

SELF-CHECK — LAPTOP (paste output):
a. Guard unit tests: cap clamp; per-wheel floor (shown failing with the floor disabled first); deadman ->
   zero; estop latch; override suppresses output; precedence.
b. Per emulated car, via the Python client: profile-filtered capabilities, one read of each sensor topic, a
   camera frame saved (camera car), gripper open then close (truth shows the jaw state).
c. LiDAR car: timed_move v=0.15 for 0.5 s -> guard_state trace timed -> idle. Truth shows it moved (the floor
   lifted a sub-PWM command) and stopped (the guard's zero beat the held command).
d. Kill the MCP server while a direct command is refreshing -> guard publishes zero within 0.5 s; truth:
   stopped.
e. manual_publisher fault -> mode=override; fault cleared -> idle.
f. Emulated floors written to robots/*.emulated.yaml.
g. Config regeneration: no diff.
SELF-CHECK — DESKTOP (Phase D):
h. Per real car: capabilities, sensor reads, a real snapshot, gripper open/close (I confirm by eye).
i. LiDAR car nudge (MOTION REQUEST): guard_state trace; I confirm it moved and stopped.
j. Connect the LiDAR car in the Hive app -> mode=override; disconnect -> idle.
k. Measured floors for all three cars in robots/*.measured.yaml.

NEVER: publish /cmd_vel from anything but the guard; hand-edit generated configs; let the client publish
outside the allowlist; build without patch v1; write emulated values into a measured file.
```

---

## Phase A2 — core skeleton (id inferred, see top)

```text
TASK: Build the core's skeleton: the body-file schema and loader, the ExecuteSkill server, the fleet
supervisor and run-state handling — with only a conformance skill. No real skills yet.

CONTEXT YOU MUST LOAD FIRST: fake_fleet.py (every acceptance rule: stale_run, wrong_robot, duplicate_attempt,
robot_busy, precheck; "accepted" feedback first; cancel before the commit point -> canceled with
{"effect_committed": false}; succeed/abort mapping); bridge/server.mjs (ROS status cross-check 4/5/6;
rejection reason fetched via fleet_control "rejection"); executive.py refresh_status (float(battery_pct),
health, available); contracts.py TaskEnvelope + Observation; the "Body file" reference at the end of
docs/FABLE_PROMPTS.md. List every fake_fleet rule you will reproduce before coding.

METHOD:
1. BODY SCHEMA hive.body.v1 — strict pydantic in hive_agent/body/schema.py.
   Field groups: identity, morphology (wheeled_ground|tracked_ground|multirotor|fixed_manipulator|
   mobile_manipulator), body, sensors[], actuators[], primitives[], skills{name:{requires[]}}, localization,
   frames, safety, places, agenticros.
   Every physical value is {value, evidence: {class: declared|observed|measured|inferred|emulated|unknown,
   source}}.
   Closed primitive list: read, snapshot, timed_move, stop, gripper_set, nav_goal, path_check, save_map, wait,
   check_fresh. A body may list a primitive only if its AgenticROS binding exists.
   Profile overlay:
     laptop  = base + measured (if any) + emulated (fills only what is still unknown)
     desktop = base + measured only; a body that would need an emulated value fails to load
   The loader computes body_digest (sha256 of the normalized, overlaid YAML). Every result reports it.
2. BODY FILES robots/{camera_01,lidar_01,gripper_01}.yaml from lid-bot-ws facts + the A0E/A1 work.
   Unknowns stay unknown in the base file. Observed/measured overlays arrive from Phase D.
   From now on gen_agenticros_config.py and the guard params read the overlaid body.
3. INSTANCE hive_agent/core/instance.py — one process per robot (`ros2 run hive_agent instance --robot <id>`),
   in Hive domain 77:
   - Threading: an rclpy MultiThreadedExecutor owns the ExecuteSkill server. One asyncio loop thread owns the
     AgenticROS session and the skill coroutines. Bridge them with run_coroutine_threadsafe; cancel =
     threading.Event + task.cancel().
   - goal_callback NEVER calls MCP. It reads a cached health snapshot that a background poller refreshes every
     2 s (sensor freshness, guard_state, MCP alive).
   - Acceptance: fake_fleet's rules with the same codes, plus:
       unsupported_skill  skill not in the body
       not_ready          a required evidence is unknown, or a cached health check fails
       manual_override    the guard says so
     Rejection reasons are stored for fleet_control "rejection".
   - Execute: "accepted" feedback first; "running" with progress from the skill.
     Terminal mapping: succeeded -> succeed(); canceled -> canceled(); failed/uncertain -> abort().
   - Always: on cancel, timeout_s, exception or process exit -> estop + zero timed_move, then report.
     A timeout before any effect -> failed COMMAND_EXPIRED; after a possible effect -> uncertain.
   - Status: {robot_id, location_id (places.parked_at until localization exists), health, available,
     carried_object, current_attempt_id, battery_measured: false}. OMIT battery_pct while unmeasured.
   - /<robot_id>/agent/describe (std_srvs/Trigger -> JSON self-model: body summary + digest + profile,
     AgenticROS capabilities, health, knowledge index version).
4. FLEET SUPERVISOR hive_agent/hive_side/fleet_supervisor.py serves /hive/fleet_control:
     status    aggregate from the instances, fake_fleet's shape {run_id, active, robots{}}
     reset     {run_id, faults}: non-empty faults -> ok=false "simulation-only". Otherwise every instance
               cancels, stops, adopts run_id, clears attempts/rejections, KEEPS physical beliefs (carried
               object, last location); returns {run_id, settled}
     rejection {attempt_id} -> {code, message}
     inject_fault / truth -> ok=false "simulation-only" (emulator faults go through the emulator's own
               control channel, never through fleet_control)
5. CONFORMANCE SKILL conformance_hold {mode: succeed|fail|hang, seconds}: enabled only with --conformance,
   never in any catalog. Lets transport checks run with nothing moving.
6. scripts/check_real.mjs: a copy of $HIVE/bridge/check.mjs retargeted to conformance_hold, covering success,
   feedback, GoalStatus, stale-run rejection, abort, targeted cancel, cancel isolation and concurrency.
7. scripts/fleet_up.sh / fleet_down.sh, honoring HIVE_FLEET:
     up:   rosbridge :9090 (domain 77), the supervisor, three instances (each spawns its AgenticROS server),
           the per-car guards and rosbridges (laptop: plus emulators_up.sh)
     down: zero twists, then stop

SELF-CHECK — LAPTOP (paste output):
a. Body tests, each shown failing first:
     a body citing a primitive without a binding fails to load
     a skill whose required evidence is unknown is rejected not_ready
b. `ros2 action info /<id>/execute_skill` in domain 77: exactly 1 server for each of the three.
c. check_real.mjs through the AgenticROS bridge: 8/8.
d. stale run, wrong robot, duplicate attempt, busy, unsupported skill: each rejected with its code, and each
   code retrievable through fleet_control rejection.
e. Kill an instance during conformance_hold(hang): the supervisor marks it unavailable; the bridge reports
   uncertain (no false success).
f. Executive with HIVE_GATEWAY=synapse: GET /api/exec/state shows three cars with agent-reported
   health/availability; the Executive log shows no battery TypeError.
g. The rule-7 grep: empty.
SELF-CHECK — DESKTOP (Phase D):
h. HIVE_FLEET=desktop: the loader refuses a body that still needs an emulated value (shown failing first).
i. b, c and f again with the real cars connected.

NEVER: change ExecuteSkill/FleetControl; send battery_pct as null or as a made-up number; call MCP from
goal_callback; let reset clear physical beliefs; put conformance_hold in any catalog.
```

## Phase A3 — car code knowledge (id inferred, see top)

```text
TASK: Make "trained on the car's code" real at runtime. Index each car's repo into typed facts with
provenance plus a searchable chunk index, lint every body file against them, and expose read-only search to
the agent.

CONTEXT YOU MUST LOAD FIRST: lid-bot-ws at 87ba556 (10 small files — read all of them); fleet.*.yaml repo URLs;
preamble rule 8. Write the list of facts you expect from lid-bot-ws BEFORE writing the extractor. That list
becomes the test.

METHOD:
1. FETCH knowledge/fetch.py: clone each car repo at its pinned commit into knowledge/cache/<robot_id>/
   (gitignored). Never build or run it. A car with no repo gets an empty index and a gap-report line.
2. STRUCTURED EXTRACTORS first; text search is supplementary:
     package.xml (name, deps)
     setup.py (entry points)
     launch files (nodes, includes, remaps, args)
     Python AST (create_publisher / create_subscription / create_service / ActionServer: topic, msg type,
       QoS depth; constants used in those callbacks; serial port and baud)
     Arduino .ino/.cpp/.h (pin constants, the serial protocol format string, whether loop() has any
       time-based stop — an absence becomes an `inferred` fact, labelled as such)
   Each fact: {key, value, class, source: {repo, commit, path, line_start, line_end, method: ast|xml|regex}}.
   Dynamic names, macros and values you cannot resolve stay `unresolved`. Never guess them.
3. CHUNK INDEX: one chunk per function/class (60-line windows otherwise), BM25 (rank_bm25), stored with the
   commit hash. search(robot_id, query, k) -> [{path, lines, text, score}]. Refuse to serve an index whose
   commit != the fleet file's.
4. BODY LINT scripts/body_lint.py. Every non-unknown body value must cite evidence that exists:
     declared -> an extracted fact with a matching value (tolerance for floats)
     observed -> knowledge/observed
     measured -> *.measured.yaml
     emulated -> *.emulated.yaml (laptop profile only)
   Body topics must appear in the extracted facts, or in the observed inventory (desktop) / the emulated
   manifest (laptop).
   Output a gap report: unknowns that block skills, claims without evidence, code facts the body ignores, and
   values still waiting on a desktop session.
5. CLI `hive-agent ask <robot_id> "<question>"` -> top-k chunks with file:line, plus matching facts. The same
   search becomes a read-only LLM context tool in A4.

SELF-CHECK — LAPTOP (paste output):
a. lid-bot-ws facts table, each with file:line. It must include:
     cmd_vel Twist subscription; wheel_base 0.2032
     0.5 m/s -> PWM 255 scaling; /dev/ttyUSB0 @ 9600
     serial format %d,%d,%d,%d; RPLIDAR A1 via view_sllidar_a1_launch.py (Standard)
     motor_commands commented out of start_rc.launch.py
     ESP loop() without a time-based stop (inferred); debug topics ros_data / esp_data
b. Lint lidar_01: clean. Then set wheel_base_m to 0.25 -> lint fails citing motor_commands.py:32; revert.
c. Gap report for all three cars, including what waits on D0.
d. `ask` with cited answers: "what does the car do if commands stop arriving?" and "what baud does the ESP use?"
SELF-CHECK — DESKTOP (Phase D):
e. After D0: lint with HIVE_FLEET=desktop against knowledge/observed — every body topic is observed on the
   real car.

NEVER: execute or build car code; fill unresolved values with guesses; serve a stale index.
```

## Phase A4 — task interpreter and first skills (id inferred, see top)

Missing from this file: the phase tells the reader to load "the arena reference at the end of
docs/FABLE_PROMPTS.md". That reference has never been pasted; the arena facts were read from
arena/arena.laptop.yaml and Hive's catalog.py instead.

```text
TASK: Give the core its task interpreter (task -> typed step plan -> execute -> verify -> report) and ship the
first real skills: scan_route (LiDAR), capture_image and inspect_area (camera). gripper_set stays a primitive
(A9 uses it). Add the provider-neutral LLM client with one bounded use: choosing a recovery.

CONTEXT YOU MUST LOAD FIRST: fake_world.py execute() — the exact result keys and observation dicts for
scan_route, capture_image and inspect_area; contracts.py ObjectId pattern + Observation kinds; catalog.py
(locations, areas, route pickup_corridor, labels); the Executive HTTP routes in backend/hive_exec/api.py; the
A1 client; the A2 body; the arena reference at the end of docs/FABLE_PROMPTS.md.

METHOD:
1. STEP PLAN hive.step-plan.v1 (pydantic): {attempt_id, robot_id, skill, body_digest, steps[{id, primitive,
   args}], commit_point, planner: template|llm, rationale}.
   Validator: every primitive is in the body; args within body limits; check_fresh precedes any step that
   consumes a sensor; commit_point names a step.
   Publish it on /<robot_id>/agent/plan (std_msgs/String JSON, domain 77). Log it to
   runs/<run_id>/<attempt_id>.jsonl together with every MCP call.
2. SKILL BASE hive_agent/skills/base.py:
     requires (features); precheck(params, health) -> None | reject; plan(params) -> StepPlan
     verify(outputs) -> pass | fail | unknown; commit_point; failure codes; attempt budget; elapsed bound
   Skills are generic: regions and thresholds come from arena.<profile>.yaml and the body, never from code.
3. TEACH CLI hive-agent teach. It writes to arena/arena.<profile>.yaml: the laptop teaches on the emulated scan
   and camera, the desktop re-teaches on the real ones. Never copy teach data between profiles.
     route <robot> <route_id>
       Writes a polar PNG of the current scan. I give the bearing range + distance range; you capture a 5-scan
       empty-corridor baseline. Saved to routes.<route>.<robot>.
     area <robot> <area_or_location>
       Saves a snapshot. I enter polygon vertices in image space for work_area, pickup_zone, dropoff_zone.
       Saved to areas.<id>.<robot>.
4. scan_route(route_id)
     precheck: taught; lidar fresh
     plan:     check_fresh -> read x5 -> classify -> report
     blocked:  >= 3 of 5 scans with >= min_points returns inside the region that are closer than the baseline
               by > 0.10 m
     result:   {route_id, status: clear|blocked}
     observation: {kind: route_clear|route_blocked, entity_id: route_id, route_id}
     no data or stale data -> failed SENSOR_STALE, never "clear"
5. capture_image(area_id): snapshot -> runs/<run>/images/<attempt>.png.
     result: {image_ref}; observation: {kind: image, entity_id: "image:<area>", area_id, attrs{image_ref}}
6. inspect_area(area_id, object_query{label})
     pipeline: snapshot -> crop to the area polygon -> HSV per label (red = two hue ranges OR'd, with S/V
       floors; blue; green) -> open/close -> contours -> min blob area from the taught polygon's scale
     location: the taught location polygon that contains the blob centroid
     ids:      label + index, left to right (red_block_1)
     result:   {found: [ids]}
     observations: object_seen {entity_id, area_id, label, location_id, attrs{profile: label, confidence,
       centroid_px, area_px}}, or object_absent {entity_id: "<area>:<label>", area_id, label}
   Unit tests FIRST on synthetic images: red square on noise; below-floor blob ignored; brown/grey rejected;
   hue 178 still detected as red.
7. LLM CLIENT hive_agent/llm/client.py (OpenAI-compatible; base URL/model/key from .env):
     choose(options, context) -> {option_id, rationale}
   JSON-schema output, pydantic validation, one repair attempt, then a deterministic fallback. Log model id,
   prompt hash, latency, token counts. Context = the body self-model + live health + up to 3 knowledge search
   hits.
   First use: on SENSOR_STALE the skill generates the options [reread_after_1s, report_failed] and the LLM
   picks one. Budget 1.
8. FAILURE CODES: keep fake_world's lowercase codes where the meaning matches (not_observable, no_route, ...).
   Add SENSOR_STALE, AREA_NOT_TAUGHT, ROUTE_NOT_TAUGHT, MANUAL_OVERRIDE, COMMAND_EXPIRED, SERVICE_UNAVAILABLE.
   List them in CLAUDE.md.
9. scripts/exec_e2e.py drives the Executive's HTTP API: post a mission with planner baseline, approve the
   revision, poll /api/exec/state until terminal, save /api/exec/export. Every run is labelled with the profile
   (EMULATED or REAL) + BASELINE. On the laptop it uses the emulator control channel to set up the scene.

SELF-CHECK — LAPTOP (paste output):
a. Unit tests: the four HSV cases; the step-plan validator rejecting an unknown primitive and an over-limit
   arg; the scan classifier on recorded clear and blocked scans.
b. "check the corridor": clear. Emulator adds an obstacle in the corridor: blocked (route_blocked in the
   observed world). Paste the export excerpts.
c. "take a picture of the work area": image saved; image observation accepted.
d. "find the red block" with the emulator's red block in pickup_zone: object_seen red_block_1 at pickup_zone.
   Block removed: object_absent.
e. One step plan per skill, from /<id>/agent/plan.
f. scan_stale fault: options shown, LLM choice logged, result failed SENSOR_STALE. Then remove the API key:
   deterministic fallback, same honest result.
SELF-CHECK — DESKTOP (Phase D):
g. Re-teach the route and the areas on the real cars.
h. b–d with a real box and a real red block (REAL).

NEVER: report clear on missing data; hardcode ROIs or thresholds; accept an LLM option we didn't generate;
deviate from any result/observation key in fake_world.py; reuse laptop teach data on the desktop.
```

## Phase A5 — prove the core is general (id inferred, see top)

```text
TASK: Prove the core is general: embody a robot it has never seen, changing data only.

CONTEXT YOU MUST LOAD FIRST: $SYNAPSE/docs/simulation.md (sim-amr: Gazebo Harmonic 2-wheel AMR with lidar +
RGB-D) and $SYNAPSE/ros2_ws/src/synapse_sim; the A2 body schema; scripts/gen_agenticros_config.py; the
steps you took for the three cars.

METHOD:
1. Bring the sim AMR up HEADLESS in its own domain (fleet.<profile>.yaml: sim_amr_01, domain 50, rosbridge
   9094). Log the launch you used in DECISIONS.md.
2. Index $SYNAPSE/ros2_ws/src/synapse_sim (URDF, bridges, launch) as sim_amr_01's code. Write
   robots/sim_amr_01.yaml citing those facts. Lint must pass.
3. Generate its AgenticROS config, then start its guard and its instance. Teach a route and an area in sim.
4. Run check_real.mjs against /sim_amr_01/execute_skill. Then run scan_route and capture_image through a
   direct action client. The Executive's closed robot vocabulary doesn't know this robot; that is expected.
5. Write docs/ADD_A_ROBOT.md: exactly the steps you just took, nothing more.

SELF-CHECK — LAPTOP (or desktop if Gazebo won't run headless in WSL2) (paste output):
a. git diff --stat since the phase start: only robots/, fleet.*.yaml, agenticros/configs/, arena/,
   knowledge/, docs/, scripts/ — nothing under hive_agent/hive_agent.
b. describe output for sim_amr_01.
c. check_real 8/8; scan_route + capture_image results, labelled SIM.
d. docs/ADD_A_ROBOT.md.
SELF-CHECK — DESKTOP: none.

NEVER: edit core code to make the sim work. If you must, stop and show me why first: that is a generality bug,
fixed in its own commit with a test. Never label sim results as hardware.
```

## Phase A6 — give lidar_01 a pose and Nav2, then navigate_to (id inferred, see top)

```text
TASK: Give lidar_01 a pose and Nav2 — running on the agent machine in the car's domain — then the navigate_to
skill.

CONTEXT YOU MUST LOAD FIRST: robots/lidar_01.yaml + its active overlay (no encoders; floors; RPLIDAR A1; caps);
the A1 guard inputs; $SYNAPSE/docs/mapping.md ("What not to do") and the synapse_explore README; Nav2 Jazzy
navigation_launch (find exactly where its final velocity output goes — velocity smoother, collision monitor).
Write out the TF tree you will produce before launching anything.

METHOD — the emulated lidar_01 first (laptop), then the real car (desktop), with the same launch files
parameterized by the body file:
1. TF: base_footprint -> base_link -> laser.
     laptop:  the emulator's laser mount (emulated)
     desktop: I measure x, y, yaw on the car (measured)
2. ODOMETRY without encoders: rtabmap_odom icp_odometry on /scan (2D, Reg/Force3DoF) -> /odom +
   odom->base_link. If it jumps, drive slower first; log every attempt in KNOWN_FLAKES.md.
3. MAPPING: slam_toolbox online_async at 0.05 m -> /map + map->odom. No AMCL anywhere.
4. NAV2: navigation_launch without AMCL. Footprint from the body. Regulated Pure Pursuit, tuned around the
   floor. Final velocity output remapped to /hive/cmd_vel_nav (the guard). allow_unknown: true.
   Show with `ros2 topic info -v /cmd_vel` that the guard is our only publisher.
5. POSE: hive_car_stack/pose_publisher.py publishes /hive/robot_pose (PoseStamped, map frame, 5 Hz) and
   /hive/localization_state {ok, epoch, age_s}. The epoch increments on a SLAM reset; consumers drop goals and
   places cached from an older epoch.
6. AGENTICROS: add to hive-rc
     nav_goal    external action navigate_to_pose, nav2_msgs/action/NavigateToPose, interruptible,
                 requires [base, lidar]
     path_check  external action compute_path_to_pose, nav2_msgs/action/ComputePathToPose, requires [lidar]
     save_map    the slam_toolbox save-map service
   Set lidar_01 safety.workspaceLimits from the active arena's boundary. Prove mission_cancel aborts an
   in-flight nav_goal. If it doesn't, STOP and show me before going on.
7. TEACH: `hive-agent teach place <robot> <location_id>` saves /hive/robot_pose + map id + epoch to
   arena.<profile>.yaml.
8. navigate_to(location_id, route_id|null)
     precheck: place taught; localization ok and same epoch
     plan:     check_fresh(localization) -> path_check -> nav_goal via run_mission -> verify within 0.2 m and
               0.3 rad -> report {location_id, carried_object}
     cancel:   mission_cancel + estop
     failures: NO_PATH, LOCALIZATION_INVALID, COMMAND_EXPIRED; canceled before arrival ->
               canceled {effect_committed: false}

SELF-CHECK — LAPTOP (paste output):
a. TF tree (tf2_echo per link); /odom and /map rates.
b. The map PNG after a scripted timed_move loop, and the loop-closure error checked against emulator truth.
c. `ros2 topic info -v /cmd_vel` in the car domain: the guard is our only publisher.
d. navigate_to 3/3, with arrival error measured against truth.
e. Cancel mid-route: guard_state trace + canceled result; truth shows the car stopped within 1 s.
f. A goal outside workspaceLimits is rejected by AgenticROS before Nav2 sees it.
SELF-CHECK — DESKTOP (Phase D):
g. The measured laser mount; the map PNG after a hand-driven loop; the loop-closure error at the start pose.
h. c and f on the real car.
i. navigate_to 3/3: error against the taught pose, and I tape-check one spot.
j. e on the real car; I confirm the stop.

NEVER: drive_base around the room and hope SLAM copes; run AMCL alongside SLAM; let Nav2 publish /cmd_vel
directly; accept a map you haven't looked at; use emulator truth inside the agent.
```

## Phase A7 — map_area (id inferred, see top)

```text
TASK: Implement map_area — the first skill where the agent makes real choices. Our code produces and validates
frontier candidates; the LLM picks the next one; Nav2 drives; we verify coverage and report.

CONTEXT YOU MUST LOAD FIRST: $SYNAPSE/ros2_ws/src/synapse_explore/synapse_explore/frontiers.py (Apache-2.0
helpers) and explore_node.py (reuse the helpers, NOT its autonomous loop); the A6 capabilities; the active
arena's boundary; the LLM client.

METHOD:
1. Vendor frontiers.py into hive_agent/skills/mapping/ with its license header and a NOTICE line.
2. CANDIDATES — pure functions, unit-tested on saved grids:
     frontier clusters >= min size
     -> observation pose (stand-off toward free space, facing the frontier)
     -> reject if outside the boundary minus margin, in inflated obstacle space, or near a failed candidate
        with no new map evidence
     -> path_check for path length
     -> top 6, each {id, x, y, yaw, est_gain (unknown cells within lidar range), path_len_m}
3. CHOICE: llm.choose(candidates, context{coverage, elapsed, failures, body caps}) -> {option_id, rationale}.
   It must be one of the ids. Fallback: maximise est_gain / (1 + path_len_m). Every choice becomes a step in
   the attempt's plan, with its rationale.
4. LOOP: read /map -> candidates -> choose -> nav_goal.
   On a failure, mark the candidate failed and offer [next_candidate, back_off_0.3m_then_retry_once,
   stop_and_report] (budget 2).
   Repeat until coverage >= target, no valid candidates remain, or the time budget runs out.
   coverage = known cells / cells inside the boundary.
5. RESULT: save_map, then report {area_id, coverage, map_ref, unknown_regions[bbox], goals_sent,
   failed_candidates}.
     succeeded:    only if coverage >= target, verified from the saved map
     below target: failed COVERAGE_INCOMPLETE, with the partial map_ref
     cancel:       stop, save the partial map, canceled {effect_committed: false, map_ref}
   Observation {kind: area_mapped, entity_id: "map:<area_id>", area_id, attrs{coverage, map_ref}} — the
   Executive learns this kind in A8; until then it stays in result_json only.
6. Run on the emulated lidar_01 first (an arena with walls + two obstacles); the real car comes in Phase D.

SELF-CHECK — LAPTOP (paste output):
a. Candidate unit tests on saved grids, including a planted candidate outside the boundary that gets rejected.
b. map_area result; coverage over time; free-space agreement with the emulator's true map; the step plan with
   every choice + rationale (EMULATED).
c. LLM key removed: the fallback completes; the plan shows planner=template for its choices.
d. Cancel mid-run: canceled; truth shows the car stopped; partial map saved.
SELF-CHECK — DESKTOP (Phase D):
e. map_area on the real car + saved map image + coverage. I watch the run.
f. Cancel mid-run on the real car: canceled, stopped, partial map saved.

NEVER: let synapse_explore's loop make choices; let any choice skip path_check; call partial coverage success.
```

## Preamble v1.2 (replaces the preamble above from phase A9 on; pasted with A9)

```text
PREAMBLE v1.2 (replaces the v1.1 preamble from phase A9 on)

You are building the HIVE instance agent: one reusable agent core that embodies whatever robot it is given.
Three instances — camera_01, lidar_01, gripper_01 — each control one RC car through that car's AgenticROS
server. On the laptop the cars are emulators (A0E); with HIVE_FLEET=desktop they are the real cars. The plan is
docs/FABLE_PROMPTS.md. Work ONLY on the phase I paste, and file its text there verbatim under the id on its
first line ("PHASE A9" -> A9); file this preamble as "Preamble v1.2".

MACHINE + PROFILE: HIVE_FLEET=laptop (Windows laptop, WSL2 Ubuntu 24.04, emulated cars) or HIVE_FLEET=desktop
(the machine that drives the real cars: native Ubuntu 24.04, or Windows + WSL2 Ubuntu 24.04; Phase D0 records
which). The profile selects fleet.<profile>.yaml, arena/arena.<profile>.yaml and the body evidence overlay.
Print the active profile at the start of every session.

PATHS (CLAUDE.md, scripts/pins.sh): AGENT = ~/hive_ws/src/agent (this repo). HIVE = ~/hive_ws/src/hive, a
detached read-only checkout at the pin in scripts/pins.sh (exec @ ec1df83 until A9 moves it to
feature/agent-integration). SYNAPSE = ~/hive_ws/ext/synapse (AgenticROS @ 6f7b7840e2b3345f66412a0fb800f294cb94667c).
HIVE_DEV = ~/hive_ws/dev/hive is the Hive working clone that only phase A8 edits. Linux filesystem only —
never /mnt/c, never OneDrive.

SOURCES OF TRUTH (read them; don't work from memory):
- $HIVE/ros/hive_interfaces (ExecuteSkill.action, FleetControl.srv)
- $HIVE/docs/instance-agent-contract.md and $HIVE/docs/shared-map-contract.md (from A9's pin on)
- $HIVE/backend/hive_exec/{contracts,catalog,executive,health}.py, sim/fake_world.py, $HIVE/bridge/server.mjs
- $HIVE/ros/hive_fake_robots/hive_fake_robots/fake_fleet.py (the server our agents replace)
- $SYNAPSE/docs/{missions,robot-profile,skills,mapping}.md, $SYNAPSE/packages/synapse-claude-code/src/tools.ts
- this repo's CLAUDE.md, DECISIONS.md, KNOWN_FLAKES.md and docs/PROGRESS.md (its Open items first)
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
14. The Hive repo changes only in phase A8 (HIVE_DEV, branch feature/agent-integration, pushed, no PR). From
    this repo it is read-only: a Hive bug found here is a STOP, reported with evidence, fixed there first.
15. Agent fleets never take simulator inputs: no world, seed or faults through /hive/fleet_control, no
    prior-survey scenario. Emulator faults go through the emulator's own control channel (test scripts only).
16. The Executive and its UI run from inside Linux (native or WSL), never from the Windows PowerShell
    launcher, so they share the agents' filesystem (map files under runs/).

ENV: Ubuntu 24.04, ROS 2 Jazzy, Python 3.12 (.venv with --system-site-packages so rclpy is visible), Node >= 20.19
+ pnpm, LF line endings everywhere. Hive domain 77, LOCALHOST discovery. Ports: 5173 Vite, 8787 car backend
(Hive app), 8788 Executive, 8790 AgenticROS bridge, 9090 rosbridge (Hive domain), 9091-9093 rosbridge per car
(same on both machines), 9094 sim robot. Car domains 91/92/93 until Phase D0 sets the real 42/43/44 in both
fleet files. Emulator control: domain 99, test scripts only.
```

## Phase A9 — the agent on the current Executive (id pasted)

Phase A8 changed the Hive repo and was run in that repo's own session; its text is not pasted here.

```text
PHASE A9 — The agent on the current Executive: re-pin, report, map the arena end to end

TASK: Move the agent from Hive exec@ec1df83 to feature/agent-integration (A8). Prove the frozen contracts unchanged,
report what each robot can do in A8's shape, put area_mapped where the Executive now reads it, prepare the desktop's
car-facing ROS environment, and run "map the arena" from the Executive's chat through to the Map tab on the emulated
cars.

CONTEXT YOU MUST LOAD FIRST: docs/PROGRESS.md (Open items), DECISIONS.md, CLAUDE.md. At A8's commit:
docs/instance-agent-contract.md (fleet report shape), docs/shared-map-contract.md, CHANGES.md
"feature/agent-integration", DECISIONS.md and CONTEXT.md "A8 exceptions", backend/hive_exec/{contracts,catalog,
executive}.py, bridge/server.mjs, README "Executive". This repo: scripts/{pins.sh,bootstrap_ws.sh,body.py,
body_lint.py,exec_e2e.py,a2_selfcheck.sh,a4_selfcheck.sh,a7_selfcheck.sh,a7_checks.py,ros_local_env.sh,
fleet_env.sh}, hive_agent/hive_agent/{hive_side/fleet_supervisor.py,core/instance.py,core/acceptance.py,
skills/registry.py,skills/map_area.py}. Quote A8's fleet-report and capabilities shapes before coding.

METHOD:
1. RE-PIN: in pins.sh set HIVE_BRANCH feature/agent-integration and HIVE_COMMIT to A8's head. bootstrap never moves a
   checkout, so move $HIVE explicitly (fetch + checkout --detach); `bootstrap_ws.sh --verify-only` is shown FAILING
   on the old checkout first. Rebuild hive_interfaces. Rebuild the bridge core at ~/.hive-bridge/core with
   `HIVE_CORE_PATCH=1 bash $HIVE/bridge/scripts/build-core.sh`: at the new pin that applies v1 and A8's v2, and the
   stamp names the v2 patch. The agent's own AgenticROS server (~/.hive-agenticros: v1 by name + this repo's
   hive-agent-external-actions.v2.patch) is not touched. Run `npm ci` in $HIVE (its launcher and UI run from
   there).
2. CONTRACT PROOF: scripts/contract_diff.py <old> <new> checks, between ec1df83 and the pin:
   - ExecuteSkill.action and FleetControl.srv byte-identical;
   - TaskEnvelope fields and types identical, apart from the enum value A8 added (SkillKind += map_area);
   - every result and observation key of the six original skills in fake_world.py identical.
   List everything else that changed (open-vocabulary ObjectLabel + aliases canonicalised upstream, the ObjectId
   pattern, map_area, area_mapped, object_held, reset world/seed, the fleet report, the timeouts), with one DECISIONS
   verdict line each. Example: inspect_area ids still match the new pattern; a label without an HSV profile stays
   not_observable. Bad case: a copy with one renamed result key FAILs.
3. RE-CITE: the 9 `hive:` citations in robots/*.yaml point at ec1df83 lines that now hold other code. The facts
   did not change, only their lines: the robot presets moved to src/fleet/presets.jsx, and backend/server.py now
   names CMD_VEL and GRIPPER_TOPIC as constants (confirm the lines in the code). Show body_lint FAILing at the new
   pin, re-cite each fact to the code that states it now, update sources.hive.commit, then show body_lint OK for
   every robot on both profiles. The new pin also has the Hive app publish /gripper/position (std_msgs/msg/Float32,
   backend/server.py): add it to gripper_01's body as a declared interface with its citation, its units, range and
   the car's response unknown. Nothing uses it; Phase D observes whether the car subscribes. gripper_set stays on
   /gripper_open (Bool).
4. FLEET REPORT (instances -> supervisor -> /hive/fleet_control status), exactly A8's shape:
   - fleet: {schema, kind "hive_agent", profile, evidence (emulated on laptop, real on desktop), agent_commit}.
   - per robot capabilities.skills = the skills its body serves (registry). ready false carries the acceptance code and
     reason a goal would get now (cached health + the skill's param-free prechecks).
   - areas / routes: taught on this profile for this robot.
   - places: taught nav places valid in the current epoch.
   - map_areas: perception.map_area.areas.
   - place_locations: [] until A11.
   - No battery_pct key. location_id null when unknown.
   Unit tests per field; a robot with a stale sensor shows its skills ready false SENSOR_STALE.
5. RESET: world "random", a non-null seed, or an unknown reset arg → ok=false "simulation-only ..." (tests first).
   world "fixed" or absent is accepted.
6. AREA_MAPPED: map_area reports its area_mapped observation in observations_json and no longer in result_json.
   Result keys {area_id, coverage, map_ref, unknown_regions, goals_sent, failed_candidates}. The map's .yaml stays
   beside its .pgm under runs/. a7_checks.py's rule flips (fix commit; shown refusing A7's old output first).
7. TIMEOUTS GATE: scripts/timeouts_check.py checks, for every served skill, that the pinned catalog's timeout_s is
   >= the agent's worst-case elapsed bound for that skill on each profile's arena (the A4 formula, plus each skill's
   own loop for map_area), and prints the table. Bad case first: a catalog copy with map_area 60 s FAILs.
8. EXECUTIVE HARNESS: exec_e2e.py takes terminal statuses from the pinned contracts (adds answered), resets with
   {world: "fixed"}, and records gateway.fleet + the evidence label in the saved export. The self-checks that start
   the Executive (A2 f, A4, A7) use the new pin, the rebuilt core and HIVE_AGENT_ROOT=<this repo>.
9. DESKTOP ENV PLUMBING (no desktop needed): scripts/ros_env.sh <robot_id>.
   - laptop: ros_local_env.sh exactly as now.
   - desktop: the car-facing RMW from a new fleet.desktop.yaml key car_rmw (refused while unset), LOCALHOST discovery
     + ROS_STATIC_PEERS=<car ip>, no loopback pin.
   Every script that talks to a car domain goes through it. Unit-test the selection; Phase D0 measures and fills
   car_rmw.
10. CLAUDE.md: bring the repo map up to date. Its scripts table stops at A4: add the A5–A9 scripts, the new pin and
    ports, ros_env.sh, the fleet report and the timeouts gate.
11. END TO END on the emulated cars:
    - Bring-up: agents via fleet_up.sh; lidar_01 nav stack via nav_up.sh on its start mark; then from $HIVE, inside
      WSL: `HIVE_AGENT_ROOT=<repo> npm run hive -- --agents --no-open`.
    - Run: in the Chat tab "map the arena" → plan T1 map_area(area_id="arena") on lidar_01 → approve → completes.
    - Check: the Map tab shows the grid with EMULATED provenance, and known_fraction is within 0.01 of the reported
      coverage. Fleet panels are tagged EMULATED and show "battery unknown"; no sim drawer.

SELF-CHECK — LAPTOP (paste output):
a. Pins: verify FAILs on the old checkout, then passes; the core's stamp names the v2 patch; hive_baseline.sh
   passes at the new pin (check.mjs still 8 checks).
b. contract_diff output and its bad case.
c. body_lint FAILing at the new pin before the re-cite, then OK for every robot on both profiles.
d. Fleet report: the status JSON for the three robots (+ a stale-sensor case); /api/exec/state showing gateway.fleet,
   EMULATED and battery unknown. Narrowing: "bring the red block to the drop-off zone" runs its find stage, then its
   transport stage is refused at validation with findings naming gripper_01's unserved skills, and no goal for them
   reaches an agent (instance logs).
e. Reset refusals through the Executive API (random world; known scenario) with the reason shown; a fixed-world reset
   OK.
f. The timeouts_check table and its bad case.
g. "map the arena": the export (plan, result, area_mapped in observations, the map record), a GET /api/exec/map
   summary (dims, known_fraction, provenance) and a Map tab screenshot. Then a second run with Stop current mid-drive:
   canceled {effect_committed: false}, partial map saved, truth shows the car stopped. No false success anywhere.
h. Regressions on the new pin: a2_selfcheck.sh, a4_selfcheck.sh, a7_selfcheck.sh pass.
i. Isolation, the rule-7 grep, the full suite.
SELF-CHECK — DESKTOP (Phase D):
j. "map the arena" through the Executive on the real LiDAR car (MOTION REQUEST): Map tab with no tag, the operator
   looks at the map; then Stop current mid-run.
k. timeouts_check with the desktop arena.

NEVER: edit the Hive repo (rule 14); accept world/seed; report a battery number; report a skill the body does not
serve; let a stale index or an old pin pass bootstrap.
```

## Phase A10 — the LiDAR car tracks the gripper car; navigate_to for a sensorless car (id pasted)

```text
PHASE A10 — The LiDAR car tracks the gripper car; navigate_to for a sensorless car

TASK: Give gripper_01 a pose without sensors of its own. lidar_01, parked and localized on its own map, tracks the
gripper car in its scans. A peer localizer turns that track into the gripper's map pose, localization state and TF
in the gripper's own ROS domain. The gripper then runs the A6 nav stack (static map from the observer, no SLAM) and
the A6 navigate_to skill. No markers.

CONTEXT YOU MUST LOAD FIRST: scripts/nav_params.py, scripts/nav_up.sh, hive_car_stack/launch/nav_stack.launch.py,
hive_car_stack/hive_car_stack/pose_publisher.py, hive_agent/hive_agent/skills/navigate.py (A6);
hive_agent/hive_agent/skills/mapping/ (A7 maps); the A9 fleet report; robots/gripper_01.yaml and its emulated
overlay (footprint); the emulator: cars are LiDAR-visible, set_pose exists for test setup; the teach model (places
and epochs); the guard's inputs. Write out the data flow (domains, topics, frames) and the localization-ok rule
before coding.

METHOD:
1. BODY: localization method "tracked" joins the closed list in body/schema.py. The observer's id lives in the
   robot data: robots/gripper_01.yaml localization {method: tracked, observer: lidar_01}. The tracker needs the
   tracked body's footprint: unknown → not_ready (desktop: measured in Phase D).
2. OBSERVER LEASE: the observer must stand still while it tracks. The localizer publishes /hive/observer_lease
   (String JSON {tracked, epoch, since}, 2 Hz) in the observer's domain. The observer's instance reads it with its
   health: while a lease is fresh, its motion skills (navigate_to, map_area) are rejected `observer_lease` and show
   ready false in the fleet report. scan_route stays available.
3. TRACK CORE (hive_car_stack/track_core.py, pure; unit-tested on recorded scans with truth):
   - Static subtraction against the observer's map: drop scan points within a clearance of an occupied cell or
     outside the arena boundary. Clear the tracked car's own footprint at its initial pose from the map first.
   - Euclidean clusters, then a size gate from the tracked footprint (the visible faces of a box).
   - EKF over (x, y, yaw, v, w): predict with the twist the tracked car's guard sent (/cmd_vel in its domain; our guard
     is its only writer); update with the cluster centre corrected for the visible-face bias. Add box-fit yaw (mod
     pi, resolved by the prediction) when the cluster resolves it.
   - Mahalanobis association gate. One track only: a second cluster inside the gate = ambiguous.
4. PEER LOCALIZER (hive_car_stack/peer_localizer.py): one process with two rclpy contexts, like the emulator.
   - Inputs, observer domain: /scan, TF map->laser, /map (snapshot at start, saved with its run as the tracked car's
     static map), /hive/localization_state, /hive/guard_state.
   - Input, tracked domain: /cmd_vel.
   - Outputs, tracked domain: /hive/robot_pose, /hive/localization_state {ok, epoch (= the observer's), age_s}, TF
     map->odom (identity) + odom->base_footprint, /odom.
   - ok requires ALL of: observer localization ok in the same epoch; observer guard idle; track age <= k scan
     periods; position sigma <= bound; track confirmed (item 5); not ambiguous.
   - While not ok it stops publishing TF, so Nav2 aborts and the guard's nav deadman stops the car.
   - Start: scripts/track_up.sh <tracked> --observer <observer> --at <location_id> --initial x,y,yaw. This is
     operator input, evidence "operator"; on the laptop the self-check plays the operator from emulator truth, never
     the agent. Plus track_down.sh.
5. CONFIRM: a new track is unconfirmed (ok false, reason "unconfirmed") until the car moves under a command and the
   track follows. navigate_to's plan for a tracked body starts with `confirm_track`: a 0.3 s timed_move forward,
   only when the strip ahead is free on the static map. It passes when the track moved 0.5-1.5x the commanded
   distance along the predicted heading. A decoy that doesn't move never confirms.
6. NAV STACK FOR A TRACKED BODY: nav_params.py with localization tracked gives no icp/slam and a map_server with the
   localizer's static map. Nav2 uses the tracked body's footprint and RPP with use_rotate_to_heading false (keeps
   heading observable), speeds above the floor, and tolerances from a new perception.navigate_to_tracked (arrival
   bounds, coast limit). Velocity goes /hive/cmd_vel_nav → the gripper's guard. Obstacles that appear later are caught
   by lidar_01's scan_route, which the Executive already requires before corridor travel. nav_up.sh <tracked>
   refuses while its localizer is down.
7. OBSERVER PLACEMENT: rank candidate parking poses on the observer's map by ray-casting samples of the tracked car's
   route (pickup_corridor + the pickup approach) against occupied cells, and report the visible fraction of each.
   Park the observer at the best one with its own navigate_to (a taught place) before track_up. teach refuses a
   tracked-car place the observer can't see.
8. TEACH + SKILL:
   - `hive-agent teach place gripper_01 <loc>` works on tracked localization (evidence emulated/observed, noted
     "tracked").
   - navigate_to verifies arrival on the tracked pose: N consecutive fresh updates inside the tracked bounds.
   - Occlusion: coast up to the coast limit, then not ok → LOCALIZATION_INVALID, never "arrived".
   - Places hold only for the observer's epoch; re-teach after a lidar_01 nav restart.
9. The fleet report now lists gripper_01 navigate_to with its taught places.

SELF-CHECK — LAPTOP (paste output):
a. track_core tests, bad cases first: a map-static point kept, a car-sized cluster rejected, an ambiguity not
   flagged.
b. Tracking accuracy on 3 scripted gripper drives through its guard: position error vs truth (median, 95th, max) and
   yaw error while moving. Set the thresholds from a pilot and commit them to DECISIONS BEFORE the gated run.
c. Decoy: camera_01 set_pose beside the gripper → no confirmation of the decoy; ambiguity → ok false; never a wrong
   pose.
d. Occlusion: a drive behind crate_1 → coast, then ok false; navigate_to LOCALIZATION_INVALID; truth shows the car
   stopped within the guard deadman + 0.5 s.
e. Lease: lidar_01 navigate_to and map_area rejected observer_lease while tracking; the fleet report shows it;
   scan_route still runs.
f. navigate_to gripper_01 dropoff_zone → pickup_zone (route pickup_corridor) and back, 3/3 each way, arrival error vs
   truth; a cancel mid-route ends canceled and truth shows the car stopped.
g. Executive (--agents): the A9 fetch mission's transport stage no longer names gripper_01 navigate_to; only
   pick_object / place_object remain unserved until A11.
SELF-CHECK — DESKTOP (Phase D):
h. Scan-plane check: lidar_01's A1 returns points on the parked gripper car at 1, 2 and 3 m (count per scan). None →
   STOP: tracking is impossible with this mounting; report it to the team.
i. Tracking error against tape marks at 4 spots; then f with the real cars (MOTION REQUEST), the operator watching.
j. Occlusion and cancel on the real cars.

NEVER: let the localizer publish a pose while not ok; read emulator truth outside the test harness; move the observer
while it holds a lease; claim an arrival from Nav2's success alone.
```

## Phase A11 — pick and place with honest verification (id pasted)

```text
PHASE A11 — Pick and place with honest verification (gripper_01 + peer camera + tracker)

TASK: pick_object and place_object for the gripper car. The gripper has no sensor. The agent locates the object
through READ-ONLY access to camera_01's view (a floor homography gives its arena position), drives on its tracked
pose (A10), grasps, and verifies with two independent witnesses: the camera (the object moved with the car) and the
tracker (the car moved as commanded). Anything unverified is uncertain, never succeeded.

CONTEXT YOU MUST LOAD FIRST: fake_world.py pick/place (keys object_id, held, released, location_id; codes
already_holding, not_holding, wrong_location); executive.py _apply_effects (held/released are commit points;
uncertain blocks with no retry); hive_agent/hive_agent/skills/{camera.py,vision.py} and the teach areas (A4); the A10
localizer and navigate internals; robots/gripper_01.yaml gripper group (jaw geometry unknown); the AgenticROS client's
tool and publish gates (act/agenticros.py). Semester rule: no markers during trials; calibration marks are removed
before any trial.

METHOD:
1. FLOOR HOMOGRAPHY: `hive-agent teach floor <camera_robot>` takes at least 4 floor marks with arena coordinates
   (laptop: the self-check places marker blocks at known spots through the emulator control channel and types their
   coordinates; desktop: tape marks you measure), detected as blobs or clicked. It stores H, the marks and the
   reprojection RMS (refused above perception.floor.max_reprojection_px), with evidence emulated or observed. When a
   camera has a floor teach, inspect_area adds attrs.xy_m and attrs.xy_sigma_m (the floor contact point through H);
   no other key changes.
2. PEER SENSING (read-only): robots/gripper_01.yaml gets verification_sources [{robot: camera_01, sensor: camera}]. The
   instance opens a second AgenticROS session to that robot's server with tool allowlist {ros2_camera_snapshot,
   ros2_subscribe_once} and an EMPTY publish allowlist; any other call raises before MCP. Peer reads are logged as
   peer.
3. pick_object(object_id):
   - precheck: not holding; gripper localization ok; exactly one blob of the object's label inside the taught location
     polygon right now (several → ambiguous_object, none → object_not_present); the pre-grasp pose (a standoff along
     the approach, facing the object) is free on the static map.
   - plan: path_check + nav_goal to the pre-grasp pose → re-observe → final approach, a straight timed_move for the
     remaining distance (<= perception.pick.max_final_m, at the floor speed) → mark_effect → gripper_set close → wait
     actuation_s → timed_move back pick.backoff_m → peer snapshot → verify.
   - verify held: the camera shows the blob after back-off within jaw_radius of the jaw position projected from the
     tracked pose (through H inverse), AND it moved >= 0.7 x backoff_m from its pre-grasp spot; AND the tracker shows
     the car moved back >= 0.7 x backoff_m.
   - outcomes: all pass → succeeded {object_id, held: true, location_id}. Blob still at its old spot → failed
     grasp_missed. Camera stale, occluded or ambiguous, or tracker not ok → uncertain GRASP_UNCONFIRMED.
4. place_object(object_id, location_id):
   - precheck: holding; at location_id (tracked pose within the taught place); the location is taught as an area on a
     verification source. If it isn't, reject place_unverifiable. The fleet report's place_locations lists only
     verifiable ones, so the Executive never plans a place it can't check.
   - plan: gripper_set open → wait → timed_move back place.backoff_m → peer snapshot → verify released.
   - outcomes: blob inside the location polygon and clear of the jaw → succeeded {object_id, released: true,
     location_id} + object_seen. Otherwise uncertain release_unconfirmed.
5. Image-pair tests (held, slipped, occluded) from emulator renders before any motion; Phase D records them again
   from the real camera.

SELF-CHECK — LAPTOP (paste output):
a. Homography: the reprojection RMS; a mark with a wrong coordinate is refused.
b. Image pairs: held passes; slipped fails grasp_missed; occluded → uncertain.
c. 5 picks + 3 places on the emulated cars vs truth: zero "held" while truth has the block free, zero "released"
   while it is attached.
d. camera_blackout during a pick → uncertain; the Executive blocks with no retry.
e. Executive (--agents): "pick up the red block" (object_held goal) → find stage (camera) → gripper drive + pick →
   completed EMULATED; the export holds the plan, the result and the possession record.
SELF-CHECK — DESKTOP (Phase D):
f. Floor marks taped and measured; teach floor; the reprojection RMS.
g. Real image pairs; b again.
h. 5 picks + 3 places on the real cars (MOTION REQUEST each), the operator watching; a covered camera → uncertain.

NEVER: report held because a close command was sent; publish anything through the peer session; retry a pick after
uncertain without new evidence; leave calibration marks in the arena during a trial.
```

## Phase A13 — The camera car on its own: prompts in, verified moves out (id pasted)

```text
PHASE A13 — The camera car on its own: prompts in, verified moves out

TASK: Let an operator test camera_01's agent alone with free-form requests. A console turns a typed request into one
option from a closed list of what the car can do right now, runs it through the car's instance like any goal, and prints
the verified outcome. Two new camera-steered skills give the car something to do beyond looking: search_object (turn in
place until the camera sees the object) and approach_object (drive up to a seen object and stop at a taught standoff,
steering by the camera alone). Moving the camera car invalidates its post-relative teach until the operator puts it back
and a home check passes. The Executive is not involved (its catalog drops unknown skills); Hive and hive-system do not
change in this phase.

CONTEXT YOU MUST LOAD FIRST: robots/camera_01.yaml (primitives read, check_fresh, snapshot, timed_move, stop, wait;
localization none) and its overlays; hive_agent/hive_agent/skills/{camera.py,vision.py,step_plan.py,base.py,
registry.py,pickplace.py (the peer verification through camera_01)}; core/{instance.py,report.py,health.py};
llm/client.py (choose: the model only picks one of our option ids; a fallback is labelled fallback); teach/{cli.py,
store.py,model.py}; scripts/{skill_goal.py,operator_tools.py,fleet_up.sh,emu_ctl.py}; hive_car_emulator/camera.py
(it renders from the car's current pose); arena/arena.laptop.yaml perception.inspect_area (labels, HSV profiles);
$HIVE/backend/hive_exec/fleet_report.py (unknown skills are dropped on parsing). Before coding, write down: the option
list a request can map to, both skills' loops and stop rules, and everything the camera pose epoch invalidates.

METHOD — in order:
1. CAMERA POSE EPOCH. Any motion of a robot whose camera teach depends on where it stands (a timed_move of camera_01)
   starts a new camera pose epoch, persisted under runs/ and readable by every instance on this machine, as the SLAM
   epoch is for places. Teach that depends on where the camera stands (areas, the floor homography) records its epoch;
   from another epoch it does not hold: inspect_area and capture_image reject `camera_moved` and the fleet report shows
   them ready false with that code; a peer verification through that camera (A11 pick / place) is unverifiable, never
   guessed. `operator_tools.py camera-home <robot>`: I put the car back on its mark; it takes a fresh snapshot and
   matches it against the reference image of the current teach (features + homography); within perception.camera_home
   (max_offset_px, min_matches) it restores the teach's epoch, else it refuses with the measured offset. Nothing else
   clears it.
2. search_object(label). Precheck: the label has a colour profile on this profile; camera fresh; car stationary (guard
   idle). Loop: a snapshot newer than the last move; whole-frame blobs of the label (perception.search_object
   min_blob_px). One blob: turn steps toward it, re-looking after each, until it is within center_tol_px → succeeded
   {label, found: true, bearing_rad, center_err_px, bottom_row, image_ref} + an object_seen observation with
   camera-relative attrs and no location_id or arena xy (the car has moved). Several blobs → failed ambiguous_object.
   None → one turn of step_deg in place (timed_move at the turn floor), settle, look again, up to max_steps (nominally
   one full turn; the angle is commanded, not measured, and the result says so) → failed object_not_present. Camera
   stale mid-loop → uncertain SENSOR_STALE. Never a forward move.
3. approach_object(label). Precheck: exactly one blob of the label in a fresh snapshot (several → ambiguous_object, none
   → object_not_present) and a taught stop for this camera (else not_ready approach_untaught). Loop: a snapshot newer
   than the last move → the blob → its bottom row at the taught stop row (within tolerance): stop; off centre by more
   than center_tol_px: a turn step toward it; else a forward step (timed_move at the floor speed, step_s, shorter as the
   bottom row nears the stop row). No step without a fresh sighting: lost blob → stop, failed target_lost.
   max_steps / max_elapsed_s → aborted. Verify after the stop: car stationary, a fresh snapshot, bottom row in
   [stop_row - tol_before, stop_row + tol_past] and centred → succeeded {label, reached: true, bottom_row,
   center_err_px, image_ref}; past the stop by more than tol_past → failed overshoot. A cancel stops the car through
   the guard and ends canceled.
4. TEACH THE STOP: `hive-agent teach approach <robot> --standoff-m <d>`: I put an object of a profiled colour with its
   near edge d m ahead of the car's front, centred; it detects the blob and stores {stop_row, d, image_ref} with evidence
   emulated or observed. It depends only on how the camera is mounted, not on the epoch. On the laptop the self-check
   places the block through the emulator control channel (test harness) and passes d.
5. BODY, REPORT, POLICY: camera_01's body serves search_object and approach_object (requires snapshot, timed_move,
   camera.topic); the fleet report lists them with ready / code / reason; perception.search_object, .approach_object
   and .camera_home in both arena files (policy: the desktop's starting values copied from the laptop, reviewed in the
   CAM session). Each new skill gets a worst-case elapsed bound from those values (A4's rule).
6. CONSOLE: scripts/agent_console.py <robot_id>, an operator test tool, not a mission path (only the Executive assigns
   fleet work). For each line I type it:
   - builds the options from this robot's fleet report and teach right now: search_object per profiled label;
     approach_object per label (when the stop is taught); "find X and drive up to it" (search then approach, one
     option); inspect_area per taught area x label; capture_image per taught area; and `none` ("this car can't do
     that"). Unready options stay listed with their code, so a reply can say why;
   - lets the model pick one (LlmClient.choose with a new prompt "command": an operator's request, not a failure); the
     fallback is a deterministic parser (find / look for / where is → search; drive up to / approach / go to it →
     approach, "it" = the last label found in this console; is there / check → inspect; picture / photo → capture;
     anything else → none);
   - prints the request, the option, its source (llm | fallback) and rationale; `none` prints the body fact that rules
     it out (no gripper, localization none, no lidar) and sends nothing;
   - on the desktop profile prints `MOTION REQUEST: <robot> <option> <max speed> <max duration>` before an option
     that moves, and waits for "go";
   - runs each step as a goal to /<robot>/execute_skill (skill_goal.py's path: a fleet_control reset opens the run),
     stops at the first step that does not succeed, prints feedback and the outcome; Ctrl+C or the line "stop"
     cancels the running goal;
   - logs every turn (request, options, choice, steps, outcomes, image refs) to runs/console/<stamp>.jsonl.

SELF-CHECK — LAPTOP (paste output; emulated cars, `scripts/fleet_up.sh --conformance --robot camera_01`):
a. Unit tests, bad cases first: a step without a fresh sighting refused; a lost blob stops; two blobs ambiguous; no
   taught stop not_ready; inspect_area across a camera epoch refused camera_moved; a peer verification across it
   unverifiable; the console never sends a goal its option list did not hold; `none` sends nothing.
b. Thresholds from a pilot, committed to DECISIONS before the gated runs: search centring tolerance, approach stop error.
c. Search: red_block placed behind the car (emulator control): found and centred, truth bearing within the tolerance.
   Only a green block in the field: object_not_present after the sweep, and the guard log holds no forward move.
d. Approach, 5 runs from different start bearings and distances: stop distance vs truth within the committed error. The
   block moved out of view mid-approach: target_lost, truth shows the car stopped within the guard's deadman + 0.5 s.
   Two red blocks in view: ambiguous_object, no motion. A cancel mid-approach: canceled, the car stopped.
e. Home: after a search, inspect_area refused camera_moved; set_pose back to the start mark: camera-home PASS and
   inspect_area works; set_pose 0.10 m off: camera-home refused with its offset.
f. Console transcript, fallback (no LLM key): "find the red box", "drive up to it", "is there a red block in the work
   area" (camera_moved; after camera-home found or absent per truth), "take a picture of the work area", "pick up the
   red box", "go to the drop-off zone", "map the arena" (the last three none, each with its body fact). With an LLM
   key set: the same requests plus five free ones; every choice is in the option list.
g. Hive still reads the report: camera_01's status reply through $HIVE/backend/hive_exec/fleet_report.py drops the two
   new skills and keeps inspect_area / capture_image with their camera_moved code.
h. Regressions: a2_selfcheck.sh; A11's pick/place tests; the full suite; check_isolation.sh; the rule-7 grep.
SELF-CHECK — DESKTOP (the CAM session; replayed by Phase D only if the camera hardware changed):
i. On the real camera car: the stop taught; search with the box behind the car found and centred, the operator
   confirming; approach 5 runs, the stop distance measured with a tape against the taught standoff; lost target, two
   red boxes, a green decoy and a cancel as in c-d, the operator confirming each stop.
j. camera-home on the real mark: PASS after a re-placement, refused with the car 10 cm off.
k. The console with the operator's own prompts: the transcript; every motion behind a MOTION REQUEST and "go".

NEVER: move the car without a fresh sighting of its target; let an option the list did not hold reach the instance;
report found or reached from a command instead of a fresh image; clear camera_moved without the home check; send these
skills through the Executive; edit Hive or hive-system.
```

## Preamble v2.0 (from B0 on)

```text
PREAMBLE v2.0 (replaces v1.2 from B0 on)

You are building the HIVE instance agent: one agent core that embodies whatever robot it is given and works out a goal
on its own. Three instances — camera_01, lidar_01, gripper_01 — each control one RC car through that car's AgenticROS
server. HIVE_FLEET=laptop: emulated cars. HIVE_FLEET=desktop: the real cars on the lab router (ROS domains 42, 43, 44).
Work ONLY on the phase I paste and file it in docs/FABLE_PROMPTS.md under its id.

THE POINT: I put a robot down anywhere and give it a goal in words. It measures what it needs with its own sensors or a
peer's, decides every next step itself, and proves the result from fresh sensor data. A person types the goal, says
"go" once, and keeps a hand near the power switch. Nothing else. If you are about to ask me for a measurement, a
position, a pose or a threshold, stop and find the sensor that can measure it.

PATHS + SOURCES: as in CLAUDE.md (AGENT ~/hive_ws/src/agent, HIVE ~/hive_ws/src/hive read-only, SYNAPSE
~/hive_ws/ext/synapse). Read the files a phase names before coding; never work from memory.

RULES (they replace the v1.2 rules; where anything older conflicts, this list wins):
1. Gates are runs. At GATE paste raw output; record date, commit and profile in docs/PROGRESS.md. Pure logic gets unit
   tests, the emulator gets a smoke run where it can show the behaviour, and the real car is the real gate.
2. A safety check or validator is shown refusing one bad case before it approves a real one.
3. Frozen: ExecuteSkill.action, FleetControl.srv, hive.task-envelope.v1 and the existing result/observation keys of
   fake_world.py. New skills add keys; existing keys never change.
4. Nothing is installed on, flashed to or edited on the cars. Allowed: reading anything they publish, and setting a
   running driver's ROS parameter at runtime (non-persistent; the exact command goes in DECISIONS).
5. One writer of ours per car /cmd_vel: the cmd guard. Behaviours stream to a guard input; its caps and deadman apply.
6. The model decides. Each step it calls one typed tool generated from the robot's capabilities. Code validates the
   call (schema, caps, safety envelope) before it runs and returns what the sensors measured. The model never publishes
   a command, never invents a topic, limit, object or coordinate, and never declares success: success = a verifier
   passed on fresh sensor data. With no model (no endpoint, or two invalid replies) a deterministic policy runs the
   same tools, labelled fallback.
7. No car ids in the core: `git grep -nE "camera_01|lidar_01|gripper_01" -- hive_agent/hive_agent` stays empty.
   Behaviour follows capabilities (camera, depth, lidar, drive, gripper), never robot ids.
8. NEVER ASK A PERSON FOR A NUMBER. Every value is one of: declared (car code or CAD, file:line), observed (live
   graph), self_measured (measured by the robot's own or a peer's sensor: method, raw data under runs/calib/, date,
   and which robot measured it), or policy (a margin or budget in arena/policy.yaml, labelled policy wherever it is
   used). Unknown triggers a measurement, never a question and never a silent default. Taught areas, routes, places,
   floor marks, stop rows and camera-home are test fixtures; no mission reads them.
9. A real-car mission starts with one line
   `MISSION REQUEST: <robots> <goal> v<=<v_max> w<=<w_max> <time budget> r<=<radius> — hand near the power switch
   (the cars have no cmd_vel timeout)` and waits for my "go". Inside the mission, motion needs no further approval.
   Self-calibration is a mission. Emulated robots need no request.
10. Never run hive_fake_robots while agents run.
11. One DECISIONS.md line per non-obvious choice; flaky results go in KNOWN_FLAKES.md; fix commits stay apart from
    chore commits; never label emulated, fallback or Baseline output as hardware or as a model. Emulator truth is for
    test judges only.
12. A fix found at the real car may be made on the desktop, committed with a test and pushed before the session ends.
    No machine is left with uncommitted changes.
13. Secrets only in .env; never print keys.
14. Hive changes only in a Hive phase (B7), on its own branch; from this repo Hive is read-only.
15. No simulator inputs through /hive/fleet_control.
16. The Executive and its UI run inside Linux.
```

## Phase B0 — Rules v2: the robot measures, the model decides (id pasted)

```text
PHASE B0 — Rules v2: the robot measures, the model decides

TASK: Replace the v1.2 rules everywhere Claude Code reads them, before any new code. Add the evidence classes the new
work needs, and one policy file that holds every mission number.

LOAD FIRST: CLAUDE.md ("Rules for every phase", "Scripts"), docs/FABLE_PROMPTS.md (Preamble v1.2),
hive_agent/hive_agent/body/{schema.py,loader.py}, scripts/{body.py,body_lint.py}, arena/arena.laptop.yaml (perception),
hive_car_stack/hive_car_stack/guard_core.py (GuardParams, wheel_start_mps), DECISIONS.md (the A13 lines).

DO:
1. CLAUDE.md: replace "Rules for every phase" with Preamble v2.0's rules, word for word. Move the A13 console, the
   camera pose epoch, camera-home and every `hive-agent teach` command under a new heading "Test fixtures (no mission
   reads them)". File Preamble v2.0 in docs/FABLE_PROMPTS.md as "Preamble v2.0 (from B0 on)".
2. Evidence classes in body/schema.py and loader.py:
   - `self_measured` requires method, data (a path under runs/calib/), date, and by (the robot whose sensor measured
     it);
   - `policy` requires key (it must exist in arena/policy.yaml).
   Add the overlay robots/<id>.self.yaml, written only by calibration code. self_measured beats declared for physical
   response values (deadband, gains, signs, coast, footprint, mounts). Topics and types stay declared/observed only.
   The desktop still refuses emulated.
3. arena/policy.yaml, read on both profiles, one line of "why" per key:
   - speed caps per morphology (today's 0.30 m/s and 2.0 rad/s);
   - depth bumper margin;
   - default stop distance to a found object (0.35 m);
   - mission time budget (300 s), radius from start (4 m), path budget (20 m);
   - scan step (45 deg), map_area radius (3 m);
   - calibration max age (12 h);
   - vantage band (0.8-1.2 m), pre-grasp distance (0.35 m);
   - grab retries (2);
   - colour-name share (0.5).
4. The guard's deadband floor reads wheel_start_mps from the self_measured overlay when it exists, else it runs with no
   floor, as today.
5. DECISIONS: one line "B0: rules v2.0 — the robot measures, the model decides, one MISSION REQUEST per mission",
   plus one line per non-obvious choice.

GATE (laptop, paste):
- body tests refuse: a value with no class; self_measured with no data path; policy naming a missing key; emulated on
  desktop;
- a self.yaml overlay changes body_digest;
- the full suite still green;
- the rule-7 grep is empty;
- `git diff --stat` of CLAUDE.md.

NEVER: delete A-phase code or tests; let a mission path read taught data.
```

## Phase B1 — The real cars, learned not asked (id pasted)

```text
PHASE B1 — The real cars, learned not asked

TASK: Fill in everything the desktop needs to talk to the three real cars, from what the cars publish. Find out whether
color + depth reach this machine fast enough, and pick the agent model. Nothing moves in this phase.

LOAD FIRST: fleet.desktop.yaml, fleet.laptop.yaml, scripts/{fleet.py,ros_env.sh,interface_manifest.py,
rosbridge_probe.py,car_bridges_up.sh,machine_check.sh,gen_agenticros_config.py}, knowledge/fetch.py, hive-system
docs/DESKTOP.md (S4: "Network" and "Trust lines"), $SYNAPSE/packages/synapse-gemini/src/depth.ts (how AgenticROS reads
depth).

DO:
1. State: in hive-system `git pull`, `scripts/pins_check.sh`; src/agent at B0's head; `machine_check.sh` with
   HIVE_FLEET=desktop. Car code (the agent reads its car's code; camera_01 and gripper_01 have `repos: []` today):
   add https://github.com/eshaqam23/cam-bot-ws @ cd2c969fdcf5681ac9a054eee7369573d340f2c6 to camera_01 and
   https://github.com/eshaqam23/gripper-bot-ws @ e40d9d0c0740d3399efe3558bf38aa9ab7d83354 to gripper_01 (role car) in
   BOTH fleet files, then knowledge/fetch.py and `scripts/hive-agent index --all`. cam-bot-ws's
   src/robot_bringup/launch/start_rc.launch.py runs realsense2_camera rs_launch.py with default args: color and depth
   on, IMU and align off.
2. Fleet files:
   - car_rmw = rmw_fastrtps_cpp. Evidence: observed — S4's Hive workers reached all three cars on Fast DDS
     (DESKTOP.md, S4 Network). Confirm it with one topic list per car through ros_env.sh.
   - Domains 42, 43, 44 in BOTH fleet files.
   - IPs: camera_01's is already set. Take lidar_01's and gripper_01's from the hive-* entries in the desktop's or
     laptop's ~/.ssh/config, or from Hive's saved robot settings. Confirm each car by its topics (lidar_01 has /scan,
     gripper_01 its servo topic). Ask me only if no source has an address, and never for anything else.
3. Inventory: `interface_manifest.py capture` for each car → knowledge/observed/. For camera_01, list every
   /camera/camera/* topic (color, depth, both camera_info, extrinsics, any /compressed variant) and /tf_static.
4. Throughput: from this desktop, subscribe (best effort, depth 1) to color and depth together for 20 s. Record Hz,
   MB/s and frame age. If the pair arrives at under 10 Hz, try the lightest fix first, then measure again:
   a. compressed topics, if the car publishes them;
   b. else lower the RealSense profiles at runtime with `ros2 param set` (rgb_camera.color_profile,
      depth_module.depth_profile, e.g. 424x240x15). Rule 4 allows this; the exact command goes in DECISIONS. It is
      gone after a reboot, so B2's perception_up.sh re-applies it.
   Don't use the Hive app's camera view during missions: S4 measured it at about 5 MB/s.
5. Depth aligned to color: check whether `align_depth.enable` can be set at runtime; if not, check whether this desktop
   has depth_image_proc (register). If neither works, ask me before an apt install. Record the path B2 uses.
6. Compute and model:
   - `nvidia-smi`: GPU, VRAM, driver, CUDA;
   - torch with CUDA in src/agent's .venv: if it is missing, tell me the download size, then install;
   - `ollama list`; for each local model that fits in VRAM, 5 tool-calling requests (one dummy tool) with their
     latencies;
   - choose the agent model: the largest qwen3 that answers a tool call in ≤ 2 s with thinking off. Pull it if needed.
     Write HIVE_AGENT_LLM_* in .env (Ollama's OpenAI endpoint) and never print the values.
   - rtabmap_odom is present (S1 installed it): confirm that rgbd_odometry exists.
7. LiDAR and gripper: /scan rate, angle range and frame, and the TF tree; the gripper command topic and type; each
   car's /cmd_vel type.
8. Bodies: fill each robot's sensors and topics from what you observed (evidence observed, with the manifest path).
   Add camera_01's depth sensor: topic, type, encoding, camera_info, and hfov from camera_info. Nothing comes from a
   person, nothing is guessed. Whatever is still unknown is listed with the phase that measures it (B3 or B5).

GATE (paste):
- the three topic lists and `fleet.py lint` OK;
- the throughput table, before and after any fix;
- the GPU table and the model latency table;
- the model name set in .env (name only);
- `body_lint.py` with HIVE_FLEET=desktop: the unknowns left, each with the phase that measures it.

NEVER: move a car; change anything on a car beyond a runtime parameter; ask me to measure anything.
```

## Phase B2 — Perception: find anything by name, range and free space from depth (id pasted)

```text
PHASE B2 — Perception: find anything by name, range and free space from depth

TASK: A perception node per camera robot, on the agent machine in the car's domain, turns color + depth into:
- detections for any text query, each with its range and bearing;
- free space ahead;
- a tracker that follows one detection at frame rate.
No colour tables and no taught regions.

LOAD FIRST: B1's DECISIONS lines (topics, throughput fix, depth registration path, GPU);
hive_agent/hive_agent/skills/{vision.py,camera.py,seek.py} (what this replaces);
hive_car_emulator/hive_car_emulator/camera.py (render() already keeps a depth buffer); scripts/{nav_up.sh,
nav_params.py} (the pattern for agent-machine nodes in a car's domain); hive_agent/hive_agent/act/agenticros.py
(ros2_service_call allowlist and ros2_subscribe_once: the instance's way in).

BUILD:
1. hive_agent/hive_agent/perception/ (pure, no ROS):
   - detector.py: open-vocabulary detector; the backend is chosen in step 5.
   - color.py: generic colour naming of a region (dominant named colour and its share). The same table serves every
     robot and arena.
   - depth.py: the median depth of the box's inner 50 %; bearing and xyz in the camera frame from camera_info; the
     floor plane by RANSAC on the depth points.
   - freespace.py: points above floor + 0.03 m and below camera height + 0.05 m give the nearest obstacle per 5° sector,
     plus a corridor clearance for the robot's width.
   - track.py: an OpenCV CSRT or KCF tracker seeded by a detection and re-seeded by the detector every policy seconds.
2. hive_car_stack/perception_node.py, with scripts/perception_up.sh <id> and perception_down.sh:
   - subscribes color, depth (registered per B1) and camera_info; best effort, newest frame only;
   - re-applies B1's runtime parameters at start, logged;
   - publishes /hive/perception/state at 5 Hz as JSON: stamp, fps, frame age, floor fit, sectors, corridor_clear_m;
   - service /hive/perception/detect: query → detections, each with id, label, score, bbox, colour name and share,
     range_m, bearing_deg, xyz_cam, frame stamp, and an image saved under runs/perception/;
   - service /hive/perception/track: start or stop following a detection id; the state then carries its bbox, range
     and bearing at frame rate.
3. Queries:
   - with a colour word ("red box"): the detector runs on the noun phrase, then the colour check runs on each
     detection. A detection passes when its dominant colour matches with a share ≥ policy.
   - without a colour word: the detector alone.
4. Emulator: publish the render's depth (16UC1 mm, on the RealSense topic names) and a depth camera_info. On the laptop
   profile the detector may use backend `emulated_color` (HSV on the emulator's flat colours, labelled emulated in
   every result). The desktop profile refuses it.
5. Detector choice, by measurement:
   - Capture 30+ real frame pairs with B1's path while I move the box and two decoys between frames. You never ask me
     where they are.
   - Run YOLO-World v2, YOLOE and Grounding DINO tiny on "box" (+ the colour check) and on "red box". Record hits,
     false hits and latency on this GPU.
   - Pick by hits, then latency. Write a DECISIONS line with the table.
   - Show me one contact sheet PNG (every frame with its boxes drawn). My yes/no on it is the only labelling.
6. Depth sanity, automatic: the depth of the floor at the bottom rows agrees with the floor-plane fit within 2 %.

GATE:
- laptop: unit tests: colour naming on synthetic patches; the depth median ignores holes; free space on a synthetic
  floor + box; the tracker follows a moving synthetic box. Emulator: the node finds the red block with `emulated_color`,
  and its range matches the depth buffer.
- desktop: the benchmark table; the contact sheet with my yes/no; node fps ≥ 8 and detect latency ≤ 300 ms.

NEVER: per-arena thresholds; a mission reading taught regions; the emulated detector on the desktop.
```

## Phase B3 — Self-calibration and closed-loop moves (camera robots first) (id pasted)

```text
PHASE B3 — Self-calibration and closed-loop moves (camera robots first)

TASK: A robot with a camera, depth and a drive measures its own motion response, and turns and drives by what it sees,
not by time. Results go to robots/<id>.self.yaml together with their raw data. No tape, no "y" answers.

LOAD FIRST: B0 (self_measured, policy.yaml); B1 (topics, registration path); B2 (perception node);
scripts/{measure_deadband.py,car_params.py,car_stack_up.sh}; hive_car_stack/hive_car_stack/{guard_core.py,cmd_guard.py}
(inputs /hive/cmd_vel_timed, /hive/cmd_vel_nav, /hive/cmd_vel_in, precedence, deadman); DECISIONS 2026-11-17 A1 (the
deadband facts) and 2026-11-28 A10 (gains gv, gw estimated online).

BUILD:
1. Visual odometry: rtabmap_odom rgbd_odometry on the agent machine in the car's domain (perception_up.sh starts it),
   from color + registered depth + camera_info. Its state (ok, lost, inliers) goes into /hive/perception/state.
2. hive_car_stack/behavior_node.py, in perception_up's launch:
   - services to start and cancel a behaviour; state at 10 Hz;
   - turn(deg) and drive(m), closed-loop on VO, never slower than the self-measured floor speed, streamed to the
     guard's /hive/cmd_vel_nav (deadman);
   - a depth bumper stops any forward motion when corridor_clear_m < the policy margin + the self-measured coast;
   - VO lost mid-move: stop and report vo_lost;
   - no VO at all: an open-loop timed move at the self-measured rate, labelled open_loop.
3. scripts/calibrate.py <id> is a mission (MISSION REQUEST, then "go"):
   - static: the camera intrinsics (observed); the floor plane height, pitch and roll (self_measured);
   - dynamic, each step ≤ 0.5 s within the policy caps: the sign of +v and of +w (does VO agree?); the turn and the
     straight deadband by a ramp (the first command where VO moves beyond its noise); the gains at two levels each;
     the coast after a stop;
   - it writes the overlay (method, data under runs/calib/<id>/<stamp>/) and refuses to write after a VO dropout;
   - the guard floor, the bumper margin and the behaviours all read the overlay.
4. The instance reaches the behaviour node only through AgenticROS: ros2_service_call (exact name + type on the
   allowlist) and ros2_subscribe_once for its state. Add a `behavior` primitive to body/schema.py (it needs drive +
   camera + depth) and to gen_agenticros_config.py.
5. Before a mission, a calibration older than the policy age, or from another body_digest, reruns by itself inside
   the same MISSION REQUEST.

GATE:
- laptop, emulator with depth on:
  - calibrate recovers the emulator's motor lag and the floor;
  - turn(90) ends within 5° of truth (the harness reads truth);
  - a drive toward a wall stops at the margin.
- desktop, the real cam car on the floor, hand near power:
  - calibrate writes the overlay;
  - turn(±90) and drive(0.5) report the values VO achieved, cross-checked by the camera itself: feature homography yaw
    for turns, depth change to a wall for drives;
  - the bumper stops before a box in the path.
  Paste the overlay and the cross-check table.

NEVER: ask me to measure; write the overlay from commanded values; a forward move with the bumper blind.
```

## Phase B4 — The model drives: agent loop + find_object (id pasted)

```text
PHASE B4 — The model drives: agent loop + find_object

TASK: A goal in words ("find the red box") → the robot explores until it has the object in view, drives up to it and
stops facing it, choosing each next step itself.

LOAD FIRST: hive_agent/hive_agent/llm/client.py (keep choose() for map_area's explore choice);
core/{instance.py,skills.py,report.py}; skills/{base.py,registry.py,seek.py}; scripts/agent_console.py; the B2 and B3
services and state; arena/policy.yaml; $HIVE/backend/hive_exec/fleet_report.py (it drops unknown skills until B7).

BUILD:
1. llm/client.py: call_tools(messages, tools). OpenAI-compatible tool calling, temperature 0, schema-validated
   arguments, one repair, a timeout. Log the model id, latency, tokens and prompt sha, with keys redacted as today.
2. hive_agent/hive_agent/agent/:
   - tools.py builds the tool list from the body's capabilities. Camera + depth + drive gives: look(),
     scan(step_deg), turn(deg), drive(m), explore(heading_deg, max_m), approach(detection_id, stop_m), stop(),
     finish(detection_id), give_up(reason). LiDAR and gripper tools come from the same builder in B5 and B6.
   - safety.py checks every call before it runs: caps; a clear corridor for any forward move; distance from start
     ≤ radius; path ≤ budget; elapsed ≤ budget; fresh perception; VO ok for closed-loop moves.
   - loop.py:
     - the system prompt holds the body summary (capabilities, self_measured values, limits), the goal and the rules
       (one tool per reply; success only through finish);
     - each turn the model gets: the goal, elapsed time vs. budget, the VO pose, the last result, detections for the
       query (bearing, range, colour check), free space by sector, and a visited summary (0.25 m cells and headings
       already scanned, in the VO frame);
     - at most the policy's number of steps.
   - fallback.py: the same tools without a model. It scans; approaches the best detection; otherwise it explores
     toward the most open, least-visited sector. It is used when there is no model or after two invalid replies, and
     is labelled fallback.
3. approach (in the behaviour node): the tracker on the detection; steering on bearing; speed from range; a stop at
   stop_m by depth. A lost target: stop, detect once more, else target_lost.
4. skills/find_object.py, the ExecuteSkill skill `find_object` with params {query, stop_m?}:
   - runs the loop;
   - verifier: the car is stationary; a fresh detection passes the query (colour check included);
     range ≤ stop_m + tol; |bearing| ≤ tol;
   - result: {found, object {query, label, range_m, bearing_deg, xy_odom, image_ref, detector}, steps,
     source model|fallback}, plus an object_seen observation with new keys only;
   - registered for any body with camera + depth + drive (registry.py).
5. scripts/agent_console.py:
   - free text → the robot's goal: find_object for "find / look for / where is …"; anything else runs the loop with
     the text as its goal and the tools as its only actions;
   - one MISSION REQUEST, then "go";
   - prints every step live (tool, args, result);
   - "stop" or Ctrl+C cancels and stops the car.

GATE:
- laptop: loop unit tests with a scripted fake model refuse: a call outside the tool list; a forward move into a
  blocked corridor; finish without a passing verifier (the loop then continues). Emulator smoke: a box behind a wall,
  out of the first view → found, once with the model and once with fallback.
- desktop, the real cam car, hand near power:
  - 5 runs, car and box placed anywhere by me, the box out of first view in ≥ 3 of them: found, and stopped facing
    it (the verifier image plus my yes/no), with steps and time per run;
  - one run with only a green box: it ends not found within budget without touching anything.
  Paste the console transcripts.

NEVER: a fixed search script presented as the model; "found" from a stale frame; asking me where the box is.
```

## Phase B4.1 — Endpoint chain: ARC's free gpt-oss-120b first, switch instead of waiting (id pasted)

```text
PHASE B4.1 — Endpoint chain: ARC's free gpt-oss-120b first, switch instead of waiting

TASK: The agent's model calls go to an ordered chain of OpenAI-compatible endpoints. The first is ARC's LLM API
(free for VT students; gpt-oss-120b, the model B4's prompts were tuned on; published limits are 10 requests in
flight per model, 20 per user, 8,000 output tokens per non-streaming call, no token caps). A long rate-limit wait,
a 5xx, a timeout or a refused connection moves the call to the next endpoint at once instead of parking the car.
Every endpoint is measured before it is trusted.

WHERE: the B4 worktree (~/hive_ws/wt/agent-b4, branch b4/agent-loop), after gate run 17 has ended.

LOAD FIRST: hive_agent/hive_agent/llm/client.py (load_config, http_json, RateLimited, _send, choose, call_tools,
_record_tool); hive_agent/test/{test_llm_client.py,test_llm_tools.py}; scripts/llm_probe.py and
scripts/tests/test_llm_probe.py; .env.example; arena/policy.yaml (agent.*); the 2026-12-04 B4 DECISIONS lines on
429 waits and agent.llm_timeout_s; https://docs.arc.vt.edu/ai/011_llm_api_arc_vt_edu.html.

BUILD:
1. Config. HIVE_AGENT_LLM_ENDPOINTS (process environment first, then .env) is a JSON list, in order, of
   {name, base_url, model, key_env, extra_body?, tool_choice?: "required" | "auto"}. key_env names the variable that
   holds that endpoint's key ("" for none). When it is unset, the existing HIVE_AGENT_LLM_BASE_URL / _MODEL /
   _API_KEY / _EXTRA_BODY settings are a one-endpoint chain named "default": nothing that works today changes. Every
   check load_config makes today (URL, no credentials in the URL, a bearer-safe key, extra_body not setting owned
   keys) applies per endpoint; a malformed entry refuses the whole chain naming the entry, never its key.
2. Switching, per call (call_tools and choose share it):
   - a 429 naming a wait <= agent.llm_wait_max_s (new policy, 5 s, with its why): wait and send again to the same
     endpoint, as today;
   - a 429 naming a longer wait or none, HTTP 5xx, a timeout, a refused connection: that endpoint cools down for the
     named wait (else a 60 s constant in client.py: a transport bound, not a physical value) and the call goes to
     the next endpoint at once;
   - an invalid reply (no call, unknown tool, bad arguments) never switches: it is the model's answer and keeps
     today's repair, then the fallback;
   - every endpoint cooling or failed within the call's time: the call is invalid, as today (the loop's fallback).
   tool_choice "auto" (for an endpoint that rejects "required") keeps the same validation: a reply without exactly
   one listed call is invalid.
3. Logs: every llm_call line and every agent_step's llm meta gain "endpoint" (its name) next to the model id the
   endpoint reported. Keys stay redacted as today.
4. Probe: scripts/llm_probe.py --chain [--n 10]. For each endpoint: GET /models (print the ids, so .env names the
   exact one), then n tool calls built with the agent loop's own system_prompt() and observation() on the test
   fixture world (agent_fakes) and the camera tool list, so the prompt size and the tools are the real ones. One row
   per endpoint: valid replies / n, latency p50 / p90, prompt / completion / cached tokens (p50), errors. Never print
   a key.
5. .env.example: the chain with ARC first (https://llm-api.arc.vt.edu/api/v1, key_env HIVE_LLM_KEY_ARC), HokieAI
   second (key_env HIVE_LLM_KEY_HOKIEAI; base URL from my HokieAI API page), the current Groq entry third; on the
   desktop profile the local Ollama last (http://127.0.0.1:11434/v1, qwen3:8b, extra_body {"reasoning_effort":
   "none"}). I put the keys in .env myself. If HokieAI's API is not OpenAI-compatible /chat/completions with bearer
   auth, leave it out of the chain and write why in DECISIONS.
6. DECISIONS: one line per non-obvious choice (the cooldown constant, the 5 s policy, the ARC model id chosen).

GATE (laptop, paste):
- unit tests, each shown failing first: a long 429 moves to the next endpoint without waiting; a short one waits on
  the same endpoint; a 5xx and a timeout move; an invalid reply does not move; a chain with every endpoint cooling
  ends invalid; a malformed entry names itself, not its key; the old one-endpoint .env still loads;
- `scripts/llm_probe.py --chain` with my keys: the table, ARC's /models ids, the id chosen;
- one `agent_console.py camera_01` find on the emulator with the chain: its steps name endpoint "arc";
- the full suite green; the rule-7 grep empty. Commit, push b4/agent-loop.

NEVER: print or log a key; wait out a long 429 with the car parked; switch endpoints on an invalid reply; label a
step answered by another endpoint's model as gpt-oss-120b.
```
