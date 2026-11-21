# Add a robot

The steps taken in Phase A5 to embody `sim_amr_01`, the synapse_sim 2-wheel AMR (2D lidar, RGB-D camera) in Gazebo
Harmonic. It is a simulated robot, not hardware. The steps changed data and scripts only, apart from one fix to the
core (see "Before" below). Profile: laptop (`HIVE_FLEET=laptop`). Every command runs from the repo root.

## Before: what the core could not do

The knowledge layer read no SDF, URDF/xacro or ros_gz_bridge YAML, so the robot's declared facts had no extracted
fact to match. That was a generality bug. It was fixed in its own commit, with tests, before any robot data was
written: `fb738d9 fix: index robot code in SDF, URDF/xacro and ros_gz_bridge files and in a repo subtree`. The fix
also added the fleet repo key `path`. A second commit, `83b1a9c`, added a robot kind to the fleet scripts:
`sim: true`, `scripts/sim_up.sh` / `sim_down.sh`, `scripts/build_ws.sh sim` and `scripts/skill_goal.py`.

## 1. Run the robot headless in its own domain

```bash
scripts/build_ws.sh sim     # builds synapse_sim from $SYNAPSE (~/hive_ws/ext/synapse) into ~/hive_ws/install
```

The launch that works in WSL2 is synapse_sim's own: `ros2 launch synapse_sim sim_amr.launch.py gui:=false`. With
`gui:=false` it runs `gz sim -r -s --headless-rendering`. The robot's domain is 50, with `GZ_IP=127.0.0.1` and
`GZ_PARTITION=sim_amr_01`. Gazebo renders the sensors in software there (EGL_MESA_device_software).

## 2. Fleet entries, both profiles

Add the robot to `fleet.laptop.yaml` with:

- `id: sim_amr_01`
- `ip: 127.0.0.1`
- `domain_id: 50`
- `rosbridge_port: 9094`
- `emulated: false`
- `sim: true`
- `repos`: one entry, with `name: synapse`, the `url`, the `$SYNAPSE` commit `6f7b7840...`, `role: car` and
  `path: ros2_ws/src/synapse_sim`

Add the same entry to `fleet.desktop.yaml`, with `ip: null` and `placeholder: true`.

```bash
python3 scripts/fleet.py lint
```

The tests that pin the real fleet files also changed for the fourth robot: `test_fleet.py`, `test_body.py`,
`test_gen_agenticros_config.py`, `test_rosbridge_probe.py` and `test_a1_checks.py`. For `test_a1_checks.py`,
`a1_checks.py` drives emulated cars only.

## 3. Index the robot's code

```bash
.venv/bin/python knowledge/fetch.py --robot sim_amr_01     # clone at the pin into knowledge/cache/sim_amr_01/synapse
scripts/hive-agent index sim_amr_01                        # 931 facts, 96 chunks; 1 gap: synapse_arm/model.sdf does not parse
```

Only the `path` subtree is extracted and chunked.

## 4. The body file, from the extracted facts

Write `robots/sim_amr_01.yaml`. Each declared fact cites `synapse:<repo path>:<line>` and quotes the text there:

- `models/synapse_amr/model.sdf`: sensor geometry, `wheel_separation`, frames
- `config/amr_bridge.yaml`: the ROS topics and types
- `launch/sim_amr.launch.py`: the bridge node

The sensor `rate_hz` values are inferred from what this laptop delivers (lidar 3.0 Hz, camera 7.5 Hz), not from the
model's `update_rate`; the note says why. Every fact not found stays `unknown`. The skills are `scan_route` (lidar),
`capture_image` and `inspect_area` (camera), with `agenticros.kind: amr`.

```bash
.venv/bin/python scripts/body.py lint            # citations and quoted text
.venv/bin/python scripts/body_lint.py sim_amr_01 # 21 declared facts match the extracted code facts
```

## 5. AgenticROS config

```bash
.venv/bin/python scripts/gen_agenticros_config.py           # wrote agenticros/configs/laptop/sim_amr_01.json
.venv/bin/python scripts/gen_agenticros_config.py --check   # CONFIG CHECK: OK (4 checked, 0 skipped)
```

## 6. Start the robot, then its guard and its instance

```bash
scripts/sim_up.sh sim_amr_01 synapse_sim sim_amr.launch.py gui:=false   # SIM: UP (rosbridge 127.0.0.1:9094)
scripts/fleet_up.sh                                                     # FLEET: UP
```

`fleet_up.sh` starts the emulators for the emulated cars only, then one cmd guard per robot (the sim robot's in
domain 50, with no deadband floor because its deadband is unknown), the Hive side, and one instance per robot.

## 7. Teach a route and an area on the robot's sensors

```bash
scripts/hive-agent teach --root "$PWD" route sim_amr_01 pickup_corridor --plot-only
scripts/hive-agent teach --root "$PWD" route sim_amr_01 pickup_corridor --bearing -20 20 --distance 0.5 3.0
scripts/hive-agent teach --root "$PWD" area sim_amr_01 work_area --snapshot-only
scripts/hive-agent teach --root "$PWD" area sim_amr_01 work_area \
    --snapshot runs/teach/laptop/sim_amr_01/<snapshot>.png --polygon "0,290 639,290 639,479 0,479"
.venv/bin/python scripts/arena.py lint
```

## 8. Skills through a direct action client (SIM)

```bash
ROS_DOMAIN_ID=77 .venv/bin/python scripts/skill_goal.py sim_amr_01 scan_route '{"route_id": "pickup_corridor"}'
ROS_DOMAIN_ID=77 .venv/bin/python scripts/skill_goal.py sim_amr_01 capture_image '{"area_id": "work_area"}'
```

The blocked case uses test scripts only. Spawn a box in the corridor:

```bash
gz service -s /world/synapse_indoor/create
```

`GZ_IP=127.0.0.1` and `GZ_PARTITION=sim_amr_01` must be set. With the box there, `scan_route` returns `blocked`.
Remove it with `/world/synapse_indoor/remove`, and `scan_route` returns `clear` again. The Executive's closed robot
vocabulary does not know this robot.

## 9. Transport conformance

```bash
scripts/fleet_down.sh && scripts/fleet_up.sh --conformance
CHECK_ROBOTS=sim_amr_01,lidar_01,gripper_01 node scripts/check_real.mjs --via core   # 8/8
CHECK_ROBOTS=camera_01,sim_amr_01,gripper_01 node scripts/check_real.mjs --via core  # 8/8
CHECK_ROBOTS=camera_01,lidar_01,sim_amr_01 node scripts/check_real.mjs --via core    # 8/8
```

## 10. Stop

```bash
scripts/fleet_down.sh
scripts/sim_down.sh
```
