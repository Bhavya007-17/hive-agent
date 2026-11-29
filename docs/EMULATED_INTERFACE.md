# Emulated car interfaces (Phase A0E)

What `hive_car_emulator` reproduces for each car, written before the emulator was coded. Every line
says where the fact comes from. "ASSUMED" means nobody has read or measured it on a car: the value
lives in `robots/<id>.emulated.yaml`, is only valid on the laptop, and Phase D0 replaces it.

## Sources

| Name | Where | Pin |
|---|---|---|
| lid-bot-ws | `knowledge/cache/lid-bot-ws` (read-only clone) | `87ba556ebeef13a058d1f2f0b5998de6a105ece0` |
| sllidar_ros2 | `knowledge/cache/sllidar_ros2` (read-only clone) | `34300099fadfc772965962dec837bf436706188f`: upstream HEAD on 2026-11-14. The commit on the car is unknown. |
| hive | `~/hive_ws/src/hive` | `ec1df83` |
| plan | `docs/FABLE_PROMPTS.md`, Phase A0E | pasted text |

Only the LiDAR car has a repo in `knowledge/cache`. The camera car and the gripper car are known
from the Hive app's presets and the plan; everything else about them is inferred or ASSUMED.

## Drive: all three cars

The real chain is `cmd_vel` -> `motor_commands` (Python, on the car's computer) -> USB serial ->
ESP (`motor_logic.ino`) -> motor driver. The emulator copies the arithmetic and the failure modes.

| Fact | Value | Source |
|---|---|---|
| Command topic | `/cmd_vel`, `geometry_msgs/msg/Twist` | lid-bot-ws `src/esp_bridge/esp_bridge/motor_commands.py:16-21`; hive `src/App.jsx:29,42,55` |
| Subscriber | node `motor_commands`, default QoS, depth 10 | motor_commands.py:13, :16-21 |
| Fields used | `linear.x`, `angular.z` only | motor_commands.py:30-31 |
| Wheel speeds | `left = v - w * 0.2032 / 2`, `right = v + w * 0.2032 / 2` | motor_commands.py:32-36 |
| PWM | `min(int(abs(v_wheel) / 0.5 * 255), 255)` | motor_commands.py:48-49 |
| Direction bit | `0 if v_wheel < 0 else 1` (1 = forward) | motor_commands.py:43-44 |
| Serial line | `"{l_pwm},{l_dir},{r_pwm},{r_dir}\n"` at 9600 baud | motor_commands.py:51-52 |
| ESP | parses 4 ints; PWM 0 stops that side, else sets direction and PWM; replies `OK` / `ERR` | motor_logic.ino:5-33, :42-57 |

Quirks the emulator keeps, because the real car has them:

1. **The car holds the last command.** The ESP acts only when a serial line arrives
   (motor_logic.ino:42-57) and the bridge writes only inside the `cmd_vel` callback
   (motor_commands.py:29-52). No timeout exists anywhere. One `{linear.x: 0.3}` drives until another
   message arrives. A dropped link leaves the car driving.
2. **Small commands do nothing.** `{linear.x: 0.05}` is PWM 25. A real geared DC motor does not start
   at that duty. The threshold (`drive.pwm_start`) is ASSUMED per car (58 to 62). Consequence the
   emulator does not hide: Hive's manual "rotate" button (`angular.z = 1.0`, hive
   `backend/server.py:26-27`) gives PWM 51 on each wheel, which is below the assumed threshold.
3. **Commanded speed is not real speed.** The bridge assumes 0.5 m/s at PWM 255
   (motor_commands.py:47-49). The emulated wheel speed is an ASSUMED linear model with a dead band, a
   top speed that is not 0.5, a first-order lag and a few percent left/right difference, so the car
   curves when told to go straight.
4. **Speed saturates.** Anything at or above 0.5 m/s per wheel is PWM 255.
5. **A non-finite command kills the bridge.** `int(nan)` and `int(inf)` raise inside the callback
   (motor_commands.py:48-49); the exception leaves `rclpy.spin`, and `main` destroys the node
   (motor_commands.py:68-77). The `/cmd_vel` subscriber disappears and the ESP keeps the last PWM.
   The emulator does the same: the bridge of that car is gone until the world is reset.
6. **No odometry, no encoders, no `/tf`.** None of the sources publishes them. The emulator publishes none.

Not known for camera_01 and gripper_01: whether they run this same bridge. The plan says "DRIVE (all
three cars)", so their drive facts are filed as inferred from lid-bot-ws.

## lidar_01 (domain 92, rosbridge 9092)

| Direction | Topic | Type | Node | Source |
|---|---|---|---|---|
| subscribes | `/cmd_vel` | `geometry_msgs/msg/Twist` | `motor_commands` | above |
| publishes | `/ros_data` | `std_msgs/msg/String` | `motor_commands` | motor_commands.py:24, :55-57 |
| publishes | `/esp_data` | `std_msgs/msg/String` | `motor_commands` | motor_commands.py:23, :60-64 |
| publishes | `/scan` | `sensor_msgs/msg/LaserScan` | `sllidar_node` | sllidar_ros2 `src/sllidar_node.cpp:62`; hive `src/App.jsx:43` |
| services | `/start_motor`, `/stop_motor` | `std_srvs/srv/Empty` | `sllidar_node` | sllidar_node.cpp:303-306 |

`/ros_data` carries the serial line that was just written, including its trailing newline, once per
`cmd_vel` message. `/esp_data` is read with a non-blocking check right after the write
(motor_commands.py:60), at 9600 baud, so the reply to the current line cannot be there yet: each
callback publishes at most one earlier reply. The emulator publishes nothing on the first command and
the `OK` of the previous command on each later one (inferred from the code, not observed).

`/scan`, as published by `sllidar_node` with the A1 launch file the car's bringup includes
(lid-bot-ws `src/robot_bringup/launch/start_rc.launch.py:33-45`, `scan_mode: Standard`):

| Field | Value | Source |
|---|---|---|
| `header.frame_id` | `laser` | sllidar_ros2 `launch/view_sllidar_a1_launch.py:17` |
| QoS | reliable, keep last 10 | sllidar_node.cpp:62 |
| beams | 360 | angle compensation on (launch :19), sllidar_node.cpp:374; inferred for the A1 |
| `angle_min`, `angle_max` | -pi, +pi | sllidar_node.cpp:216-219 with 0 and 360 degrees from :369-370 |
| `angle_increment` | `2*pi / 359` | sllidar_node.cpp:224 |
| index order | lidar angle `a` (clockwise) lands at index `359 - int(a)` | sllidar_node.cpp:233, :244-251 |
| no return | `+inf`, intensity 0 | sllidar_node.cpp:246-247 |
| `range_max` | 12.0 | plan; the driver takes it from the scan mode (sllidar_node.cpp:229, :346) |
| `range_min` | 0.15 | plan. CONFLICT: upstream sets 0.05 (sllidar_node.cpp:228). Phase D0 decides. |
| rate | about 7 Hz | plan |
| `scan_time`, `time_increment` | one revolution, and that divided by 359 | sllidar_node.cpp:226-227 |

A driver effect the emulator reproduces: the driver bins each laser sample into `int(angle)` and
leaves untouched bins at zero, which are published as `+inf` (sllidar_node.cpp:372-392). With an
ASSUMED 2000 samples per second at about 7 revolutions per second, roughly a quarter of the 360 bins
are empty in every scan, in a regular pattern. The plan asks for "a few dropouts"; this is more, on
purpose, because code that only met a few would break on the car. The ASSUMED sample rate is one
number in `robots/lidar_01.emulated.yaml`.

ASSUMED for lidar_01: where the lidar sits on the car and which way its zero points (emulated:
on the axle midpoint, zero toward the front, so the front of the car is at angle pi of frame
`laser`), range noise 1.5 cm, 1 % extra dropouts, minimum detection distance 0.15 m.

Not emulated: the launch file also starts `rviz2` and `teleop_twist_keyboard` in an `xterm`
(start_rc.launch.py:18-23, sllidar launch). When that teleop runs it is a second `/cmd_vel`
publisher on the car itself. The emulator shows a second publisher only through the
`manual_publisher` fault.

## camera_01 (domain 91, rosbridge 9091)

| Direction | Topic | Type | Source |
|---|---|---|---|
| subscribes | `/cmd_vel` | `geometry_msgs/msg/Twist` | hive `src/App.jsx:29` |
| publishes | `/camera/camera/color/image_raw` | `sensor_msgs/msg/Image` | hive `src/fleet/presets.jsx:28` (the "Camera RC Car" preset; `/camera/raw` before Phase A9); `fleet.laptop.yaml` can name another topic |

Everything else is ASSUMED: 640x480 at about 5 Hz (plan), `rgb8`, frame id `camera`, node name,
QoS (reliable, depth 10), field of view 69 degrees, camera 12 cm above the floor, 10 cm ahead of the
axle, tilted 12 degrees down. Whether this car's bridge publishes `/ros_data` and `/esp_data` is
unknown; the emulator does not publish them here.

## gripper_01 (domain 93, rosbridge 9093)

| Direction | Topic | Type | Source |
|---|---|---|---|
| subscribes | `/cmd_vel` | `geometry_msgs/msg/Twist` | hive `src/App.jsx:55` |
| subscribes | `/gripper_open` | `std_msgs/msg/Bool`, `true` = open, `false` = close | hive `backend/server.py:32-33`; plan |

No gripper feedback topic exists (plan), so the emulator publishes none: an agent cannot read
whether the jaws closed or whether a block is held.

CONFLICT inside hive: the "Gripper RC Car" preset lists `/gripper_command` (`std_msgs/msg/String`,
hive `src/App.jsx:56`) while the backend publishes `/gripper_open` Bool. The plan names
`/gripper_open`; the emulator follows the plan and the backend.

ASSUMED: jaw region (8 cm deep, 9 cm wide, in front of the body), 0.4 s from command to jaw
movement, jaws open at power-up, node name, QoS. `/ros_data` and `/esp_data`: unknown, not published.

## What exists in every car domain but is not the car

`/rosout` and `/parameter_events` (every ROS 2 node), and the topics of the per-car rosbridge
(`/client_count`, `/connected_clients`) once `scripts/emulators_up.sh` has started it. On the desktop
the same rosbridge runs on the agent machine in the car's domain.

## Known differences from a real car

- Every node of a car is a Python (rclpy) node in one shared process. Each carries its own `/rosout`
  publisher with rcl's QoS, so the graph looks as it does with one process per node; the emulator
  publishes nothing on it.
- After a non-finite `/cmd_vel` the bridge loses its `/cmd_vel` subscriber and its debug publishers,
  but the node itself (`/parameter_events`, parameter services) stays on the graph. On the real car
  the whole node is destroyed.
- `sllidar_node` is a C++ node on the real car; its parameters are not emulated.

Phase D0 diffs `knowledge/emulated/<robot_id>.json` against `knowledge/observed/<robot_id>.json`
(`scripts/interface_manifest.py diff`) and replaces what is ASSUMED here.

## What the emulator adds that no car has

A control channel in ROS domain 99 (obstacles, blocks, reset, truth, faults). It is for test scripts.
No rosbridge is started in domain 99, and nothing under `hive_agent/` or `hive_car_stack/` may name it.

Node `emulator_control`; `std_msgs/msg/String` topics carrying one JSON object each: `/emu/request`
(`{"id": "<unique>", "op": "<name>", ...}`), `/emu/reply` (`{"id", "ok": true, "result"}` or
`{"id", "ok": false, "error"}`), `/emu/truth` (the truth object, 20 Hz). From the shell:
`scripts/emu_ctl.py`; from Python: `hive_car_emulator.control_client.EmulatorControl`.

| op | arguments | effect |
|---|---|---|
| `ping` | | car ids, simulated time, pid |
| `truth` | | the truth object, once: true poses, wheel speeds and commands, blocks, attachments, faults, bridge state |
| `reset` | | start poses, arena obstacles and blocks, motors off, faults cleared, dead bridges back |
| `add_obstacle` / `remove_obstacle` | `obstacle` (arena dict) / `obstacle_id` | refused when it would overlap something |
| `place_block` / `remove_block` | `block` (arena dict) / `block_id` | refused when it would overlap something |
| `set_pose` | `car`, `x`, `y`, `yaw` | teleports a car and the block it holds |
| `fault` | `name` + the fault's arguments | starts a fault; `duration_s` is simulated seconds |
| `clear_faults` | | ends every fault |

| fault | arguments | what the car does |
|---|---|---|
| `scan_stale` | `duration_s`, optional `car` | the lidar publishes nothing |
| `camera_blackout` | `duration_s`, optional `car` | the camera publishes all-black frames at its usual rate |
| `link_drop` | `car`, `duration_s`, optional `outbound` | incoming `/cmd_vel` and gripper messages are ignored: the car keeps its last command. With `outbound` its sensor topics go silent too |
| `manual_publisher` | `car`, optional `duration_s`, `twist` | a second `/cmd_vel` publisher appears from a node named `_ros2cli_<digits>`, as the Hive app connecting; with `twist` it publishes that message once |
| `gripper_stuck` | `duration_s`, optional `car` | gripper commands arrive but the jaws do not move: an open or close is dropped, the jaws stay as they are, a held block stays held (A11: a close that grasps nothing, an open that releases nothing) |
