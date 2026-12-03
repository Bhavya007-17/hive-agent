# The camera car on its own (A13)

camera_01 has a camera and a guarded base, but no pose (localization none), no gripper and no lidar. A13 adds two
skills that steer by the camera alone (search_object and approach_object). It also adds the camera pose epoch, which
invalidates post-relative camera teach once the car has moved. Finally, an operator console (scripts/agent_console.py)
maps a typed request to one option from a closed list. The Executive is not involved: Hive's catalog has neither
skill, and its fleet_report.py drops unknown skills. This note was written before the code, as the phase asks.

## 1. The option list a request can map to

The console builds the list for one robot from that robot's fleet report (ready / code / reason per skill, the areas
list) and the arena's labels at the moment the request is typed. Unready options stay in the list with their code, so
a reply can say why.

| option id | steps sent to /<robot>/execute_skill | one per |
|---|---|---|
| `search_<label>` | search_object {label} | label of perception.inspect_area.labels |
| `approach_<label>` | approach_object {label} | label (not ready approach_untaught while the stop is untaught) |
| `find_approach_<label>` | search_object {label}, then approach_object {label} | label |
| `inspect_<area>_<label>` | inspect_area {area_id, object_query {label}} | taught area (report list `areas`) x label |
| `capture_<area>` | capture_image {area_id} | taught area |
| `none` | nothing | always present: "this car can't do that" |

- **The model.** LlmClient.choose(prompt "command") sees the request, the options (id + description with readiness)
  and the body facts, and returns one id of the list. The option's steps come from the console's own table. An id the
  table does not hold is never sent; the LLM client already refuses it and falls back.
- **The deterministic fallback.** This is used with no key, and on any invalid answer. It is checked in this order on
  the lower-cased request:
  1. find / look for / where is together with drive up to / approach → `find_approach_<label>`.
  2. drive up to / approach / go to it → `approach_<label>`. The label is the colour named in the request, else the
     last label search found in this console ("it"). If there is none → `none`.
  3. find / look for / where is → `search_<label>`.
  4. is there / check → `inspect_<area>_<label>`. The area comes from its words (work area → work_area).
  5. picture / photo → `capture_<area>`.
  6. Anything else, or a missing label or area → `none`.

  A label is named by its colour word (red → red_block, "box" / "block" / "cube" alike). Rule 2 matches only the
  phrase "go to it", so "go to the drop-off zone" is `none`.
- **What `none` prints.** It prints the body fact that rules the request out, found by keyword: pick / grab / place /
  drop → no gripper (no gripper_set primitive); go to / navigate / drive to → localization none (no pose, so no place
  to go to); map / scan → no lidar sensor. With no keyword it prints all three facts. Nothing is sent.
- **The desktop profile.** Before an option that moves (search / approach / find_approach) the console prints
  `MOTION REQUEST: <robot> <option> v<=<v> m/s w<=<w> rad/s <bound> s` and sends the option only after the line "go".
- **Running and logging.** Each step is a goal through skill_goal.py's path: a /hive/fleet_control reset opens the run,
  then ExecuteSkill. The console stops at the first step that does not succeed. Ctrl+C or the line "stop" cancels the
  running goal. Every turn is logged to runs/console/<stamp>.jsonl: request, options, choice, steps, outcomes, image
  refs.

## 2. search_object(label): the loop and its stop rules

**Precheck** (acceptance, cached health only). It refuses when any of these fails:
- the label has a colour profile on this profile (else not_observable);
- camera.hfov_deg and the turn deadband facts are known (else not_ready; never a default number);
- the camera is fresh (else SENSOR_STALE);
- the guard is idle (the car is stationary: override → manual_override, any other mode or unknown → not_ready);
- no observer lease is held.

**Loop.** Each look is a snapshot taken after the last move's end + TIMED_MOVE_SETTLE_S + settle_s. The snapshot is a
one-shot subscribe, so it is newer than the move. It must be byte-distinct from every earlier frame of the attempt;
a repeat means the camera is frozen, which gives SENSOR_STALE. Each look finds the label's whole-frame blobs
(vision.find_blobs, polygon = the frame, min_blob_px).

| blobs seen | action |
|---|---|
| exactly 1, \|cx - (W-1)/2\| <= center_tol_px | **succeeded** {label, found: true, bearing_rad, center_err_px, bottom_row, image_ref, swept_deg_commanded}, plus an observation object_seen {label, bearing_rad, center_err_px, bottom_row, image_ref} with no location_id and no arena xy |
| exactly 1, off centre | turn toward it: w = ±w_floor, duration = clamp(\|bearing\| / (w_floor x ratio), MIN_MOVE_S, turn_max_s). The ratio is learned per turn from the bearing change actually seen, as in pick. At most max_center_steps such turns, then failed aborted |
| 2 or more | **failed ambiguous_object** (no further motion) |
| 0 | one sweep turn: step_deg at w_floor, duration = step_deg / w_floor (commanded, not measured), then look again. After max_steps sweeps → **failed object_not_present** {swept_deg_commanded} |

- **Stale camera.** A stale camera before any move is failed SENSOR_STALE. After a move it is **uncertain SENSOR_STALE**,
  because the car has moved and nothing was seen.
- **Motion.** v is always 0, so there is never a forward move.
- **Bearing.** bearing_rad = -atan((cx - (W-1)/2) / f) with f = (W/2) / tan(hfov/2); a positive value is left (CCW),
  as in ROS. It is camera-relative.
- **The defaults.** step_deg 45 is below hfov 69, so sweeps overlap. max_steps 16 is two commanded turns. On the
  emulator a 45° sweep at the floor rate turns about half its command (the motor lag of a 0.58 s turn; the pilot of
  2026-12-02 logged turn ratios 0.50-0.64, and 8 sweeps covered about 190°), so 16 is about one achieved turn. The
  real car's ratio is measured in CAM.

## 3. approach_object(label): the loop and its stop rules

**Precheck.** It needs everything search needs, plus:
- a taught stop for this robot's camera (teach.approaches.<robot>, on this sensor/topic/size), else not_ready
  approach_untaught;
- the straight deadband facts.

**First look.** The first look of the attempt is the gate:
- exactly one blob → the loop starts;
- two or more → failed ambiguous_object;
- none → failed object_not_present.

Either failure happens with no motion at all.

**Loop.** Each iteration takes a fresh look (as in search), then decides:

| condition (row_err = stop_row - bottom_row; e = centre error) | action |
|---|---|
| 0 blobs | stop (the `stop` primitive, through the guard) → **failed target_lost**. A lost blob never gets another step |
| 2 or more blobs | stop → **failed ambiguous_object** |
| blob touching the bottom edge, or row_err < -tol_past | **failed overshoot** |
| \|e\| > center_tol_px | turn step toward it (as in search) |
| row_err <= tol_before | the stop: go to verify |
| otherwise | forward step: v = v_floor, duration = clamp(step_s x row_err / slow_px, min_step_s, step_s) |

- **The bounds.** max_steps iterations or max_elapsed_s → stop → **failed aborted**.
- **Verify.** Wait for the guard to be idle, so the car is stationary. Take one more fresh look; it must hold exactly
  one blob with bottom_row in [stop_row - tol_before, stop_row + tol_past] and |e| <= center_tol_px. Then the outcome
  is **succeeded** {label, reached: true, bottom_row, center_err_px, stop_row, standoff_m, image_ref}. Past
  stop_row + tol_past it is **failed overshoot**. Short, or off centre, sends the loop round again (within max_steps).
- **Cancel.** The instance's safety stop runs (estop + a zero timed move through the guard), so the outcome is
  **canceled**.
- **No effect is marked.** Like navigate_to, the car moves but holds nothing, so a cancel stays canceled, not
  canceled_after_effect.

The stop row comes from `hive-agent teach approach <robot> --standoff-m d`:
- The operator sets an object of a profiled colour with its near edge d m ahead of the car's front, centred.
- The teach takes a snapshot and finds exactly one blob of any profiled label.
- It stores {stop_row = the blob's bottom row, standoff_m d, label, image}, with evidence emulated (laptop) or observed
  (desktop).
- The stop row depends only on how the camera is mounted, so it carries no epoch.
- The bottom row must lie above the frame's last row by at least tol_past + 1 pixels. Otherwise the stop could not be
  verified.

## 4. Everything the camera pose epoch invalidates

**The epoch.** It is a token `<UTC stamp>-<6 hex>` stored in `runs/camera_pose/<profile>/<robot>.json`, which every
instance and tool on this machine reads.
- **What bumps it.** The agent's own motion primitives of a body with a camera sensor bump it before they are sent: a
  timed_move with v or w non-zero, and nav_goal.
- **What does not.** The safety stop's zero move and estop.
- **What it does not see.** Teleop, a hand move, and an emulator set_pose. After any of those the operator runs
  camera-home.
- **An unknown epoch** (no file, unreadable) holds for nothing.

Teach that depends on where the camera stands records `camera_epoch` when it is taught (the current one, created if
none):

| teach | from another epoch, or with no camera_epoch (taught before A13) |
|---|---|
| areas (polygon_px) of the robot's camera | inspect_area and capture_image are refused at precheck with camera_moved. The fleet report shows both as ready false camera_moved when no taught area of the robot is of the current epoch. The area lists still list what is taught |
| the floor homography (teach.floors) | inspect_area gives no arena xy (no xy_m) |
| A11's peer verification through that camera (pick / place via the source's area and floor) | pick is refused with camera_moved, and place with place_unverifiable. If the epoch changes during an attempt, a frame after the effect gives an uncertain outcome. It is never guessed |

**Not invalidated:**
- the approach stop teach (a mount property);
- search_object, approach_object and the console's own state.

**camera-home: `operator_tools.py camera-home <robot>`.** This is the only way back.
- **The reference.** It is the image of the newest taught entry of the robot that carries a camera_epoch (areas and
  floor). Its sha256 is checked.
- **The match.** It takes a fresh snapshot and matches it against the reference with ORB (2000 features), a ratio test
  of 0.75, and a RANSAC homography at 3 px.
- **The offset.** It is the 90th percentile of the inlier matches' pixel displacement.
- **PASS.** When inliers >= min_matches and offset <= max_offset_px, it restores that entry's epoch.
- **REFUSED.** Otherwise it refuses and prints the measured offset and inliers.
- **Entries of other epochs** stay camera_moved until they are taught again.

## 5. Policy (perception.*) and starting values

| section | key | laptop starting value | why |
|---|---|---|---|
| search_object | min_blob_px | 30 | a 5 cm block 3.5 m away is about 6x6 px |
| | center_tol_px | 20 (pilot) | the shortest commanded turn (MIN_MOVE_S at w_floor 1.4764) is about 4.2°, about 34 px |
| | step_deg / max_steps | 45 / 16 (pilot) | two commanded turns, about one achieved on the emulator |
| | max_center_steps | 6 | |
| | turn_max_s / settle_s | 1.0 / 0.3 | |
| approach_object | min_blob_px, center_tol_px, turn_max_s, settle_s | as search | |
| | stop_tol_before_px / stop_tol_past_px | 8 / 8 (pilot) | about 4.6 px/cm at d = 0.30 m |
| | step_s / slow_px / min_step_s | 0.4 / 40 / 0.05 | a step of at most 6 cm at v_floor 0.15; shorter only within 40 px of the stop row (DECISIONS: 120 slowed every step from 0.8 m) |
| | max_steps / max_elapsed_s | 100 / 150 (pilot) | 40 ran out 1.07 m into a 1.45 m approach (about 2.7 cm a step with the centring turns); 100 reach about 2 m |
| camera_home | max_offset_px / min_matches | 4.0 / 25 | offline pilot on the emulator renderer: an exact re-pose gives 0.9-1.7 px with 49-59 inliers; 2 cm along the view axis gives 2.8-5.0 px; 1 cm lateral 5.3-8.6 px; 0.5° yaw 5.9-6.3 px; 10 cm lateral 32-54 px with 9-18 inliers |

There is no arena.desktop.yaml yet (Phase D creates it). The desktop starting values are the laptop values above,
reviewed in the CAM session. Until the real body's camera.hfov_deg and deadband facts are measured (both null today),
both skills are not_ready on desktop.
