# TRACKING — a sensorless car localized by another car's LiDAR (phase A10)

gripper_01 has no sensor of its own. lidar_01, parked and localized on its own SLAM map, sees the gripper car in its
scans. A peer localizer on the agent machine turns that track into the gripper's map pose, localization state and
TF in the gripper's own ROS domain. The gripper then runs the A6 nav stack on a static copy of the observer's map
and the A6 navigate_to skill. No markers. This file is the design written before the code; DECISIONS.md holds one
line per non-obvious choice.

Names: the *observer* is the car whose LiDAR tracks (laptop: lidar_01, domain 92); the *tracked* car is the
sensorless one (laptop: gripper_01, domain 93). Robot ids live in robot data (robots/<id>.yaml
`localization {method: tracked, observer: <id>}`), never in hive_agent (rule 7).

## Data flow

```
 observer domain (92)                       peer localizer (one process,          tracked domain (93)
                                            two rclpy contexts)
 /scan  sensor_msgs/LaserScan  ─────────▶  context O                              context T
 /tf, /tf_static (map->odom->              ├ TF map -> <lidar frame>  (latest)    ◀── /cmd_vel  geometry_msgs/Twist
   base_footprint->base_link->laser)       ├ /map snapshot once at start              (the tracked car's cmd guard
 /map  nav_msgs/OccupancyGrid (slam) ────▶ │   -> runs/track/<stamp>/<id>/            output: our guard is its
 /hive/localization_state  String ──────▶  │      map_raw.*, map.* (static map)       only writer)
 /hive/guard_state  String  ────────────▶  ├ track_core: subtract, cluster,
 /hive/observer_lease  String  ◀───────────┤   size gate, EKF, gate, confirm  ───▶ /hive/robot_pose  PoseStamped (map),
   {tracked, epoch, since} 2 Hz            │                                        one per measurement update, ok only
                                           └ ok rule (below)                   ───▶ /hive/localization_state String
                                                                                     {ok, epoch, age_s} 5 Hz, always
                                                                               ───▶ /hive/track_state String 5 Hz
                                                                               ───▶ /tf map->odom (identity) +
                                                                                     odom->base_footprint 20 Hz, ok only
                                                                               ───▶ /odom nav_msgs/Odometry 20 Hz, ok only

 tracked domain (93), the A6 stack in its tracked variant (scripts/nav_up.sh <tracked>):
   static TF base_footprint -> base_link; map_server (+ its lifecycle manager) serving the localizer's map.yaml;
   Nav2 navigation_launch: costmaps static + inflation (no obstacle layer: no sensor), RPP without
   rotate-to-heading, collision_monitor -> /hive/track/cmd_vel_nav -> the localizer's nav gate (forwards only
   while ok; one zero twist on a loss) -> /hive/cmd_vel_nav -> the tracked car's cmd guard -> /cmd_vel
   (collision_monitor has no sensor to watch: it passes the smoother's output through).

 agent instances (AgenticROS, one per car):
   tracked: reads /hive/robot_pose, /hive/localization_state, /hive/track_state (its pose pseudo-sensors);
            nav_goal / path_check / timed_move as in A6.
   observer: its health also reads /hive/observer_lease; while a lease is fresh its motion skills
            (navigate_to, map_area) are rejected `observer_lease` and are ready false in the fleet report;
            scan_route stays available.
```

Frames. The observer's SLAM map frame is the arena frame (A6: ICP odometry starts at the start mark and
slam_toolbox's map starts on odom). The tracked car's `map` is the same frame, published in its own domain:
`map -> odom` is the identity and `odom -> base_footprint` is the EKF pose, so a tracked pose and an observer
pose are directly comparable and the static map serves both. The tracked car's `base_footprint` is its footprint
centre (the body's length and width are centred on the axle midpoint). Scan points go to the map with the
observer's latest `map -> <lidar frame>`: the observer stands still while it tracks (the lease and the ok rule
make sure), so the latest transform is the transform at the scan.

Stamps. A scan's time is its stamp + scan_time (the emulator and sllidar stamp a scan scan_time before its
end); a scan whose time is more than 0.2 s from its arrival is dropped (one clock on the laptop; across machines
it is a Phase D question). /hive/robot_pose carries the scan's time (the time of the measurement). TF and /odom carry the
publish time, the EKF predicted to it with the commanded twist. age_s = now − the last measurement update.

## The localization-ok rule

The localizer publishes `ok: true` only when ALL hold, checked at every publish:

| # | condition | reason when it fails |
|---|-----------|----------------------|
| 1 | the observer's /hive/localization_state is fresh (≤ 1 s old) and ok | `observer_lost` |
| 2 | its epoch is the epoch the lease was taken in | `observer_epoch` |
| 3 | the observer's /hive/guard_state is fresh (≤ 1 s old) and its mode is idle, or estop over an idle guard (below) | `observer_moving` |
| 4 | no ambiguity in the last scan (one track only, item 3) | `ambiguous` |
| 5 | track age ≤ coast limit (perception.navigate_to_tracked.coast_scans scan periods) | `lost` |
| 6 | position sigma (√ largest eigenvalue of the xy covariance) ≤ sigma_max_m | `sigma` |
| 7 | the track is confirmed (below) | `unconfirmed` |

The first failing row (in this order) is the reason. While not ok: no /hive/robot_pose, no TF, no /odom (Nav2
loses `map -> base_footprint` within its transform tolerance, its controller stops and the BT fails with a TF
error; the guard's nav deadman stops the car if anything is still in flight); /hive/localization_state keeps
coming with `ok: false`. Never a pose while not ok.

Row 3 and an estop: every /hive/fleet_control reset (each skill_goal run, each Executive mission start) stops every
car, the parked observer too: its guard latches estop for latch_s. An estop that interrupted a fresh idle guard is
standing still (the guard sends only zeros), so it passes row 3; an estop that ended timed, direct or nav, or one with
no fresh state before it, does not (until the guard is idle again).

Losing confirmation: an ambiguity (row 4) or a lost track (row 5) clears `confirmed`; the track must be
confirmed again. A lost track re-acquires only on exactly one size-gated cluster inside a gate capped at
reacquire_m around the last estimate.

## Confirmation

A new track is unconfirmed until the car moves under a command and the track follows. The localizer watches the
tracked car's /cmd_vel. One *episode*: from the first non-zero command to the command being zero or older than
0.25 s. The commanded displacement p integrates the commands as a unicycle from the track's yaw at the episode
start. The measured displacement d is the median of the 3 measurement centres after the episode end + 0.5 s
settle, minus the median of the last 3 before the episode. The episode confirms iff |p| ≥ 0.03 m, no ambiguity
during it, and

    0.5 ≤ (d · p̂) / |p| ≤ 1.5    and    |d × p̂| ≤ 0.5 |p|

A decoy that does not move never confirms (d ≈ 0); a wrong initial yaw by π gives a negative ratio. A track
that goes lost drops its episode and the samples before it: after a re-acquisition the measurements may be of
another body, so no episode spanning a loss confirms. The measured
centres are the measurements, not the EKF posterior (the commanded prediction would bias it toward a pass).

navigate_to's plan for a tracked body starts with the confirm drive unless its cached localization is ok:
check_fresh + read /hive/track_state → classify `confirm_ready` (this robot's track, the place's epoch, ok or
unconfirmed, `strip_free` true; else LOCALIZATION_INVALID and nothing moves; it clears the location belief; then the
car's /hive/guard_state must read idle within GUARD_READY_WAIT_MS = 2 s, because the run reset before the goal estops
the car and its guard drops a timed move during the 1 s latch: override is MANUAL_OVERRIDE, any other mode or no
state is LOCALIZATION_INVALID) → `confirm_track`, a timed_move forward confirm_v_mps for confirm_s (0.3 s) → classify `confirmed` (localization ok
and the track confirmed within CONFIRM_WAIT_MS = 3 s, polled every 0.1 s) → wait NAV_READY_S = 3 s (Nav2's
costmaps activate on the localizer's first TF, which the confirmation starts). `strip_free` is computed by the
localizer (it alone holds the unconfirmed estimate, which it never publishes): the footprint swept 1.5 × the
commanded distance + 0.05 m ahead holds no occupied cell of the static map and stays in the arena.

pick_object and place_object back off a tracked body once per drive through the same confirm drive when a back-off
move's localization check (`loc_ok`) fails: the track went lost or ambiguous during the move and re-acquired
unconfirmed (A11 gated run 8: L1's second back-off move, effect true, uncertain GRASP_UNCONFIRMED). The plan waits
JUDGED_WAIT_S = 1.5 s first (the localizer judges the dropped move's episode about 1.1-1.2 s after its last
command; a command before that extends the episode, which then never confirms), then `confirm_ready` (as above,
without `strip_free`: this drive goes backward, along the back-off), the confirm drive backward at confirm_v_mps for
confirm_s, `confirmed` and the tracked pose. The confirm drive is one fixed drive on top of the drive's travel cap
(TRAVEL_CAP × back-off; elapsed_bound counts it apart): the emulated car makes about half of a commanded back-off
move, so a back-off's two moves command nearly all of the cap, and a check that the cap also covers the confirm drive
(`e977cb9`) refused it whenever the second move dropped (gated run 11's L3: 0.481 of 0.5 m commanded, then
uncertain). It counts into the travel, so no move follows it once the cap is spent; it may overshoot the back-off by
at most confirm_v_mps × confirm_s (0.075 m commanded), and the drive then ends without a move back. Lost, ambiguous
or the observer's reasons end the pick or place uncertain, as does a second drop or a confirm that does not
confirm.

## Track core (hive_car_stack/track_core.py, pure)

1. Static subtraction: the observer's map with the tracked footprint at its initial pose cleared
   (footprint + clearance + 0.10 m). A scan point is dropped within clearance_m of an occupied cell or outside the
   arena boundary shrunk by clearance_m. Points on unknown cells stay.
2. Euclidean clusters, single linkage, link distance 0.04 m + 2.2 × r × angle_increment (the emulated A1 leaves
   about a quarter of its 1° bins empty, so neighbours on one face can be two bins apart).
3. Size gate from the footprint: at least 2 points and a diameter ≤ √(L² + W²) + 3 noise sigmas. Bigger is
   `oversize`.
4. Measurement (fit_centre): candidate box centres on a grid around the cluster's centroid pushed away from the
   laser by half the box's smaller side, at the predicted yaw, each scored by the ranges it predicts: a beam that
   would hit the box costs ((return - predicted range) / 0.02 m)², capped; a beam without a return, or whose return
   is a closer object that is not the cluster (an occluder), costs nothing; a cluster return the box would not see
   costs its distance to the box's outline. The weights exp(-cost / 2) give the centre (their mean) and its
   covariance: along a face whose ends are hidden the spread is wide and the EKF keeps its prediction there. That
   is the visible-face bias correction without assuming which faces are seen. Box-fit yaw (L-shape fit, mod π/2 because the car is nearly square, resolved by the prediction) is added when
   the cluster has ≥ 6 points, spans ≥ 0.12 m and the fit residual is small, and the nearest candidate lies within
   π/8 of the prediction.
5. EKF over (x, y, yaw, v, w, gv, gw): v and w relax toward gv × the commanded v and gw × the commanded w
   (filter constant 0.2 s); gv, gw are the achieved / commanded speed gains, estimated online (prior 1 ± 0.4,
   bounded 0.2..2.0, random walk 0.01 /s), because the command is a direction, not a known speed (deadband, motor
   model). Process noise grows with the commanded speed.
6. Association: Mahalanobis gate (χ², 2 dof, 99.7 %). Each car-sized cluster in the gate is a candidate.
   A cluster is a body only when its own box fit holds at least half its returns within 3 × 0.02 m of the
   fitted box (`Fit.support`). Two or more candidates whose union is still car sized are fragments of one car
   (a post in front of it) and merge; otherwise the one body among them is the car: a block beside the car is a
   candidate whose fit lands on the car (the car's returns share its window, its own returns are off that box).
   A body is crowded by another, and dropped, when no car fits beside the other: it spans less, the other is
   nearest the prediction of all the clusters in the gate (smallest gate distance), and every plausible box of
   its own overlaps every plausible box of the other's by more than `crowd_overlap_m` 0.02 m. A plausible box is
   one at the gate's yaw that holds the cluster's returns (support ≥ 0.5), fits nearly as well as its best
   (cost within `fit_cap`, one stray beam) and that beams do not see through: at most `max_through` 1 beam not the
   cluster's returns from beyond it by more than 3 × 0.02 m (`Fit.through`); the overlap of two boxes is
   min(L − |dx|, W − |dy|) in the box frame. A body whose every such box is seen through is crowded (no car is
   there: a released block's 3 returns, the wall behind its boxes seen through, gated run 12's L3, where weighing
   those boxes left the block's farthest just clear of the car's, overlap −0.003 to 0.019 m, and 17 to 22 of 60
   scans ambiguous once the gate had widened to sigma 0.06); the other with none never crowds (the scan stays
   ambiguous). A car's box at its true place has no return beyond it, so a hidden second car keeps it. Two cars never overlap:
   when both clusters are cars each has a plausible box near its own place, and those two clear each other, so
   the crowded body is an object beside the car (a block released straight ahead holds its own box fit there).
   A car hidden down to a fragment keeps a box clear of the other's and stays a second body. Both guards are needed: without the nearest
   one, a tracked car whose hidden neighbour's cluster spans more is dropped (the update 0.17 m off); without the
   smaller one, a car whose prediction is 0.10 m off toward the block is dropped for it (0.14 m off). There the
   block's fit is the nearest, so the scan stays ambiguous: uncertain, never the block. Two bodies in the gate is
   `ambiguous`: no update. An oversize cluster touching the gate splits into its returns on its fitted box and the rest: when
   that part is car sized and the rest is no body and shorter than the box's short side (a block the car
   touches), the part is the candidate; otherwise (a second car, a wall, a long unmapped object) it is
   `ambiguous`. (A11 run 1: place_object's back-off from a released 5 cm block went ambiguous both ways; run 4: a
   block straight ahead of the backing car, 0.20-0.26 m from its centre, held its own fit; run 5: a rule that
   measured the block's boxes against the car's fitted centre with a fixed room left 31-46 % of the back-off
   scans in a wide gate ambiguous (the pair rule 0-2 %), and L1 ended uncertain. A partly hidden car's cluster can take in its
   neighbour's returns and fit 0.10-0.15 m off; its plausible boxes nearest its true place still clear the
   neighbour's by 0.015-0.026 m in the two-car test scene, so an overlap of -0.02 m, or the neighbour weighed
   against that car's best box only, took the neighbour for crowded.)

## Observer placement (scripts/observer_place.py)

`scripts/observer_place.py <tracked> --observer <observer> --map <stem> --route <route> --at <loc> --initial
x,y,yaw` (the observer's map, the tracked car's start as track_up.sh takes it).

- Map: the observer's map with the tracked footprint at --initial cleared (the localizer's static map).
- Route samples: at most 0.1 m apart, every vertex included, along the route's waypoints and the approach to its
  `to` zone's centre. Samples on a non-free cell (an obstacle, unknown) are left out and counted in `off_free`.
- Candidates: a 0.1 m lattice of each arena zone (teach places are zone ids) where every cell the disc of the
  observer's half diagonal + 0.05 m touches is free, and at least the two half diagonals + 0.10 m (laptop 0.44 m)
  off the route, so the cars cannot touch.
- Sight: the exact grid walk from the candidate to the sample; any occupied cell → hidden, else any unknown or
  off-map cell → unknown (never visible), else visible.
- Rank (the candidates of a zone, then the zones): both route ends visible first (the car stands still there:
  confirm_track at the start, the arrival checks at the end); then the shortest longest gap (the path length
  between the visible samples around a run of unseen ones); then the visible fraction; then the nearest farthest
  sample. The best is the first zone only when it sees both ends; else none (exit 1).
- Coast: coast_scans / the lidar rate × RPP's cruise (CRUISE_FRACTION × v_max) is how far the car runs unseen
  before the track is lost; a best gap above it is printed as a warning.

Laptop, m3, pickup_corridor from dropoff (0.55, 0.55, 0): work_area (2.50, 1.50) sees both ends, 45/48 samples,
longest gap 0.39 m (post_1's shadow on the lower leg: it stands between work_area and that leg) against a 0.167 m
coast: the track may be lost there and navigate_to then ends LOCALIZATION_INVALID (self-check f measures it). On the
live map of pilot s110 the best is work_area (2.40, 1.50), 45/48 samples, the same 0.39 m gap. lidar_post sees more of the middle but
crate_1 hides the pickup end, so it ranks last.

## Places and epochs

A tracked place is taught on the tracked pose (`teach place <tracked> <loc>`, evidence emulated/observed, noted
"tracked") with the localizer's static map as its map ref and the observer's epoch as its epoch. teach refuses
when no localizer of this robot and its body's observer runs (runs/track/<robot>.env, a live process group), its
map files changed since its start.json, the localization or the track is not ok, the epoch changes during the
reads or differs from the epoch the localizer started in, or the observer cannot see the place: the exact grid
walk from the observer's pose (start.json) to the place crosses a cell occupied on both the static map and the
observer's raw map.
Places hold only for the observer's epoch: after a restart of the observer's nav stack, re-teach.

## Operator input

`scripts/track_up.sh <tracked> --observer <observer> --at <location_id> --initial x,y,yaw` is operator input,
evidence "operator": the operator says where the car stands. On the laptop the self-check plays the operator from
emulator truth; the agent never does. `scripts/track_down.sh <tracked>` stops it.
