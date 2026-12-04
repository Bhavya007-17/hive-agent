# Project Hive RC car URDFs

| URDF | Fusion source | Exported geometry |
| --- | --- | --- |
| hive_lidar_car.urdf | main_bracket_lidar, including the current open edits | Chassis, lower bracket, flat LiDAR/USB nose, and push-fit electronics tray |
| hive_camera_car.urdf | HIVE / cam / main_bracket and main_bracket_realsense.stl | Dual-rail main bracket, RealSense crossplate, USB-C cable guides, rear bracket, and lower bracket |
| hive_gripper_car.urdf | main_bracket_gripper | Chassis, brackets and the assembled rack-and-pinion gripper at the CAD pose |

All three URDFs follow the newer bracket CAD. The printed geometry comes from CAD. The shared TT drivetrain is modeled using the installed motor photo and provisional dimensions. The LiDAR assembly also lacks a positioned sensor body. Its mount frame marks the center of the mounting pattern on the top of the plate. Measure the transform from this frame to the scan origin on the finished car. The gripper jaw and pinion links are fixed at the CAD pose because the assembly provides no motion limits.

## CAD measurements

Axes are +X forward, +Y left, +Z up. URDFs and meshes use meters. Each base_link uses the shared bracket model datum at CAD (39.96, 0, 0) mm. Values below use each model's base_link.

| Variant | Exported XY envelope (X min to max, Y min to max), mm | Mount translation (X, Y, Z), mm |
| --- | --- | --- |
| LiDAR | -152.37 to 106.00, -60.00 to 60.00 | LiDAR plate (70.00, 7.00, 4.00) |
| Camera | -152.37 to 52.94, -60.00 to 60.00 | D435/D435i crossplate (52.94, 0.00, -8.40) |
| Gripper | -152.37 to 121.00, -60.00 to 60.00 | Gripper base (76.00, 0.00, -5.00) |

The camera mount frame is on the forward face of the 4 mm crossplate, halfway between the two M3 clearance holes on 45 mm centers. The camera body and optical frames are absent from this bracket assembly. Register the installed camera driver frames to the mount using the measured sensor offset.

## Provisional drivetrain

All three variants include two fixed TT gearmotor housings and two continuous wheel joints. The positive joint axes point along +Y. The photo establishes the gearbox orientation and which shaft drives the wheel. The CAD pockets guide the nominal placement.

| Drive dimension | Nominal value |
| --- | --- |
| Wheel diameter and tire width | 65 mm and 26 mm, taken from the earlier LiDAR car CAD as a starting point |
| Left and right wheel centers relative to base_link | (-125, +70, -23) mm and (-125, -70, -23) mm |
| Wheel center-to-center track | 140 mm |
| Outside-to-outside width across tires | 166 mm |

The table above the drivetrain section gives printed-part envelopes. Wheel placement and wheel dimensions need confirmation on an assembled car. The underbody support or caster, chassis pitch, and ground plane are unverified. Use measured wheel centers and the assembled footprint for odometry and navigation.

Use the envelopes to compare with the cars you measure. Record the assembled perimeter and sensor offsets before using them for navigation. Deadband, gains, and coast still come from tests on the cars.

## ROS 2 Jazzy

Extract the hive_description folder into your ROS workspace's src directory. From the workspace root run:

```bash
colcon build --packages-select hive_description
source install/setup.bash
ros2 launch hive_description description.launch.py variant:=camera namespace:=car_cam frame_prefix:=car_cam/ preview_joints:=true
```

For the other cars, use variant:=lidar with namespace:=car_lidar and frame_prefix:=car_lidar/, or variant:=gripper with namespace:=car_grip and frame_prefix:=car_grip/. The frame prefix separates TF frame IDs when the cars share a TF graph. For a standalone preview, set preview_joints:=true. Use live wheel joint states when attaching this to an existing stack, match the prefixes and sensor frame IDs that stack already publishes.

These files describe geometry and TF. They omit inertial parameters and controller interfaces.

The rack-and-pinion gripper is based on PapaBravo's [Rack & Pinion Robotic Gripper / Jaw](https://www.printables.com/model/403482-rack-pinion-robotic-gripper-jaw), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The meshes were exported from the Hive assembly, repositioned into URDF link frames and rescaled to meters.
