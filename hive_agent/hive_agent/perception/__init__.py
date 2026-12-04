"""B2 perception: pure numpy / OpenCV, no ROS (the node is hive_car_stack/perception_node.py).

    color.py      generic colour names of a region (one table for every robot and arena), query parsing
    depth.py      camera intrinsics, the median depth of a box's inner part, bearing and xyz, the floor plane (RANSAC)
    freespace.py  nearest obstacle per bearing sector and a corridor's clearance from depth points over the floor
    detector.py   open-vocabulary detector backends behind one interface (emulated_color only on the laptop)
    track.py      an OpenCV CSRT / KCF tracker seeded and re-seeded by detections
    pipeline.py   a query on one colour + depth pair: detections with colour, range, bearing and xyz; the state

Images are RGB uint8 (sensor_msgs rgb8); depth is float metres with 0 where the sensor has no return. Camera frame:
the optical frame (x right, y down, z forward). Bearings are degrees, positive to the left (counter-clockwise).
"""
