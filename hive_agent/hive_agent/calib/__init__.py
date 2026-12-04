"""Phase B3: self-calibration and closed-loop moves, the pure parts (no ROS).

    frames      visual odometry poses (optical frame) -> yaw about the floor's up, motion along the floor
    analysis    calibration steps -> noise, deadband ramp, gains, coast, motor lag, floor plane
    overlay     robots/<id>.self.yaml: build, validate, write; calibration_due (age, body_digest)
    crosscheck  the camera's own cross-checks of a VO result: feature homography yaw, depth change to a wall
    behavior    the behaviour configuration of a body (floor, gains, coast, bumper) from its overlay and the policy
"""
