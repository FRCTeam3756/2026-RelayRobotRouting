# Relay Robot Routing

Detects Orange Shirted RamFerno members via YOLO26-Pose, draws a pose skeleton,
uses a posture classifier to determine a `Wait`/`Drive` command,
and publishes desiredAngle + desiredSpeed to NetworkTables for a TalonSRX
tank drive robot.

The vision pipeline supports two USB cameras: Camera 0 is mounted 30 degrees
left of center and Camera 1 is mounted 30 degrees right of center. The code
opens both feeds, evaluates detections from each, and uses the best target
for steering.
