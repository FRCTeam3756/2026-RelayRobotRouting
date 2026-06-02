# Relay Robot Routing

Detects Orange Shirted RamFerno members via YOLO26-Pose, draws a pose skeleton,
uses a posture classifier to determine approach/retreat gesture,
and publishes desiredAngle + desiredSpeed to NetworkTables for a TalonSRX
tank drive robot.
