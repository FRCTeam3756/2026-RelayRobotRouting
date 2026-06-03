import ntcore

from constants.constants import Constants


class NetworkTable():
    def __init__(self):
        nt_inst = ntcore.NetworkTableInstance.getDefault()
        nt_inst.startClient4("frc-vision")
        nt_inst.setServerTeam(Constants.TEAM)
        print(f"[init] NT connecting to team {Constants.TEAM}...")

        table = nt_inst.getTable("Vision")
        self.angle_pub = table.getDoubleTopic("desiredAngle").publish()
        self.speed_pub = table.getDoubleTopic("desiredSpeed").publish()
        self.hb_pub = table.getIntegerTopic("heartbeat").publish()

        self.set_angle(0.0)
        self.set_speed(0.0)
        self.set_hb(0)
    
    def set_angle(self, angle: float) -> None:
        self.angle_pub.set(angle)
    
    def set_speed(self, angle: float) -> None:
        self.speed_pub.set(angle)
    
    def set_hb(self, angle: int) -> None:
        self.hb_pub.set(angle)