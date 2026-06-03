"""
Copyright (c) FRC Team 3756 RamFerno.
Open Source Software; you can modify and/or share it under the terms of
the license viewable in the root directory of this project.
"""

import ntcore

from constants.constants import Constants
from constants.networking import NetworkingConstants
from logs.logging_setup import setup_logger


class NetworkTable:
    def __init__(self):
        self.logger = setup_logger()

        nt_inst = ntcore.NetworkTableInstance.getDefault()
        nt_inst.startClient4(NetworkingConstants.CLIENT_NAME)
        nt_inst.setServerTeam(Constants.TEAM)
        print(f"[init] NT connecting to team {Constants.TEAM}...")

        table = nt_inst.getTable(NetworkingConstants.TABLE_NAME)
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