"""
Copyright (c) FRC Team 3756 RamFerno.
Open Source Software; you can modify and/or share it under the terms of
the license viewable in the root directory of this project.
"""

import numpy as np

from constants.detection import DetectionConstants, RobotCommand
from logs.logging_setup import setup_logger

class Classifier:
    def __init__(self) -> None:
        self.logger = setup_logger()

    def get_command(self, keypoints_xy: np.ndarray, keypoints_conf: np.ndarray,
                    conf_threshold: float = 0.4) -> RobotCommand:
        """
        Returns RobotCommand.WAIT when either hand is at or above chest height.

        Strategy:
        - Estimate chest height from the shoulder line.
        - If either wrist is at or above that line, wait.
        - Otherwise drive toward the target.
        """
        def get_point(idx):
            if keypoints_conf[idx] < conf_threshold:
                return None
            return keypoints_xy[idx]

        shoulder_points = [
            point for point in (
                get_point(DetectionConstants.KP_LEFT_SHOULDER),
                get_point(DetectionConstants.KP_RIGHT_SHOULDER),
            )
            if point is not None
        ]
        if not shoulder_points:
            return RobotCommand.DRIVE

        chest_y = float(np.mean([float(point[1])
                        for point in shoulder_points]))
        shoulder_sep = 0.0
        if len(shoulder_points) == 2:
            shoulder_sep = float(
                abs(shoulder_points[0][0] - shoulder_points[1][0]))

        wait_margin = max(6.0, shoulder_sep * 0.08)

        for wrist_idx in (DetectionConstants.KP_LEFT_WRIST, DetectionConstants.KP_RIGHT_WRIST):
            wrist = get_point(wrist_idx)
            if wrist is None:
                continue
            if float(wrist[1]) <= chest_y + wait_margin:
                return RobotCommand.WAIT

        return RobotCommand.DRIVE
