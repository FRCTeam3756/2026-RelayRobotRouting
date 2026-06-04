"""
Copyright (c) FRC Team 3756 RamFerno.
Open Source Software; you can modify and/or share it under the terms of
the license viewable in the root directory of this project.
"""

import cv2
import numpy as np

from constants.detection import DetectionConstants
from constants.detection import RobotCommand
from logs.logging_setup import setup_logger


class GUI:
    def __init__(self) -> None:
        self.logger = setup_logger()

    def draw_debug(self, frame, target, command, angle, speed, camera_label=None,
                   camera_mount_deg=None):
        if camera_label is not None and camera_mount_deg is not None:
            cv2.putText(frame, f"{camera_label} ({camera_mount_deg:+.0f} deg)",
                        (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (180, 180, 180), 2)

        if target is None:
            cv2.putText(frame, "NO TARGET", (10, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
            return

        bbox, kp_xy, kp_conf = target[:3]
        x1, y1, x2, y2 = map(int, bbox)
        color = (0, 200, 255)

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        self._draw_skeleton(frame, kp_xy, kp_conf)

        command_color = {
            RobotCommand.DRIVE: (0, 255, 100),
            RobotCommand.WAIT: (200, 200, 200),
        }[command]

        cv2.putText(frame, f"Command: {command.value}", (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, command_color, 2)
        cv2.putText(frame, f"Angle: {angle:+.2f}  Speed: {speed:+.2f}", (10, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    @staticmethod
    def _stack_debug_frames(debug_frames):
        """Resize debug frames to a shared height before horizontal stacking."""
        if len(debug_frames) == 1:
            return debug_frames[0]

        target_h = max(frame.shape[0] for frame in debug_frames)
        resized_frames = []
        for frame in debug_frames:
            if frame.shape[0] == target_h:
                resized_frames.append(frame)
                continue

            scale = target_h / frame.shape[0]
            target_w = int(round(frame.shape[1] * scale))
            resized_frames.append(
                cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
            )

        return np.hstack(resized_frames)

    @staticmethod
    def _draw_skeleton(frame: np.ndarray, kp_xy: np.ndarray, kp_conf: np.ndarray,
                       conf_threshold: float = 0.35) -> None:
        """Draw the full COCO pose skeleton."""
        def point(idx):
            if kp_conf[idx] < conf_threshold:
                return None
            return tuple(int(v) for v in kp_xy[idx])

        def edge_color(a, b):
            if a in (DetectionConstants.KP_LEFT_SHOULDER, DetectionConstants.KP_LEFT_ELBOW, DetectionConstants.KP_LEFT_WRIST, DetectionConstants.KP_LEFT_HIP) or \
                    b in (DetectionConstants.KP_LEFT_SHOULDER, DetectionConstants.KP_LEFT_ELBOW, DetectionConstants.KP_LEFT_WRIST, DetectionConstants.KP_LEFT_HIP):
                return DetectionConstants.LEFT_SIDE_COLOR
            if a in (DetectionConstants.KP_RIGHT_SHOULDER, DetectionConstants.KP_RIGHT_ELBOW, DetectionConstants.KP_RIGHT_WRIST, DetectionConstants.KP_RIGHT_HIP) or \
                    b in (DetectionConstants.KP_RIGHT_SHOULDER, DetectionConstants.KP_RIGHT_ELBOW, DetectionConstants.KP_RIGHT_WRIST, DetectionConstants.KP_RIGHT_HIP):
                return DetectionConstants.RIGHT_SIDE_COLOR
            return DetectionConstants.CENTER_COLOR

        for a, b in DetectionConstants.COCO_SKELETON:
            pa = point(a)
            pb = point(b)
            if pa is None or pb is None:
                continue
            cv2.line(frame, pa, pb, edge_color(a, b), 2, cv2.LINE_AA)

        for idx in range(len(kp_xy)):
            p = point(idx)
            if p is None:
                continue
            color = DetectionConstants.CENTER_COLOR
            if idx in (DetectionConstants.KP_LEFT_WRIST, DetectionConstants.KP_LEFT_ELBOW, DetectionConstants.KP_LEFT_SHOULDER, DetectionConstants.KP_LEFT_HIP):
                color = DetectionConstants.LEFT_SIDE_COLOR
            elif idx in (DetectionConstants.KP_RIGHT_WRIST, DetectionConstants.KP_RIGHT_ELBOW, DetectionConstants.KP_RIGHT_SHOULDER, DetectionConstants.KP_RIGHT_HIP):
                color = DetectionConstants.RIGHT_SIDE_COLOR
            cv2.circle(frame, p, 4, color, -1, cv2.LINE_AA)
