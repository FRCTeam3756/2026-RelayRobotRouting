"""
Copyright (c) FRC Team 3756 RamFerno.
Open Source Software; you can modify and/or share it under the terms of
the license viewable in the root directory of this project.
"""

import cv2
import numpy as np

from constants.detection import DetectionConstants
from logs.logging_setup import setup_logger


class Detector:
    def __init__(self) -> None:
        self.logger = setup_logger()

    def pick_best_target(self, results, frame_bgr: np.ndarray):
        """
        From a YOLO pose result, return the best orange person as
        (bbox_xyxy, keypoints_xy, keypoints_conf, area) or None.

        'Best' = largest bounding box area (closest person).
        """
        if results is None or len(results) == 0:
            return None

        result = results[0]  # single frame
        boxes = result.boxes
        kps = result.keypoints

        if boxes is None or kps is None or len(boxes) == 0:
            return None

        best = None
        best_area = -1

        for i in range(len(boxes)):
            # Only process 'person' class (class 0 in COCO)
            cls = int(boxes.cls[i].item())
            if cls != 0:
                continue

            bbox = boxes.xyxy[i].cpu().numpy()
            if not self._is_orange_person(frame_bgr, bbox):
                continue

            area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
            if area > best_area:
                best_area = area
                kp_xy = kps.xy[i].cpu().numpy()    # shape (17, 2)
                kp_conf = kps.conf[i].cpu().numpy()  # shape (17,)
                best = (bbox, kp_xy, kp_conf, area)

        return best

    @staticmethod
    def _is_orange_person(frame_bgr: np.ndarray, bbox_xyxy: np.ndarray) -> bool:
        """Return True if enough of the bounding box region is orange."""
        x1, y1, x2, y2 = map(int, bbox_xyxy)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(frame_bgr.shape[1], x2), min(frame_bgr.shape[0], y2)

        roi = frame_bgr[y1:y2, x1:x2]
        if roi.size == 0:
            return False

        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, DetectionConstants.ORANGE_HUE_LOW,
                           DetectionConstants.ORANGE_HUE_HIGH)
        orange_fraction = mask.sum() / 255 / (roi.shape[0] * roi.shape[1])
        return orange_fraction >= DetectionConstants.ORANGE_AREA_THRESHOLD
