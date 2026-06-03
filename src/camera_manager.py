"""
Copyright (c) FRC Team 3756 RamFerno.
Open Source Software; you can modify and/or share it under the terms of
the license viewable in the root directory of this project.
"""

import cv2

from constants.camera import CameraConstants
from constants.constants import Constants
from constants.display import DisplayConstants
from logs.logging_setup import setup_logger


class CameraManager:
    def __init__(self) -> None:
        self.logger = setup_logger()

    def open_camera_sources(self):
        """Open all configured camera streams with OpenCV."""
        sources = []

        for camera in CameraConstants.CAMERAS:
            capture = cv2.VideoCapture(camera["index"])
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, DisplayConstants.FRAME_W)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, DisplayConstants.FRAME_H)
            capture.set(cv2.CAP_PROP_FPS, DisplayConstants.MAX_FPS)
            capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            sources.append({
                "camera": camera,
                "capture": capture,
            })

        camera_labels = [source["camera"]["label"] for source in sources]
        self.logger.info("Found %d sources: %s", len(sources), camera_labels)

        return sources

    def read_camera_frame(self, source):
        """Read the next frame from a source and return (ok, frame)."""
        ret, frame = source["capture"].read()
        return ret, frame

    def release_camera_sources(self, sources):
        for source in sources:
            capture = source.get("capture")
            if capture is not None:
                capture.release()
