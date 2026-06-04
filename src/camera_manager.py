"""
Copyright (c) FRC Team 3756 RamFerno.
Open Source Software; you can modify and/or share it under the terms of
the license viewable in the root directory of this project.
"""

import threading
import time
from typing import Any, TypedDict

import cv2
import numpy as np

from constants.camera import CameraConstants
from constants.display import DisplayConstants
from logs.logging_setup import setup_logger


class CameraState(TypedDict):
    camera: dict[str, Any]
    capture: cv2.VideoCapture
    latest_frame: np.ndarray | None
    frame_lock: threading.Lock
    thread: threading.Thread | None


class CameraManager:
    def __init__(self) -> None:
        self.logger = setup_logger()
        self._stop_event = threading.Event()
        self.cameras: list[CameraState] = []

    def start_cameras(self) -> list[CameraState]:
        """Open all configured camera streams and start frame-grab threads."""
        self._stop_event.clear()
        self.cameras = []

        for camera in CameraConstants.CAMERAS:
            capture = cv2.VideoCapture(camera["index"])
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, DisplayConstants.FRAME_W)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, DisplayConstants.FRAME_H)
            capture.set(cv2.CAP_PROP_FPS, DisplayConstants.MAX_FPS)
            capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)

            camera_state: CameraState = {
                "camera": camera,
                "capture": capture,
                "latest_frame": None,
                "frame_lock": threading.Lock(),
                "thread": None,
            }
            thread = threading.Thread(
                target=self._capture_loop,
                args=(camera_state,),
                name=f"camera-{camera['label']}",
                daemon=True,
            )
            camera_state["thread"] = thread
            thread.start()
            self.cameras.append(camera_state)

        camera_labels = [camera_state["camera"]["label"] for camera_state in self.cameras]
        self.logger.info("Started %d cameras: %s", len(self.cameras), camera_labels)

        return self.cameras

    def read_latest_frame(self, camera_state: CameraState) -> tuple[bool, np.ndarray | None]:
        """Return the newest frame for a camera, if one has arrived."""
        with camera_state["frame_lock"]:
            if camera_state["latest_frame"] is None:
                return False, None
            return True, camera_state["latest_frame"]

    def stop_cameras(self) -> None:
        """Stop frame threads and release all camera handles."""
        self._stop_event.set()

        for camera_state in self.cameras:
            thread = camera_state.get("thread")
            if thread is not None:
                thread.join(timeout=1.0)

            capture = camera_state.get("capture")
            if capture is not None:
                capture.release()

        self.cameras = []

    def _capture_loop(self, camera_state: CameraState) -> None:
        capture = camera_state["capture"]

        while not self._stop_event.is_set():
            ret, frame = capture.read()
            with camera_state["frame_lock"]:
                if ret:
                    camera_state["latest_frame"] = frame

            if not ret:
                time.sleep(0.01)
