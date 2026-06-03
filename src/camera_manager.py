

import cv2

from constants import Constants


class CameraManager():
    def __init__(self) -> None:
        pass

    def open_camera_sources(self):
        """Open all configured camera streams with OpenCV."""
        sources = []

        for camera in Constants.CAMERAS:
            capture = cv2.VideoCapture(camera["index"])
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, Constants.FRAME_W)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, Constants.FRAME_H)
            capture.set(cv2.CAP_PROP_FPS, Constants.MAX_FPS)
            capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            sources.append({
                "camera": camera,
                "capture": capture,
            })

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
