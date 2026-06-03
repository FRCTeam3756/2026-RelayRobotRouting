import numpy as np

from constants.camera import CameraConstants
from constants.constants import Constants
from constants.display import DisplayConstants


class Pathfinder():
    def __init__(self) -> None:
        pass

    def compute_outputs(self, bbox_xyxy: np.ndarray, camera_mount_deg: float = 0.0) -> float:
        """
        Compute (desiredAngle, desiredSpeed) both in [-1, 1].
        Angle is derived from horizontal offset of bbox centre.
        Speed is set by gesture (caller passes gesture separately).

        The camera mount offset is folded into the steering value so a target
        centered in Camera 0 still biases left and a target centered in Camera 1
        still biases right.
        """
        cx = (bbox_xyxy[0] + bbox_xyxy[2]) / 2.0
        # Normalise: centre=0, left=-1, right=+1
        angle = (cx - DisplayConstants.FRAME_W / 2.0) / (DisplayConstants.FRAME_W / 2.0)
        angle += camera_mount_deg / CameraConstants.CAMERA_MOUNT_SCALE_DEG
        angle = float(np.clip(angle, -1.0, 1.0))
        return angle
