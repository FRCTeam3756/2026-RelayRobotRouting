import numpy as np


class Constants:
    KP_LEFT_SHOULDER = 5
    KP_RIGHT_SHOULDER = 6
    KP_LEFT_ELBOW = 7
    KP_RIGHT_ELBOW = 8
    KP_LEFT_WRIST = 9
    KP_RIGHT_WRIST = 10
    KP_LEFT_HIP = 11
    KP_RIGHT_HIP = 12

    ORANGE_HUE_LOW = np.array([5,  80, 130], dtype=np.uint8)
    ORANGE_HUE_HIGH = np.array([30, 255, 255], dtype=np.uint8)
    ORANGE_AREA_THRESHOLD = 0.15

    COCO_SKELETON = (
        (0, 1), (0, 2), (1, 2), (1, 3), (2, 4),
        (0, 5), (0, 6), (5, 6),
        (5, 7), (7, 9), (6, 8), (8, 10),
        (5, 11), (6, 12), (11, 12),
        (11, 13), (13, 15), (12, 14), (14, 16),
    )

    LEFT_SIDE_COLOR = (0, 220, 255)
    RIGHT_SIDE_COLOR = (255, 180, 0)
    CENTER_COLOR = (235, 235, 235)

    STALENESS_LIMIT_S = 0.5
    FRAME_W, FRAME_H = 640, 480
    MAX_FPS = 30
    CAMERA_MOUNT_SCALE_DEG = 30.0

    # CAMERAS = (
    #     {"index": "http://10.37.56.2:1181/?action=stream",
    #         "mount_deg": -30.0, "label": "Camera 0"},
    #     {"index": "http://10.37.56.2:1182/?action=stream",
    #         "mount_deg":  30.0, "label": "Camera 1"}
    # )
    CAMERAS = (
        {"index": 0,
            "mount_deg": -30.0, "label": "Camera 0"},
        {"index": 1,
            "mount_deg":  30.0, "label": "Camera 1"}
    )

    MODEL = "yolo26n-pose.pt"
    TEAM = 3756
    CONFIDENCE = 0.5

    APPROACH_SPEED = 0.5   # non-hold → move forward
    RETREAT_SPEED = -0.4   # hand DOWN → move back
    HOLD_SPEED = 0.0   # stop sign / hand out → stop
    GESTURE_CONFIDENCE_THRESHOLD = 0.4