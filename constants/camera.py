class CameraConstants():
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