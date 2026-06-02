import time

import numpy as np
import ntcore
import cscore

import cv2
from ultralytics import YOLO

KP_LEFT_WRIST   = 9
KP_RIGHT_WRIST  = 10
KP_LEFT_HIP     = 11
KP_RIGHT_HIP    = 12
KP_LEFT_SHOULDER = 5
KP_RIGHT_SHOULDER = 6
KP_LEFT_ELBOW    = 7
KP_RIGHT_ELBOW   = 8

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

ORANGE_HUE_LOW   = np.array([5,  120, 100], dtype=np.uint8)
ORANGE_HUE_HIGH  = np.array([25, 255, 255], dtype=np.uint8)
ORANGE_AREA_THRESHOLD = 0.10

STALENESS_LIMIT_S = 0.5
FRAME_W, FRAME_H = 640, 480
CAMERA_FPS = 30
CAMERA_MOUNT_SCALE_DEG = 30.0

CAMERA_SPECS = (
    {"index": 0, "mount_deg": -30.0, "label": "Camera 0"},
    {"index": 1, "mount_deg":  30.0, "label": "Camera 1"},
)

APPROACH_SPEED =  0.5   # non-hold → move forward
RETREAT_SPEED  = -0.4   # hand DOWN → move back
HOLD_SPEED     =  0.0   # stop sign / hand out → stop
GESTURE_CONF_THRESHOLD = 0.4


def is_orange_person(frame_bgr: np.ndarray, bbox_xyxy: np.ndarray) -> bool:
    """Return True if enough of the bounding box region is orange."""
    x1, y1, x2, y2 = map(int, bbox_xyxy)
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(frame_bgr.shape[1], x2), min(frame_bgr.shape[0], y2)

    roi = frame_bgr[y1:y2, x1:x2]
    if roi.size == 0:
        return False

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, ORANGE_HUE_LOW, ORANGE_HUE_HIGH)
    orange_fraction = mask.sum() / 255 / (roi.shape[0] * roi.shape[1])
    return orange_fraction >= ORANGE_AREA_THRESHOLD

def get_gesture(keypoints_xy: np.ndarray, keypoints_conf: np.ndarray,
                conf_threshold: float = 0.4) -> str:
    """
    Returns 'hold' when either hand is at or above chest height.

    Strategy:
      - Estimate chest height from the shoulder line.
      - If either wrist is at or above that line, stop.
      - Otherwise fall back to "up" so the robot keeps approaching.
    """
    def get_point(idx):
        if keypoints_conf[idx] < conf_threshold:
            return None
        return keypoints_xy[idx]

    shoulder_points = [
        point for point in (
            get_point(KP_LEFT_SHOULDER),
            get_point(KP_RIGHT_SHOULDER),
        )
        if point is not None
    ]
    if not shoulder_points:
        return "up"

    chest_y = float(np.mean([float(point[1]) for point in shoulder_points]))
    shoulder_sep = 0.0
    if len(shoulder_points) == 2:
        shoulder_sep = float(abs(shoulder_points[0][0] - shoulder_points[1][0]))

    hold_margin = max(6.0, shoulder_sep * 0.08)

    for wrist_idx in (KP_LEFT_WRIST, KP_RIGHT_WRIST):
        wrist = get_point(wrist_idx)
        if wrist is None:
            continue
        if float(wrist[1]) <= chest_y + hold_margin:
            return "hold"

    return "up"


def draw_skeleton(frame: np.ndarray, kp_xy: np.ndarray, kp_conf: np.ndarray,
                  conf_threshold: float = 0.35) -> None:
    """Draw the full COCO pose skeleton."""
    def point(idx):
        if kp_conf[idx] < conf_threshold:
            return None
        return tuple(int(v) for v in kp_xy[idx])

    def edge_color(a, b):
        if a in (KP_LEFT_SHOULDER, KP_LEFT_ELBOW, KP_LEFT_WRIST, KP_LEFT_HIP) or \
           b in (KP_LEFT_SHOULDER, KP_LEFT_ELBOW, KP_LEFT_WRIST, KP_LEFT_HIP):
            return LEFT_SIDE_COLOR
        if a in (KP_RIGHT_SHOULDER, KP_RIGHT_ELBOW, KP_RIGHT_WRIST, KP_RIGHT_HIP) or \
           b in (KP_RIGHT_SHOULDER, KP_RIGHT_ELBOW, KP_RIGHT_WRIST, KP_RIGHT_HIP):
            return RIGHT_SIDE_COLOR
        return CENTER_COLOR

    for a, b in COCO_SKELETON:
        pa = point(a)
        pb = point(b)
        if pa is None or pb is None:
            continue
        cv2.line(frame, pa, pb, edge_color(a, b), 2, cv2.LINE_AA)

    for idx in range(len(kp_xy)):
        p = point(idx)
        if p is None:
            continue
        color = CENTER_COLOR
        if idx in (KP_LEFT_WRIST, KP_LEFT_ELBOW, KP_LEFT_SHOULDER, KP_LEFT_HIP):
            color = LEFT_SIDE_COLOR
        elif idx in (KP_RIGHT_WRIST, KP_RIGHT_ELBOW, KP_RIGHT_SHOULDER, KP_RIGHT_HIP):
            color = RIGHT_SIDE_COLOR
        cv2.circle(frame, p, 4, color, -1, cv2.LINE_AA)

def pick_best_target(results, frame_bgr: np.ndarray):
    """
    From a YOLO pose result, return the best orange person as
    (bbox_xyxy, keypoints_xy, keypoints_conf, area) or None.

    'Best' = largest bounding box area (closest person).
    """
    if results is None or len(results) == 0:
        return None

    result = results[0]  # single frame
    boxes = result.boxes
    kps   = result.keypoints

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
        if not is_orange_person(frame_bgr, bbox):
            continue

        area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
        if area > best_area:
            best_area = area
            kp_xy   = kps.xy[i].cpu().numpy()    # shape (17, 2)
            kp_conf = kps.conf[i].cpu().numpy()  # shape (17,)
            best = (bbox, kp_xy, kp_conf, area)

    return best

def compute_outputs(bbox_xyxy: np.ndarray, camera_mount_deg: float = 0.0) -> float:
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
    angle = (cx - FRAME_W / 2.0) / (FRAME_W / 2.0)
    angle += camera_mount_deg / CAMERA_MOUNT_SCALE_DEG
    angle = float(np.clip(angle, -1.0, 1.0))
    return angle

def draw_debug(frame, target, gesture, angle, speed, camera_label=None,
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
    draw_skeleton(frame, kp_xy, kp_conf)

    gesture_color = {
        'up':   (0, 255, 100),
        'down': (0, 100, 255),
        'hold': (200, 200, 200),
    }[gesture]

    cv2.putText(frame, f"Gesture: {gesture.upper()}", (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, gesture_color, 2)
    cv2.putText(frame, f"Angle: {angle:+.2f}  Speed: {speed:+.2f}", (10, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)


def open_camera_sources(testing: bool):
    """Open test webcams with OpenCV or robot cameras with CameraServer."""
    sources = []

    if testing:
        for spec in CAMERA_SPECS:
            capture = cv2.VideoCapture(spec["index"])
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)
            capture.set(cv2.CAP_PROP_FPS, CAMERA_FPS)
            sources.append({
                "spec": spec,
                "kind": "cv2",
                "capture": capture,
                "frame": np.zeros((FRAME_H, FRAME_W, 3), dtype=np.uint8),
            })
        return sources

    cs_inst = cscore.CameraServer
    for spec in CAMERA_SPECS:
        camera = cs_inst.startAutomaticCapture(spec["index"])
        camera.setResolution(FRAME_W, FRAME_H)
        camera.setFPS(CAMERA_FPS)
        if hasattr(camera, "setConnectionStrategy") and hasattr(cscore.VideoSource, "ConnectionStrategy"):
            camera.setConnectionStrategy(cscore.VideoSource.ConnectionStrategy.kConnectionKeepOpen)
        sink = cs_inst.getVideo(camera)
        sources.append({
            "spec": spec,
            "kind": "cscore",
            "camera": camera,
            "sink": sink,
            "frame": np.zeros((FRAME_H, FRAME_W, 3), dtype=np.uint8),
        })

    return sources


def read_camera_frame(source):
    """Read the next frame from a source and return (ok, frame, error)."""
    if source["kind"] == "cv2":
        ret, frame = source["capture"].read()
        return ret, frame, None

    timestamp, frame = source["sink"].grabFrame(source["frame"])
    if timestamp == 0:
        return False, source["frame"], source["sink"].getError()
    return True, frame, None

def main():
    MODEL = "yolo26n-pose.pt"
    TEAM = 3756
    CONFIDENCE = 0.5
    TESTING = False

    print(f"[init] Loading model: {MODEL}")
    model = YOLO(MODEL)
    print("[init] Model ready.")

    nt_inst = ntcore.NetworkTableInstance.getDefault()
    nt_inst.startClient4("frc-vision")
    nt_inst.setServerTeam(TEAM)
    print(f"[init] NT connecting to team {TEAM}...")

    table       = nt_inst.getTable("Vision")
    angle_pub   = table.getDoubleTopic("desiredAngle").publish()
    speed_pub   = table.getDoubleTopic("desiredSpeed").publish()
    hb_pub      = table.getIntegerTopic("heartbeat").publish()

    angle_pub.set(0.0)
    speed_pub.set(0.0)
    hb_pub.set(0)

    sources = open_camera_sources(TESTING)
    backend = "OpenCV laptop webcams" if TESTING else "CameraServer feeds"
    print(f"[init] Cameras ready using {backend}. Starting pipeline...\n")

    last_valid_time = 0.0
    heartbeat = 0

    try:
        while True:
            detections = []
            debug_frames = []

            for source in sources:
                ok, frame, error = read_camera_frame(source)
                if not ok:
                    label = source["spec"]["label"]
                    if source["kind"] == "cscore":
                        print(f"[warn] {label} frame grab failed: {error}")
                    else:
                        print(f"[warn] {label} frame grab failed.")
                    continue

                results = model.predict(
                    frame,
                    conf=CONFIDENCE,
                    classes=[0],       # persons only
                    verbose=False,
                )

                target = pick_best_target(results, frame)
                if target is not None:
                    bbox, kp_xy, kp_conf, area = target
                    gesture = get_gesture(
                        kp_xy,
                        kp_conf,
                        conf_threshold=GESTURE_CONF_THRESHOLD,
                    )
                    angle = compute_outputs(bbox, source["spec"]["mount_deg"])
                    speed = HOLD_SPEED if gesture == "hold" else APPROACH_SPEED
                    detections.append({
                        "area": area,
                        "gesture": gesture,
                        "angle": angle,
                        "speed": speed,
                        "target": target,
                        "spec": source["spec"],
                    })
                else:
                    gesture = "hold"
                    angle = 0.0
                    speed = 0.0

                debug_frame = frame.copy()
                draw_debug(
                    debug_frame,
                    target,
                    gesture,
                    angle,
                    speed,
                    camera_label=source["spec"]["label"],
                    camera_mount_deg=source["spec"]["mount_deg"],
                )
                debug_frames.append(debug_frame)

            if detections:
                best = max(detections, key=lambda item: item["area"])
                target = best["target"]
                gesture = best["gesture"]
                angle = best["angle"]
                speed = best["speed"]
                last_valid_time = time.monotonic()
            else:
                target = None
                gesture = "hold"
                angle = 0.0
                speed = 0.0

            if time.monotonic() - last_valid_time > STALENESS_LIMIT_S:
                angle = 0.0
                speed = 0.0

            angle_pub.set(angle)
            speed_pub.set(speed)
            heartbeat += 1
            hb_pub.set(heartbeat)

            if debug_frames:
                if len(debug_frames) == 1:
                    debug_frame = debug_frames[0]
                else:
                    debug_frame = np.hstack(debug_frames)
            else:
                debug_frame = np.zeros((FRAME_H, FRAME_W, 3), dtype=np.uint8)
                cv2.putText(debug_frame, "NO CAMERA FRAMES", (10, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)

            cv2.imshow("FRC Vision Pipeline", debug_frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    except KeyboardInterrupt:
        print("\n[info] Shutting down...")
    finally:
        angle_pub.set(0.0)
        speed_pub.set(0.0)
        cv2.destroyAllWindows()
        print("[info] Published 0.0, 0.0 and exited cleanly.")


if __name__ == "__main__":
    main()
