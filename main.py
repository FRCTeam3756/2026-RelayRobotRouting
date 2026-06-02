import time
from collections import Counter, deque

import cv2
import numpy as np
import ntcore
import cscore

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

APPROACH_SPEED =  0.5   # hand UP   → move forward
RETREAT_SPEED  = -0.4   # hand DOWN → move back
HOLD_SPEED     =  0.0   # hand at hip → stop
GESTURE_SMOOTHING_WINDOW = 5
GESTURE_CONF_THRESHOLD = 0.4
GESTURE_MARGIN = 0.18
RAISE_THRESHOLD = 0.28
LOWER_THRESHOLD = 0.30
MIN_TORSO_SCALE = 40.0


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
    Returns 'up', 'down', or 'hold' using per-arm posture evidence.

    Strategy:
      - Evaluate each arm separately.
      - Use torso scale so thresholds stay sane at different distances.
      - Prefer a clear raised hand or lowered hand.
      - Fall back to HOLD when the pose is ambiguous.
    """
    def get_point(idx):
        if keypoints_conf[idx] < conf_threshold:
            return None
        return keypoints_xy[idx]

    def y(idx):
        pt = get_point(idx)
        return None if pt is None else float(pt[1])

    def torso_scale():
        lengths = []
        for shoulder_idx, hip_idx in (
            (KP_LEFT_SHOULDER, KP_LEFT_HIP),
            (KP_RIGHT_SHOULDER, KP_RIGHT_HIP),
        ):
            shoulder = get_point(shoulder_idx)
            hip = get_point(hip_idx)
            if shoulder is not None and hip is not None:
                lengths.append(abs(float(shoulder[1]) - float(hip[1])))

        if lengths:
            return max(float(np.mean(lengths)), MIN_TORSO_SCALE)

        shoulder_l = get_point(KP_LEFT_SHOULDER)
        shoulder_r = get_point(KP_RIGHT_SHOULDER)
        hip_l = get_point(KP_LEFT_HIP)
        hip_r = get_point(KP_RIGHT_HIP)
        widths = []
        if shoulder_l is not None and shoulder_r is not None:
            widths.append(float(abs(shoulder_l[0] - shoulder_r[0])))
        if hip_l is not None and hip_r is not None:
            widths.append(float(abs(hip_l[0] - hip_r[0])))

        if widths:
            return max(float(np.mean(widths)), MIN_TORSO_SCALE)

        return 80.0

    scale = torso_scale()

    def arm_vote(wrist_idx, elbow_idx, shoulder_idx, hip_idx):
        wrist_y = y(wrist_idx)
        elbow_y = y(elbow_idx)
        shoulder_y = y(shoulder_idx)
        hip_y = y(hip_idx)

        if wrist_y is None or shoulder_y is None or hip_y is None:
            return "hold", 0.0

        raise_score = (shoulder_y - wrist_y) / scale
        lower_score = (wrist_y - hip_y) / scale

        if elbow_y is not None:
            if elbow_y <= shoulder_y:
                raise_score += 0.12
            if elbow_y >= shoulder_y:
                lower_score += 0.08

        if raise_score >= RAISE_THRESHOLD and raise_score >= lower_score + GESTURE_MARGIN:
            return "up", raise_score
        if lower_score >= LOWER_THRESHOLD and lower_score >= raise_score + GESTURE_MARGIN:
            return "down", lower_score
        return "hold", max(raise_score, lower_score)

    votes = [
        arm_vote(KP_LEFT_WRIST, KP_LEFT_ELBOW, KP_LEFT_SHOULDER, KP_LEFT_HIP),
        arm_vote(KP_RIGHT_WRIST, KP_RIGHT_ELBOW, KP_RIGHT_SHOULDER, KP_RIGHT_HIP),
    ]

    strong_votes = [vote for vote, score in votes if vote != "hold"]
    if not strong_votes:
        return "hold"
    if len(strong_votes) == 1:
        return strong_votes[0]

    up_score = max((score for vote, score in votes if vote == "up"), default=0.0)
    down_score = max((score for vote, score in votes if vote == "down"), default=0.0)

    if abs(up_score - down_score) < GESTURE_MARGIN:
        return "hold"
    return "up" if up_score > down_score else "down"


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
    (bbox_xyxy, keypoints_xy, keypoints_conf) or None.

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
            best = (bbox, kp_xy, kp_conf)

    return best

def compute_outputs(bbox_xyxy: np.ndarray) -> float:
    """
    Compute (desiredAngle, desiredSpeed) both in [-1, 1].
    Angle is derived from horizontal offset of bbox centre.
    Speed is set by gesture (caller passes gesture separately).
    """
    cx = (bbox_xyxy[0] + bbox_xyxy[2]) / 2.0
    # Normalise: centre=0, left=-1, right=+1
    angle = (cx - FRAME_W / 2.0) / (FRAME_W / 2.0)
    angle = float(np.clip(angle, -1.0, 1.0))
    return angle

def draw_debug(frame, target, gesture, angle, speed):
    if target is None:
        cv2.putText(frame, "NO TARGET", (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
        return

    bbox, kp_xy, kp_conf = target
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

def main():
    MODEL = "yolo26n-pose.pt"
    TEAM = 3756
    CAMERA_INDEXES = [0, 1]
    CONFIDENCE = 0.5
    TESTING = True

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

    print(f"[init] Opening camera {CAMERA_INDEXES[0]}...")
    cs_inst = cscore.CameraServer
    camera  = cs_inst.startAutomaticCapture(CAMERA_INDEXES[0])
    camera.setResolution(FRAME_W, FRAME_H)
    camera.setFPS(30)

    sink  = cs_inst.getVideo()
    frame = np.zeros((FRAME_H, FRAME_W, 3), dtype=np.uint8)
    print("[init] Camera ready. Starting pipeline...\n")

    last_valid_time = 0.0
    heartbeat = 0
    gesture_window = deque(maxlen=GESTURE_SMOOTHING_WINDOW)

    cap = cv2.VideoCapture(0)

    try:
        while True:
            if TESTING:
                ret, frame = cap.read()
                
                if not ret:
                    print("Error: Failed to grab frame.")
                    break
            else:
                timestamp, frame = sink.grabFrame(frame)

                if timestamp == 0:
                    print(f"[warn] Frame grab failed: {sink.getError()}")
                    time.sleep(0.05)
                    continue

            results = model.predict(
                frame,
                conf=CONFIDENCE,
                classes=[0],       # persons only
                verbose=False,
            )

            target = pick_best_target(results, frame)

            if target is not None:
                bbox, kp_xy, kp_conf = target
                raw_gesture = get_gesture(
                    kp_xy,
                    kp_conf,
                    conf_threshold=GESTURE_CONF_THRESHOLD,
                )
                gesture_window.append(raw_gesture)
                gesture = Counter(gesture_window).most_common(1)[0][0]
                angle   = compute_outputs(bbox)
                speed   = {
                    'up':   APPROACH_SPEED,
                    'down': RETREAT_SPEED,
                    'hold': HOLD_SPEED,
                }[gesture]
                last_valid_time = time.monotonic()
            else:
                gesture = 'hold'
                angle   = 0.0
                speed   = 0.0
                gesture_window.clear()

            if time.monotonic() - last_valid_time > STALENESS_LIMIT_S:
                angle = 0.0
                speed = 0.0

            angle_pub.set(angle)
            speed_pub.set(speed)
            heartbeat += 1
            hb_pub.set(heartbeat)

            debug_frame = frame.copy()
            draw_debug(debug_frame, target, gesture, angle, speed)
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
