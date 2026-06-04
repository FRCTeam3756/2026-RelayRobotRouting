"""
Copyright (c) FRC Team 3756 RamFerno.
Open Source Software; you can modify and/or share it under the terms of
the license viewable in the root directory of this project.
"""

import time

import numpy as np
import ntcore

import cv2
from ultralytics import YOLO

from constants.detection import Constants
from constants.detection import RobotCommand
from constants.display import DisplayConstants
from constants.model import ModelConstants
from constants.pathfinding import PathfindingConstants
from logs.logging_setup import setup_logger
from src.camera_manager import CameraManager
from src.classifier import Classifier
from src.detector import Detector
from src.gui import GUI
from src.networktable import NetworkTable
from src.pathfinder import Pathfinder


def main():
    logger = setup_logger()

    print(f"[init] Loading model: {ModelConstants.MODEL}")
    model = YOLO(ModelConstants.MODEL)
    print("[init] Model ready.")

    camera_manager = CameraManager()
    gui = GUI()
    pathfinder = Pathfinder()
    detector = Detector()
    classifier = Classifier()
    network_table = NetworkTable()

    sources = camera_manager.open_camera_sources()
    print("[init] Cameras ready using OpenCV VideoCapture. Starting pipeline...\n")

    last_valid_time = 0.0
    heartbeat = 0

    try:
        while True:
            detections = []
            debug_frames = []

            for source in sources:
                ret, frame = camera_manager.read_camera_frame(source)
                if not ret:
                    label = source["camera"]["label"]
                    print(f"[warn] {label} frame grab failed.")
                    continue

                results = model.predict(
                    frame,
                    conf=ModelConstants.PREDICTION_CONFIDENCE_THRESHOLD,
                    classes=[0],       # persons only
                    verbose=False,
                )

                target = detector.pick_best_target(results, frame)
                if target is not None:
                    bbox, kp_xy, kp_conf, area = target
                    command = classifier.get_command(
                        kp_xy,
                        kp_conf,
                        conf_threshold=ModelConstants.GESTURE_CONFIDENCE_THRESHOLD,
                    )
                    angle = pathfinder.compute_outputs(bbox, source["camera"]["mount_deg"])
                    speed = PathfindingConstants.WAIT_SPEED if command == RobotCommand.WAIT else PathfindingConstants.APPROACH_SPEED
                    detections.append({
                        "area": area,
                        "command": command,
                        "angle": angle,
                        "speed": speed,
                        "target": target,
                        "camera": source["camera"],
                    })
                else:
                    command = RobotCommand.WAIT
                    angle = 0.0
                    speed = 0.0

                debug_frame = frame.copy()
                gui.draw_debug(
                    debug_frame,
                    target,
                    command,
                    angle,
                    speed,
                    camera_label=source["camera"]["label"],
                    camera_mount_deg=source["camera"]["mount_deg"],
                )
                debug_frames.append(debug_frame)

            if detections:
                best = max(detections, key=lambda item: item["area"])
                target = best["target"]
                command = best["command"]
                angle = best["angle"]
                speed = best["speed"]
                last_valid_time = time.monotonic()
            else:
                target = None
                command = RobotCommand.WAIT
                angle = 0.0
                speed = 0.0

            if time.monotonic() - last_valid_time > ModelConstants.STALENESS_LIMIT_S:
                angle = 0.0
                speed = 0.0
            
            heartbeat += 1

            network_table.set_angle(angle)
            network_table.set_speed(speed)
            network_table.set_hb(heartbeat)

            if debug_frames:
                debug_frame = gui._stack_debug_frames(debug_frames)
            else:
                debug_frame = np.zeros(
                    (DisplayConstants.FRAME_H, DisplayConstants.FRAME_W, 3), dtype=np.uint8)
                cv2.putText(debug_frame, "NO CAMERA FRAMES", (10, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)

            cv2.imshow("FRC Vision Pipeline", debug_frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    except KeyboardInterrupt:
        print("\n[info] Shutting down...")
    finally:
        network_table.set_angle(0.0)
        network_table.set_speed(0.0)
        camera_manager.release_camera_sources(sources)
        cv2.destroyAllWindows()
        print("[info] Published 0.0, 0.0 and exited cleanly.")


if __name__ == "__main__":
    main()
