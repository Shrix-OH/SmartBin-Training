# Code that uses a webcam to perform real-time object detection with YOLO
# Shrix-OH

# Required imports
import argparse
from pathlib import Path
import sys

# Computer vision and YOLOv8 imports
import cv2
from ultralytics import YOLO

# ------------------------------ Connection ----------------------------------------------

import socket
import time

ROBOT_IP = "192.168.77.2"
port = 29999

with socket.create_connection((ROBOT_IP, port), timeout=5) as s:
s.settimeout(10)
print(s.recv(4096).decode().strip())


# ------------------------------ ROBOTS ----------------------------------------------

import rtde_control
import rtde_receive
import rtde_io
import numpy as np


# ─── Connect ───────────────────────────────────────────────
rtde_c = rtde_control.RTDEControlInterface(ROBOT_IP)
rtde_r = rtde_receive.RTDEReceiveInterface(ROBOT_IP)
rtde_io = rtde_io.RTDEIOInterface(ROBOT_IP)

# ─── Read current state ────────────────────────────────────
actual_q = rtde_r.getActualQ()
actual_pose = rtde_r.getActualTCPPose()
actual_speed = rtde_r.getActualTCPSpeed()
print(f"Current joints: {actual_q}")
print(f"Current TCP:    {actual_pose}")

# -------------------------------------------------------------------------------------

# 0 -> Yellow
# 1 -> Red
# 2 -> Blue
# 3 -> Mack

# MINIMUM Z IS ~1

# Hover above poses
pose0up = [0.657, -0.253, 0.162, 0.0, 3.14, 0.0] # X
pose1up = [0.657, -0.152, 0.162, 0.0, 3.14, 0.0]
pose2up = [0.657, 0.048, 0.162, 0.0, 3.14, 0.0]
pose3up = [0.637, 0.052, 0.162, 0.0, 3.14, 0.0]
#pose4up = [0.657, -0.4, 0.441, 0.0, 3.14, 0.0]
#pose5up = [0.5, -0.0, 0.441, 0.0, 3.14, 0.0]

# Collect items poses
pose0down = [0.657, -0.253, 0.125, 0.0, 3.14, 0.0] 
pose1down = [0.657, -0.152, 0.125, 0.0, 3.14, 0.0]
pose2down = [0.657, 0.048, 0.125, 0.0, 3.14, 0.0]
pose3down = [0.637, 0.052, 0.113, 0.0, 3.14, 0.0]
#pose4down = [0.657, -0.4, 0.441, 0.0, 3.14, 0.0]
#pose5down = [0.5, -0.0, 0.441, 0.0, 3.14, 0.0]

# TBD - Clear high, avoid colisions
pose0clear = [0.657, -0.253, 0.192, 0.0, 3.14, 0.0]
pose1clear = [0.657, -0.152, 0.192, 0.0, 3.14, 0.0]
pose2clear = [0.657, 0.048, 0.192, 0.0, 3.14, 0.0]
pose3clear = [0.637, 0.052, 0.192, 0.0, 3.14, 0.0]
#pose4clear = [0.657, -0.4, 0.441, 0.0, 3.14, 0.0]
#pose5clear = [0.5, -0.0, 0.441, 0.0, 3.14, 0.0]


poseDeposit = [0.5, -0.0, 0.441, 0.0, 3.14, 0.0] # TBD
poseHome = [0.657, -0.087, 0.441, 0.0, 3.14, 0.0] # X

ROBOT_POSE_SEQUENCES = {
    0: [pose0up, pose0down, pose0clear],
    1: [pose1up, pose1down, pose1clear],
    2: [pose2up, pose2down, pose2clear],
    3: [pose3up, pose3down, pose3clear],
    #4: [pose4up, pose4down, pose4clear],
    #5: [pose5up, pose5down, pose5clear],
}
VOTE_WINDOW_SECONDS = 1.0
MIN_CLASS_VOTES = 3


def parse_args() -> argparse.Namespace:

    # Set up argument parser
    parser = argparse.ArgumentParser(description="Webcam inference with YOLO")

    # Inference parameters
    parser.add_argument("--weights", type=str, required=True, help="Path to trained weights (e.g., runs/train/exp/weights/best.pt)")
    parser.add_argument("--device", type=str, default=None, help="Device: 0, 0,1 or cpu")
    parser.add_argument("--camera", type=int, default=0, help="Webcam index (0 is default laptop camera, 1 for external USB camera)")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size")
    parser.add_argument("--conf", type=float, default=0.75, help="Confidence threshold")
    parser.add_argument("--iou", type=float, default=0.45, help="NMS IoU threshold")

    return parser.parse_args()

def main() -> None:
    # Parse command-line arguments
    args = parse_args()

    # Validate weights path
    weights_path = Path(args.weights).expanduser().resolve()
    if not weights_path.exists():
        print(f"Weights not found: {weights_path}")
        sys.exit(1)

    # Load the model
    model = YOLO(str(weights_path))
    if args.device is not None:
        model.to(args.device)

    # Open webcam
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"Could not open camera index {args.camera}")
        sys.exit(1)

    # Create display window
    window_name = "YOLOv8 Webcam"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    class_counts = {}
    vote_started_at = None
    waiting_for_clear = False

    # Main inference loop
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to read frame from camera")
            break

        # Perform inference
        results = model.predict(source=frame, imgsz=args.imgsz, conf=args.conf, iou=args.iou, verbose=False)

        # Get plotted frame
        plotted = results[0].plot()

        cv2.imshow(window_name, plotted)


        # LOGIC FOR ROBOT -----------------------------------------------------------

        boxes = results[0].boxes
        detected_classes = set()
        if boxes is not None and len(boxes) > 0:
            detected_classes = {int(class_id) for class_id in boxes.cls.tolist()}

        if waiting_for_clear:
            if not detected_classes:
                waiting_for_clear = False
                print("Detection cleared; ready to confirm another object.")
        else:
            if detected_classes:
                if vote_started_at is None:
                    vote_started_at = time.monotonic()
                    class_counts.clear()

                # Count a class once per frame, even if several boxes have that class.
                for class_id in detected_classes:
                    class_counts[class_id] = class_counts.get(class_id, 0) + 1

            if (
                vote_started_at is not None
                and time.monotonic() - vote_started_at >= VOTE_WINDOW_SECONDS
            ):
                highest_vote_count = max(class_counts.values(), default=0)
                winning_classes = [
                    class_id
                    for class_id, count in class_counts.items()
                    if count == highest_vote_count
                ]

                if highest_vote_count >= MIN_CLASS_VOTES and len(winning_classes) == 1:
                    winning_class = winning_classes[0]
                    pose_sequence = ROBOT_POSE_SEQUENCES.get(winning_class)
                    if pose_sequence:
                        print(
                            f"Class {winning_class} confirmed "
                            f"({highest_vote_count} frame votes); "
                            f"executing {len(pose_sequence)} pose(s)."
                        )

                        # ---------- DO MOVES HERE ----------

                        rtde_c.moveL(pose_sequence[0], speed=0.1, acceleration=0.1)

                        rtde_c.moveL(pose_sequence[1], speed=0.1, acceleration=0.1)

                        # Gripper grab ###############################################################
                        print("Doing a grip")

                        # Load vggrip program
                        s.sendall(b"load vggrip.urp\n")
                        response = s.recv(4096).decode().strip()
                        print("Load:", response)
                        if not response.startswith("Loading program:"):
                        raise RuntimeError("Could not load vggrip.urp")

                        # Apply vacuum
                        s.sendall(b"play\n")
                        response = s.recv(4096).decode().strip()
                        print("Play:", response)
                        if not response.startswith("Starting program"):
                        raise RuntimeError("Could not start vggrip.urp")


                        rtde_c.moveL(pose_sequence[2], speed=0.1, acceleration=0.1)

                        rtde_c.moveL(poseDeposit, speed=0.1, acceleration=0.1)

                        # Release gripper
                        ######################
                        print("Undoing a grip")

                        # Load vgrelease program
                        s.sendall(b"load vgrelease.urp\n")
                        response = s.recv(4096).decode().strip()
                        print("Load:", response)
                        if not response.startswith("Loading program:"):
                        raise RuntimeError("Could not load vgrelease.urp")

                        # Release vacuum
                        s.sendall(b"play\n")
                        response = s.recv(4096).decode().strip()
                        print("Play:", response)
                        if not response.startswith("Starting program"):
                        raise RuntimeError("Could not start vgrelease.urp")

                        rtde_c.moveL(poseHome, speed=0.1, acceleration=0.1)

                        waiting_for_clear = True

                        # ---------- DO MOVES HERE ----------


                    else:
                        print(f"Confirmed class {winning_class} has no pose sequence.")
                else:
                    print("No clear class confirmation; robot will not move.")

                class_counts.clear()
                vote_started_at = None

                




        # Exit on ESC or 'q' key
        key = cv2.waitKey(1) & 0xFF
        if key == 27 or key == ord('q'):
            break

    # Cleanup
    cap.release()
    cv2.destroyAllWindows()

# Run the main function
if __name__ == "__main__":
    main()
