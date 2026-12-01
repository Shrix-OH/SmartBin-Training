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

# ------------------------------ ROBOTS ----------------------------------------------

# 0 -> Yellow
# 1 -> Red
# 2 -> Blue
# 3 -> Mack

# MINIMUM Z IS ~1

# Hover above poses
pose0up = [0.657, -0.253, 0.262, 0.0, 3.14, 0.0] # X
pose1up = [0.657, -0.152, 0.262, 0.0, 3.14, 0.0]
pose2up = [0.657, -0.048, 0.262, 0.0, 3.14, 0.0]
pose3up = [0.637, 0.052, 0.262, 0.0, 3.14, 0.0]
#pose4up = [0.657, -0.4, 0.441, 0.0, 3.14, 0.0]
#pose5up = [0.5, -0.0, 0.441, 0.0, 3.14, 0.0]

# Collect items poses
pose0down = [0.657, -0.253, 0.125, 0.0, 3.14, 0.0] 
pose1down = [0.657, -0.152, 0.125, 0.0, 3.14, 0.0]
pose2down = [0.657, -0.048, 0.125, 0.0, 3.14, 0.0]
pose3down = [0.637, 0.052, 0.113, 0.0, 3.14, 0.0]
#pose4down = [0.657, -0.4, 0.441, 0.0, 3.14, 0.0]
#pose5down = [0.5, -0.0, 0.441, 0.0, 3.14, 0.0]

# TBD - Clear high, avoid colisions
pose0clear = [0.657, -0.253, 0.192, 0.0, 3.14, 0.0]
pose1clear = [0.657, -0.152, 0.192, 0.0, 3.14, 0.0]
pose2clear = [0.657, -0.048, 0.192, 0.0, 3.14, 0.0]
pose3clear = [0.637, 0.052, 0.192, 0.0, 3.14, 0.0]
#pose4clear = [0.657, -0.4, 0.441, 0.0, 3.14, 0.0]
#pose5clear = [0.5, -0.0, 0.441, 0.0, 3.14, 0.0]


poseDeposit = [0.405, 0.360, 0.201, 0.0, 3.14, 0.0] # TBD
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
DASHBOARD_PROGRAM_TIMEOUT_SECONDS = 60
PROGRAM_START_GRACE_SECONDS = 1.0


def parse_args() -> argparse.Namespace:

    # Set up argument parser
    parser = argparse.ArgumentParser(description="Webcam inference with YOLO")

    # Inference parameters
    parser.add_argument("--weights", type=str, required=True, help="Path to trained weights (e.g., runs/train/exp/weights/best.pt)")
    parser.add_argument("--device", type=str, default=None, help="Device: 0, 0,1 or cpu")
    parser.add_argument("--camera", type=int, default=0, help="Webcam index (0 is default laptop camera, 1 for external USB camera)")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size")
    parser.add_argument("--conf", type=float, default=0.55, help="Confidence threshold")
    parser.add_argument("--iou", type=float, default=0.45, help="NMS IoU threshold")

    return parser.parse_args()


def dashboard_command(s: socket.socket, command: str) -> str:
    s.sendall(f"{command}\n".encode())
    response = s.recv(4096).decode().strip()
    if not response:
        raise ConnectionError(f"No response to dashboard command: {command}")
    return response


def connect_robot():
    import rtde_control
    import rtde_receive
    import rtde_io

    print(f"Connecting to robot at {ROBOT_IP}...", flush=True)
    control = rtde_control.RTDEControlInterface(ROBOT_IP)
    receive = rtde_receive.RTDEReceiveInterface(ROBOT_IP)
    io = rtde_io.RTDEIOInterface(ROBOT_IP)

    print(f"Current joints: {receive.getActualQ()}")
    print(f"Current TCP:    {receive.getActualTCPPose()}")

    dashboard = socket.create_connection((ROBOT_IP, port), timeout=5)
    dashboard.settimeout(10)
    print("Robot dashboard:", dashboard.recv(4096).decode().strip())
    return control, receive, io, dashboard


def run_dashboard_program(s: socket.socket, program_name: str, rtde_c=None) -> None:
    # Playing a .urp via the dashboard kills the ur_rtde control script, so stop it
    # cleanly first and re-upload it afterwards so later moveL calls still work.
    if rtde_c is not None:
        rtde_c.stopScript()
    try:
        _play_and_wait(s, program_name)
    finally:
        if rtde_c is not None:
            _restore_rtde_control(rtde_c)


def _restore_rtde_control(rtde_c, attempts: int = 3, timeout: float = 5.0) -> None:
    # Re-upload the ur_rtde control script and wait until it is actually running,
    # otherwise the next moveL silently returns False and the robot does nothing.
    for attempt in range(1, attempts + 1):
        print("Re-uploading RTDE control script...", flush=True)
        rtde_c.reuploadScript()
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if rtde_c.isProgramRunning():
                print("RTDE control script running again.")
                return
            time.sleep(0.1)
        print(f"RTDE control script not running yet (attempt {attempt}); retrying...")
    raise RuntimeError("Could not restart the RTDE control script after gripper program.")


def move_l(rtde_c, pose, speed=0.3, acceleration=0.3) -> None:
    # moveL returns False instead of raising when it fails, so check it.
    if not rtde_c.moveL(pose, speed, acceleration):
        raise RuntimeError(f"moveL to {pose} failed (is the RTDE control script running?)")


def _wait_until_not_running(s: socket.socket, timeout: float = 5.0) -> None:
    # After stopScript() the robot may still report a running program for a moment.
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if "false" in dashboard_command(s, "running").lower():
            return
        time.sleep(0.1)
    print("Warning: robot still reports a running program; trying anyway.")


def _play_and_wait(s: socket.socket, program_name: str) -> None:
    _wait_until_not_running(s)

    load_response = dashboard_command(s, f"load {program_name}")
    print("Load:", load_response)
    if not load_response.startswith("Loading program:"):
        raise RuntimeError(f"Could not load {program_name}: {load_response}")

    # The program may still be loading, so retry play a few times.
    for attempt in range(10):
        time.sleep(0.3)
        play_response = dashboard_command(s, "play")
        print("Play:", play_response)
        if play_response.startswith("Starting program"):
            break
    else:
        raise RuntimeError(f"Could not start {program_name}: {play_response}")

    started_at = time.monotonic()
    deadline = started_at + DASHBOARD_PROGRAM_TIMEOUT_SECONDS
    saw_playing = False
    while time.monotonic() < deadline:
        state_response = dashboard_command(s, "programState")
        state = state_response.upper()
        if "PLAYING" in state:
            saw_playing = True
        elif "STOPPED" in state and (
            saw_playing or time.monotonic() - started_at >= PROGRAM_START_GRACE_SECONDS
        ):
            # Short programs (like vgrelease) can finish before we ever see PLAYING,
            # so STOPPED after the grace period also counts as finished.
            print(f"{program_name} finished.", flush=True)
            return
        elif "PAUSED" in state:
            raise RuntimeError(f"{program_name} paused: {state_response}")
        elif "STOPPED" not in state:
            raise RuntimeError(
                f"Unexpected program state for {program_name}: {state_response}"
            )
        time.sleep(0.25)

    # Program never stopped (e.g. "Program Loops Forever" is checked) - stop it.
    print("Stop:", dashboard_command(s, "stop"))
    raise TimeoutError(
        f"Timed out waiting for {program_name} to finish "
        f"(last state: {state_response})"
    )


def main() -> None:
    # Parse command-line arguments
    args = parse_args()

    print("Starting webcam assignment...", flush=True)

    # Validate weights path
    weights_path = Path(args.weights).expanduser().resolve()
    if not weights_path.exists():
        print(f"Weights not found: {weights_path}")
        sys.exit(1)

    # Load the model
    print(f"Loading model: {weights_path}", flush=True)
    model = YOLO(str(weights_path))
    if args.device is not None:
        model.to(args.device)

    # Open webcam
    print(f"Opening camera index {args.camera}...", flush=True)
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"Could not open camera index {args.camera}")
        sys.exit(1)

    # Create display window
    window_name = "YOLOv8 Webcam"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    print("Camera opened. Starting inference; press q or ESC to quit.", flush=True)

    class_counts = {}
    vote_started_at = None
    waiting_for_clear = False
    rtde_c = None
    rtde_r = None
    robot_io = None
    s = None

    # Main inference loop
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to read frame from camera")
            break

        # Show the live camera feed before running inference, which may take a moment.
        cv2.imshow(window_name, frame)
        key = cv2.waitKey(1) & 0xFF
        if key == 27 or key == ord('q'):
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

                        if rtde_c is None or s is None:
                            rtde_c, rtde_r, robot_io, s = connect_robot()

                        move_l(rtde_c, pose_sequence[0])

                        move_l(rtde_c, pose_sequence[1])

                        # Gripper grab ###############################################################
                        print("Doing a grip")

                        run_dashboard_program(s, "vggrip.urp", rtde_c)

                        move_l(rtde_c, pose_sequence[2])

                        move_l(rtde_c, poseDeposit)

                        # Release gripper
                        ######################
                        print("Undoing a grip")

                        run_dashboard_program(s, "vgrelease.urp", rtde_c)

                        print("Release done; moving home...", flush=True)
                        move_l(rtde_c, poseHome)
                        print("Home reached. Waiting until the camera sees no objects "
                              "before the next pick.", flush=True)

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
    if s is not None:
        s.close()

# Run the main function
if __name__ == "__main__":
    main()
