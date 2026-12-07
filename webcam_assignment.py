# Required imports for CV etc
# Shrix-OH

# Required imports
import argparse
from pathlib import Path
import sys

# Computer vision and YOLOv8 imports
import cv2
from ultralytics import YOLO
from gesturesH import gesture_box_side, split_gesture_detect, stable_winner

# ------------------------------ Connection ----------------------------------------------

import socket
import time

ROBOT_IP = "192.168.77.2"
port = 29999

CONVEYOR_OUTPUT0 = 0
CONVEYOR_OUTPUT1 = 1

# ------------------------------ ROBOTS ----------------------------------------------

# 0 -> Yellow
# 1 -> Red
# 2 -> Blue
# 3 -> Mack

# MINIMUM Z IS ~1

# Hover above poses
pose0up = [0.657, -0.253, 0.162, 0.0, 3.14, 0.0] # X
pose1up = [0.657, -0.152, 0.162, 0.0, 3.14, 0.0]
pose2up = [0.657, -0.048, 0.162, 0.0, 3.14, 0.0]
pose3up = [0.637, 0.052, 0.162, 0.0, 3.14, 0.0]
#pose4up = [0.657, -0.4, 0.441, 0.0, 3.14, 0.0] # Not used anymore
#pose5up = [0.5, -0.0, 0.441, 0.0, 3.14, 0.0]   # 4 and 5 are used for pause mode

# Collect items poses
pose0down = [0.657, -0.253, 0.125, 0.0, 3.14, 0.0] 
pose1down = [0.657, -0.152, 0.125, 0.0, 3.14, 0.0]
pose2down = [0.657, -0.048, 0.125, 0.0, 3.14, 0.0]
pose3down = [0.637, 0.052, 0.113, 0.0, 3.14, 0.0]
#pose4down = [0.657, -0.4, 0.441, 0.0, 3.14, 0.0]
#pose5down = [0.5, -0.0, 0.441, 0.0, 3.14, 0.0]

# TBD - Clear high, avoid colisions
pose0clear = [0.657, -0.253, 0.262, 0.0, 3.14, 0.0]
pose1clear = [0.657, -0.152, 0.262, 0.0, 3.14, 0.0]
pose2clear = [0.657, -0.048, 0.262, 0.0, 3.14, 0.0]
pose3clear = [0.637, 0.052, 0.262, 0.0, 3.14, 0.0]
#pose4clear = [0.657, -0.4, 0.441, 0.0, 3.14, 0.0]
#pose5clear = [0.5, -0.0, 0.441, 0.0, 3.14, 0.0]


poseDrop0 = [0.1792 , -0.4930, 0.3539, 0.0, 3.14, 0.0] # now correct positions
poseDeposit0 = [0.1792, -0.4930, 0.253, 0.0, 3.14, 0.0]

poseDrop1 = [0.7978, -0.319, 0.3332, 2.2, -2.2, 0.0]
poseDeposit1 = [0.7978, -0.319, 0.2332, 0.0, 3.14, 0.0]

poseHome = [0.657, -0.087, 0.441, 0.0, 3.14, 0.0] # X


ROBOT_POSE_SEQUENCES = {
    0: [pose0up, pose0down, pose0clear],
    1: [pose1up, pose1down, pose1clear],
    2: [pose2up, pose2down, pose2clear],
    3: [pose3up, pose3down, pose3clear],
    #4: [pose4up, pose4down, pose4clear],
    #5: [pose5up, pose5down, pose5clear],
}

ROBOT_CONVEYOR = {
    1: [poseDrop0, poseDeposit0, CONVEYOR_OUTPUT0],
    2: [poseDrop1, poseDeposit1, CONVEYOR_OUTPUT1],
}


VOTE_WINDOW_SECONDS = 1.0
MIN_CLASS_VOTES = 3
CONVEYOR_RUN_SECONDS = 4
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
    parser.add_argument("--conf", type=float, default=0.45, help="Confidence threshold")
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


class GestureVotes:
    def __init__(self):
        self.reset()

    def reset(self):
        self.counts = {}
        self.started_at = None

    def update(self, gesture, now):
        if gesture is not None:
            if self.started_at is None:
                self.started_at = now
            # Count one gesture or pair per frame.
            self.counts[gesture] = self.counts.get(gesture, 0) + 1

        if self.started_at is None or now - self.started_at < VOTE_WINDOW_SECONDS:
            return None

        winner = stable_winner(self.counts, MIN_CLASS_VOTES)
        self.reset()
        return winner if winner == gesture else None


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

    # Variables for loop logic
    pair_counts = {}
    vote_started_at = None
    control_votes = GestureVotes()
    pause_mode = False
    waiting_for_clear = False
    rtde_c = None
    robot_io = None
    s = None

    # Main inference loop
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to read frame from camera")
            break

        # Show the live camera feed before running inference, which may take a moment.
        center_x = frame.shape[1] // 2
        line_start = (center_x, 0)
        line_end = (center_x, frame.shape[0] - 1)
        preview = frame.copy()
        cv2.line(preview, line_start, line_end, (255, 255, 255), 2)
        cv2.imshow(window_name, preview)
        key = cv2.waitKey(1) & 0xFF
        if key == 27 or key == ord('q'):
            break

        # Perform inference
        results = model.predict(source=frame, imgsz=args.imgsz, conf=args.conf, iou=args.iou, verbose=False)

        # Get plotted frame
        plotted = results[0].plot()

        cv2.line(plotted, line_start, line_end, (255, 255, 255), 2)
        cv2.imshow(window_name, plotted)


        # LOGIC FOR ROBOT -----------------------------------------------------------

        boxes = results[0].boxes
        if boxes is not None and len(boxes) > 0:
            detections = []
            for coordinates, label in zip(boxes.xyxy.tolist(), boxes.cls.tolist()):
                side = gesture_box_side(coordinates, center_x) or "divider"
                detections.append(f"{side}={int(label)}")
            print("Detected: " + ", ".join(detections), flush=True)

        item_ids, conveyor_ids, control_ids = split_gesture_detect(boxes, frame.shape[1])
        now = time.monotonic()

        # Pause and resume are independent of the two-hand pickup selection.
        command = next(iter(control_ids), None)
        confirmed_command = control_votes.update(command, now)
        if confirmed_command == 4:
            pause_mode = True
            print("Paused. Show 5 on either side to resume.")
        elif confirmed_command == 5:
            pause_mode = False
            print("Resumed.")

        # Logic for during / after detection
        if waiting_for_clear:
            if boxes is None or len(boxes) == 0:
                waiting_for_clear = False
                print("Detection cleared; ready to confirm another object.")

        # Otherwise start detecting again
        elif not pause_mode and command is None:
            # Both hands have to be detected in the same frame to count a pair.
            pair = (next(iter(item_ids)), next(iter(conveyor_ids))) if item_ids and conveyor_ids else None
            if pair is not None:
                # If first detected, start voting
                if vote_started_at is None:
                    vote_started_at = now
                pair_counts[pair] = pair_counts.get(pair, 0) + 1

            # If time elapsed, take the pair with the highest votes.
            if vote_started_at is not None and now - vote_started_at >= VOTE_WINDOW_SECONDS:
                winning_pair = stable_winner(pair_counts, MIN_CLASS_VOTES)
                highest_vote_count = pair_counts.get(winning_pair, 0)
                pair_counts.clear()
                vote_started_at = None

                # Confirm only if the winning pair is still visible.
                if winning_pair is not None and winning_pair == pair:
                    pickup, conveyor = winning_pair
                    pose_sequence = ROBOT_POSE_SEQUENCES.get(pickup)
                    conveyor_sequence = ROBOT_CONVEYOR.get(conveyor)
                    if pose_sequence and conveyor_sequence:
                        print(
                            f"Pickup {pickup}, conveyor {conveyor} confirmed. "
                            f"({highest_vote_count} frame votes)"
                        )

                        # ---------- DO MOVES HERE ----------

                        if rtde_c is None or s is None:
                            rtde_c, rtde_r, robot_io, s = connect_robot()

                        # Move to above object
                        move_l(rtde_c, pose_sequence[0])

                        # Lower to collect
                        move_l(rtde_c, pose_sequence[1])

                        # Gripper grab ###############################################################
                        print("Vacuum Grip")

                        run_dashboard_program(s, "vggrip.urp", rtde_c)

                        # Move up to clear
                        move_l(rtde_c, pose_sequence[2])

                        # Add pose for above the drop, then lower to next one
                        move_l(rtde_c, conveyor_sequence[0])
                        move_l(rtde_c, conveyor_sequence[1])

                        # Release gripper
                        ######################
                        print("Vacuum Release")

                        run_dashboard_program(s, "vgrelease.urp", rtde_c)

                        print(f"Release done; running conveyor {conveyor} for {CONVEYOR_RUN_SECONDS} seconds.", flush=True)
                        # Start Conveyor moving here
                        try:
                            if not robot_io.setStandardDigitalOut(conveyor_sequence[2], True):
                                raise RuntimeError(f"Could not start conveyor {conveyor}.")
                            time.sleep(CONVEYOR_RUN_SECONDS)
                        finally:
                            if not robot_io.setStandardDigitalOut(conveyor_sequence[2], False):
                                print(f"Could not turn off conveyor {conveyor}.", file=sys.stderr)
                        print("Moving home...", flush=True)
                        move_l(rtde_c, poseHome)
                        print("Home reached. Waiting until the camera sees no objects "
                              "before the next pick.", flush=True)

                        waiting_for_clear = True

                        # ---------- DO MOVES HERE (ROBOT STUFF) ----------

                    else:
                        print(f"Missing pose sequence for pickup {pickup} or conveyor {conveyor}.")

        else:
            # Pause or a control gesture clears any pending pickup votes.
            pair_counts.clear()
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
