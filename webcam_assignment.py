# Required imports for CV etc
import argparse
from pathlib import Path
import sys
import cv2
from ultralytics import YOLO
from gesturesH import gesture_box_side, split_gesture_detect, stable_winner

# ------------------------------ ROBOTS Imports ----------------------------------------------

import rtde_control
import rtde_receive
import rtde_io
import time
import numpy as np

from VGGripper import grip, release

ROBOT_IP = "192.168.77.2"
CONVEYOR_OUTPUT0 = 0
CONVEYOR_OUTPUT1 = 1


# ------------------------------ R ----------------------------------------------

rtde_c = rtde_control.RTDEControlInterface(ROBOT_IP)
rtde_r = rtde_receive.RTDEReceiveInterface(ROBOT_IP)
rtde_io = rtde_io.RTDEIOInterface(ROBOT_IP)

# ─── Read current state - Debug kinda ────────────────────────────────────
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

# add pose above deposit here
# ----------------------------
poseDrop0 = [0.1792 , -0.4930, 0.3539, 0.0, 3.14, 0.0] # now correct positions
poseDeposit0 = [0.1792, -0.4930, 0.253, 0.0, 3.14, 0.0]

poseDrop1 = [0.7978, -0.319, 0.3332, 2.2, -2.2, 0.0]
poseDeposit1 = [0.7978, -0.319, 0.2332, 2.2, -2.2, 0.0]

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

# So speed and acceleration can be changed in one place
def moveL(pose):
    if not rtde_c.moveL(pose, speed=0.3, acceleration=0.3):
        raise RuntimeError(f"moveL to {pose} failed")

# To attempt a switch to moveJ incase we want to try
def moveJ(pose):
    rtde_c.moveJ(pose, speed=0.3, acceleration=0.3)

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

    # Variables for loop logic
    pair_counts = {}
    control_votes = GestureVotes()
    vote_started_at = None
    waiting_for_clear = False

    sleep_time = 0.3

    pause_mode = False # used for pause logic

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

        center_x = frame.shape[1] // 2
        cv2.line(plotted, (center_x, 0), (center_x, frame.shape[0] - 1), (255, 255, 255), 2)
        cv2.imshow(window_name, plotted)


        # LOGIC FOR ROBOT -----------------------------------------------------------

        # Take detected classes from frame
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

                        # Move to above object
                        #rtde_c.moveL(pose_sequence[0], speed=0.3, acceleration=0.3)
                        moveL(pose_sequence[0])

                        # Lower to collect
                        #rtde_c.moveL(pose_sequence[1], speed=0.3, acceleration=0.3)
                        moveL(pose_sequence[1])

                        # Suction cubes or mackrel tin
                        print("Vaccuum Grip")
                        grip()

                        # Below used to reupload script, to avoid robot not moving after running urp scripts
                        time.sleep(sleep_time)  # Wait for suction to engage - removed temp
                        rtde_c.reuploadScript() # taken from - https://lego8421.gitlab.io/ur_rtde/api/api.html
                        time.sleep(sleep_time)

                        # Move up to clear
                        #rtde_c.moveL(pose_sequence[2], speed=0.3, acceleration=0.3)
                        moveL(pose_sequence[2])

                        #time.sleep(0.5) # Debugging wait

                        # Add pose for above the drop, then lower to next one
                        #rtde_c.moveL(poseDrop, speed=0.3, acceleration=0.3) # Move to above the deposit location
                        moveL(conveyor_sequence[0]) # Move to above the deposit location

                        #time.sleep(0.5) # Debugging wait

                        # This needs to move to new deposit location (possibly needs a pose before it)
                        #rtde_c.moveL(poseDeposit, speed=0.3, acceleration=0.3)
                        moveL(conveyor_sequence[1])


                        #time.sleep(0.5) # Debugging wait - removed temp

                        # Release gripper
                        print("Vaccuum Release")
                        release()

                        time.sleep(sleep_time) # Debugging wait
                        rtde_c.reuploadScript()
                        time.sleep(sleep_time) # Debug statement incase this takes a second as conveyor is being weird

                        # Start Conveyor moving here
                        rtde_io.setStandardDigitalOut(conveyor_sequence[2], True) #turns on conveyor
                        time.sleep(1)
                        try:
                            #rtde_c.moveL(poseHome, speed=0.3, acceleration=0.3) #Return while conveyor runs
                            moveL(poseHome) #Return while conveyor runs
                        except Exception as e:
                            print(f"Error trying to move home while running conveyor: {e}")
                        finally:
                             rtde_io.setStandardDigitalOut(conveyor_sequence[2], False) #turns off conveyor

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

# Run the main function
if __name__ == "__main__":
    main()
