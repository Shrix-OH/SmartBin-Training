# Required imports for CV etc
import argparse
from pathlib import Path
import sys
import cv2
from ultralytics import YOLO

# ------------------------------ ROBOTS Imports & IP Setting ----------------------------------------------

import rtde_control
import rtde_receive
import rtde_io
import time
import numpy as np

from VGGripper import grip, release
from splitlib import read_gestures, stable_winner, PAUSE, ACCEPT

ROBOT_IP = "192.168.77.2"

# Split logic from lib file
from splitlib import read_gestures, stable_winner

# ------------------------------ RTDE INIT Stuff ----------------------------------------------

rtde_c = rtde_control.RTDEControlInterface(ROBOT_IP)
rtde_r = rtde_receive.RTDEReceiveInterface(ROBOT_IP)
rtde_io = rtde_io.RTDEIOInterface(ROBOT_IP)

# Read current state - Debug kinda 
actual_q = rtde_r.getActualQ()
actual_pose = rtde_r.getActualTCPPose()
actual_speed = rtde_r.getActualTCPSpeed()
print(f"Current joints: {actual_q}")
print(f"Current TCP:    {actual_pose}")

# -------------------------------------------------------------------------------------

# 0 -> Cubes
# 1 -> Octagon (Technically Octagonal Prism)
# 2 -> Cubes
# 3 -> Mack

# MINIMUM Z IS ~1

# Hover above poses
pose0up = [0.657, -0.253, 0.162, 0.0, 3.14, 0.0]
pose1up = [0.657, -0.152, 0.162, 0.0, 3.14, 0.0]
pose2up = [0.657, -0.048, 0.162, 0.0, 3.14, 0.0]
pose3up = [0.637, 0.052, 0.162, 0.0, 3.14, 0.0]

# Collect items poses
pose0down = [0.657, -0.253, 0.125, 0.0, 3.14, 0.0] 
pose1down = [0.657, -0.152, 0.135, 0.0, 3.14, 0.0]
pose2down = [0.657, -0.048, 0.125, 0.0, 3.14, 0.0]
pose3down = [0.637, 0.052, 0.113, 0.0, 3.14, 0.0]

# TBD - Clear high, avoid colisions
pose0clear = [0.657, -0.253, 0.262, 0.0, 3.14, 0.0]
pose1clear = [0.657, -0.152, 0.262, 0.0, 3.14, 0.0]
pose2clear = [0.657, -0.048, 0.262, 0.0, 3.14, 0.0]
pose3clear = [0.637, 0.052, 0.262, 0.0, 3.14, 0.0]

# add pose above deposit here
poseDrop1 = [0.8, -0.319, 0.3332, 0.0, 3.14, 0.0]
poseDeposit1 = [0.8, -0.319, 0.2332, 2.2, -2.2, 0.0]

poseDrop2 = [0.1792 , -0.506, 0.3539, 0.0, 3.14, 0.0] # now correct positions
poseDeposit2 = [0.1792, -0.506, 0.253, 0.0, 3.14, 0.0]

# Drop location chosen by the drop gesture: [above drop, deposit]
DROP_POSES = {
    1: [poseDrop1, poseDeposit1],
    2: [poseDrop2, poseDeposit2],
}

# Conveyor output numbers against choice options
CONVEYOR_OUTPUT = {
    1: 1,
    2: 0,
}

poseHome = [0.657, -0.087, 0.441, 0.0, 3.14, 0.0] # X

ROBOT_POSE_SEQUENCES = {
    0: [pose0up, pose0down, pose0clear],
    1: [pose1up, pose1down, pose1clear],
    2: [pose2up, pose2down, pose2clear],
    3: [pose3up, pose3down, pose3clear],
}

VOTE_WINDOW_SECONDS = 1.0
MIN_CLASS_VOTES = 15

# Set up parser for command line parameter passing
def parse_args() -> argparse.Namespace:

    # Set up argument parser
    parser = argparse.ArgumentParser(description="Webcam inference with YOLO")

    # Inference parameters
    parser.add_argument("--weights", type=str, required=True, help="Path to trained weights (e.g., runs/train/exp/weights/best.pt)")
    parser.add_argument("--device", type=str, default=None, help="Device: 0, 1 or cpu")
    parser.add_argument("--camera", type=int, default=0, help="Webcam index (0 is default laptop camera, 1 for external USB camera)")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size")
    parser.add_argument("--conf", type=float, default=0.45, help="Confidence threshold")
    parser.add_argument("--iou", type=float, default=0.45, help="NMS IoU threshold")

    return parser.parse_args()

# So speed and acceleration can be changed in one place for moveL
def moveL(pose):
    rtde_c.moveL(pose, speed=0.3, acceleration=0.3)

# To attempt a switch to moveJ incase we want to try            DIDNT GET USED YET
def moveJ(pose):
    rtde_c.moveJ(pose, speed=0.3, acceleration=0.3)

# Pick up one item and put it at the chosen drop location - Logic coveres complete actions for 1 case
def pick_and_drop(item, drop, sleep_time):

    # A lot of sleep statements for transferring control from urp scripts to RDTE and vice versa

    pose_sequence = ROBOT_POSE_SEQUENCES[item]      # Choose correct sequence based off item
    drop_above, drop_deposit = DROP_POSES[drop]     # Choose either drop location 1 or 2 (conveyors)
    print(f"Moving item {item} to drop {drop}")     # Print both options

    # Move to above object
    moveL(pose_sequence[0])

    # Lower to collect
    moveL(pose_sequence[1])

    # Suction cubes or mackrel tin
    print("Vaccuum Grip")
    grip()

    # Below used to reupload script, to avoid robot not moving after running urp scripts
    time.sleep(sleep_time)  # Wait for suction to engage
    rtde_c.reuploadScript() # taken from - https://lego8421.gitlab.io/ur_rtde/api/api.html
    time.sleep(sleep_time)

    # Move up to clear
    moveL(pose_sequence[2])

    # Move to above the deposit location, then lower to deposit (1 of 2 drop locations)
    moveL(drop_above)
    moveL(drop_deposit)

    # Release gripper
    print("Vaccuum Release")
    release()

    time.sleep(sleep_time)
    rtde_c.reuploadScript()
    time.sleep(sleep_time) # Incase this takes a second as conveyor is being weird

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

    # ------------------------------------ Variables for loop logic ------------------------------------
    class_counts = {}           # count votes per class during vote window
    vote_started_at = None      # save time of start of vote for comparison later
    waiting_for_clear = False   # boolean to delay re detections
    item_queue = []             # To queue orders for packaging, as (item, drop) pairs
    sleep_time = 0.3            # sleep time variable
    pause_mode = False          # used for pause logic, boolean to block some

    # Main inference loop
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to read frame from camera")
            break

        # Perform inference
        results = model.predict(source=frame, imgsz=args.imgsz, conf=args.conf, iou=args.iou, verbose=False)
        plotted = results[0].plot()         # Get plotted frame

        # display QOL line etc and calculations
        height, width = plotted.shape[:2]
        split_x = width // 2
        cv2.line(plotted, (split_x, 0), (split_x, height), (0, 255, 255), 2)

        # Text display
        cv2.putText(plotted, "ITEM", (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.putText(plotted, "DROP LOCATION", (split_x + 20, 35),
            cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

        cv2.imshow(window_name, plotted)    # Show the frame with boxes

        # LOGIC FOR ROBOT -----------------------------------------------------------

        # Take detected classes from frame
        boxes = results[0].boxes

        # Any detection at all - used to know when hands have left the frame
        detected_classes = set()
        if boxes is not None and len(boxes) > 0:
            detected_classes = {int(class_id) for class_id in boxes.cls.tolist()}

        # One vote for this frame: ("pair", item, drop), ("control", 4/5) or None
        vote = read_gestures(boxes, frame.shape[1])

        # After an action, wait until hands are removed before voting again
        if waiting_for_clear:                                                                   # - - - - - # If statement for waiting for clear
            if not detected_classes:                                                                        #
                waiting_for_clear = False                                                                   # if yes
                print("Detection cleared; ready for the next gesture.")                                     # keep checking until no detected classes
                                                                                                            # 
        # Otherwise start detecting again                                                                   # if not
        else:                                                                                   # - - - - - # now clear, continue to voting window logic

            # Valid gesture combination this frame
            if vote is not None:                                                                            # Valid vote returned 

                # If first valid vote, start the voting window
                if vote_started_at is None:                                                                 # If vote window hasnt already started (start saved)
                    vote_started_at = time.monotonic()
                    class_counts.clear()

                class_counts[vote] = class_counts.get(vote, 0) + 1                                          # Increment given class vote by 1

            # Voting window finished
            if (vote_started_at is not None and time.monotonic() - vote_started_at >= VOTE_WINDOW_SECONDS): # if voting window has finished (present & current time - start time bigger than 1)

                # Most voted decision, or None if too few votes / a tie
                winner = stable_winner(class_counts, MIN_CLASS_VOTES)

                if winner is None:                                                                          # No valid winner
                    print(f"No clear decision; votes: {class_counts}")

                # 4 on both sides - toggle pause
                elif winner == ("control", PAUSE):                                                          # winner is 2 4s, toggle pause
                    pause_mode = not pause_mode
                    print(f"Pause mode {'ON' if pause_mode else 'OFF'}")
                    waiting_for_clear = True

                # Pausing priority comes before other elifs for detections
                elif pause_mode:                                                                            # If pause mode is on, ignore
                    print(f"Paused; ignoring {winner}")

                # 5 on both sides - run the queue
                elif winner == ("control", ACCEPT):                                                         # If 2 5s, accept queue and begin moves
                    if not item_queue:                                                                      # But only if queue actually has anything in it
                        print("Queue is empty; nothing to run")
                    else:                                                                                   # Now executing moves for queued items
                        print(f"Running queue: {item_queue}")

                        # ---------- DO MOVES HERE (ROBOT STUFF) ----------

                        # hold int count for each unique drop location (2 for now)
                        remaining_by_drop = {
                            drop_id: sum(queued_drop == drop_id for _, queued_drop in item_queue)
                            for drop_id in DROP_POSES
                        }

                        for item, drop in item_queue:                                                       # for uses the 2 values (ints) for item and drop (0-3 and 1-2)
                            pick_and_drop(item, drop, sleep_time)
                            remaining_by_drop[drop] -= 1
                            moveL(poseHome)

                            # If no more items to drop in that location
                            if remaining_by_drop[drop] == 0:                                                # If given drop zone is waiting for no more items
                                conveyor_output = CONVEYOR_OUTPUT[drop]                                     # Turning on allocated conveyor
                                try:
                                    rtde_io.setStandardDigitalOut(conveyor_output, True)                    # Turn conveyor
                                    time.sleep(4)
                                finally:
                                    rtde_io.setStandardDigitalOut(conveyor_output, False)                   # Stop conveyor
                        # ---------- DO MOVES HERE (ROBOT STUFF) ----------
                        
                        # Empty item queue once all moves are done and conveyor has moved
                        item_queue.clear()                                                                  # Clearing queue of items for next run

                    waiting_for_clear = True

                # Normal detection, add to queue(No Duplicates)
                else:                                                                                       # Else for not 4s not 5s , just adding to queue
                    _, item, drop = winner
                    if item in [queued_item for queued_item, _ in item_queue]:
                        print(f"Item {item} already queued, not adding")
                    else:
                        item_queue.append((item, drop))
                        print(f"Item {item} -> drop {drop} added ({class_counts[winner]} frame votes)")
                        print(f"Queue: {item_queue}")

                # Reset values for next loop
                class_counts.clear()                                                                        # Reset all class counts
                vote_started_at = None                                                                      # Reset timestamp for vote start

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
