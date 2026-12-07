# Required imports for CV etc
import argparse
from pathlib import Path
import sys
import cv2
from ultralytics import YOLO

# ------------------------------ ROBOTS Imports ----------------------------------------------

import rtde_control
import rtde_receive
import rtde_io
import time
import numpy as np

from VGGripper import grip, release

ROBOT_IP = "192.168.77.2"
CONVEYOR_OUTPUT = 1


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
poseDrop = [0.7978, -0.319, 0.3332, 0.0, 3.14, 0.0]
poseDeposit = [0.7978, -0.319, 0.2332, 2.2, -2.2, 0.0]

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
MIN_CLASS_VOTES = 15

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
    rtde_c.moveL(pose, speed=0.3, acceleration=0.3)

# To attempt a switch to moveJ incase we want to try
def moveJ(pose):
    rtde_c.moveJ(pose, speed=0.3, acceleration=0.3)

def detect_class_from_frame():
    print("Doing detection")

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
    class_counts = {}
    vote_started_at = None
    waiting_for_clear = False

    # To queue orders for packaging
    item_queue = []
    list_accepted = False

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

        cv2.imshow(window_name, plotted)


        # LOGIC FOR ROBOT -----------------------------------------------------------

        # Take detected classes from frame
        boxes = results[0].boxes

        # Remove duplicates
        detected_classes = set()

        if boxes is not None and len(boxes) > 0:
            detected_classes = {int(class_id) for class_id in boxes.cls.tolist()}

        # Logic for during / after detection
        if waiting_for_clear:
            if not detected_classes:
                waiting_for_clear = False
                print("Detection cleared; ready to confirm another object.")
        
        # Otherwise start detecting again
        else:

            # Items detected
            if detected_classes:

                # If first detected, start voting
                if vote_started_at is None:
                    vote_started_at = time.monotonic()
                    class_counts.clear()

                # Count a class once per frame, even if multiple present
                for class_id in detected_classes:
                    class_counts[class_id] = class_counts.get(class_id, 0) + 1

            # if time elapsed
            if (
                vote_started_at is not None
                and time.monotonic() - vote_started_at >= VOTE_WINDOW_SECONDS
            ):
                # Take detection with highest votes
                winning_class = max(class_counts, key=class_counts.get, default=None)

                # Get count of winner
                highest_vote_count = class_counts.get(winning_class, 0)

                # Make sure detected item meets minimum vote threshold
                if highest_vote_count >= MIN_CLASS_VOTES:

                    if winning_class == 5:
                        list_accepted = True

                    # ADD TO THE LIST
                    if winning_class != 4 and winning_class != 5 and winning_class not in item_queue:
                        item_queue.append(winning_class)
                        print(f"Class {winning_class} confirmed ({highest_vote_count} frame votes); added to queue.")
                        print(f"List of items: {item_queue}")

                    if list_accepted and len(item_queue) > 0:
                        for i in item_queue:


                            # Load the list of poses for the detected class
                            # pose_sequence = ROBOT_POSE_SEQUENCES.get(winning_class)
                            pose_sequence = ROBOT_POSE_SEQUENCES.get(i)


                            """
                            # Pause Logic - 4 pauses, 5 unpauses
                            if winning_class == 4:
                                print("4 detected, now pauisng")
                                pause_mode = True
                            elif winning_class == 5:
                                print("5 detected, unpausing")
                                pause_mode = False
                            """

                            # If as 4 and 5 dont have pose sequences (Yet?!?)
                            if pose_sequence and pause_mode == False:
                                print(
                                    f"Class {winning_class} confirmed "
                                    f"({highest_vote_count} frame votes); "
                                    f"executing {len(pose_sequence)} pose(s)."
                                )

                                # ---------- DO MOVES HERE (ROBOT STUFF) ----------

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
                                moveL(poseDrop) # Move to deposit location

                                #time.sleep(0.5) # Debugging wait

                                # This needs to move to new deposit location (possibly needs a pose before it)
                                #rtde_c.moveL(poseDeposit, speed=0.3, acceleration=0.3)
                                moveL(poseDeposit)


                                #time.sleep(0.5) # Debugging wait - removed temp

                                # Release gripper
                                print("Vaccuum Release")
                                release()

                                time.sleep(sleep_time) # Debugging wait
                                rtde_c.reuploadScript()
                                time.sleep(sleep_time) # Debug statement incase this takes a second as conveyor is being weird

                        # Start Conveyor moving here
                        rtde_io.setStandardDigitalOut(CONVEYOR_OUTPUT, True) #turns on conveyor
                        try:
                            #rtde_c.moveL(poseHome, speed=0.3, acceleration=0.3) #Return while conveyor runs
                            moveL(poseHome) #Return while conveyor runs
                        except Exception as e:
                            print(f"Error trying to move home while running conveyor: {e}")
                        finally:
                             rtde_io.setStandardDigitalOut(CONVEYOR_OUTPUT, False) #turns off conveyor

                        waiting_for_clear = True

                        # Empty item queue
                        item_queue.clear()

                        # Resetting boolean for loop
                        list_accepted = False

                        # ---------- DO MOVES HERE (ROBOT STUFF) ----------

                    # 4 or 5 detected
                    else:
                        # print(f"Confirmed class {winning_class} has no pose sequence")

                        print("Duplicate, not adding to queue")
                        #print(f"Pause mode is enabled: winner:{winning_class} - votes:{highest_vote_count}")

                # Hasnt met min threshold
                else:
                    # Debug print
                    print(f"No clear class confirmation; robot will not move: winner:{winning_class} - votes:{highest_vote_count}")

                # Reset values for next loop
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
