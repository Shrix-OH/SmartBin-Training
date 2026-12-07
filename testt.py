# Standard Python tools for command-line options and file paths.
import argparse
from pathlib import Path
import sys

# Stopwatch used to measure the gesture voting window.
import time

# OpenCV reads and displays webcam frames.
import cv2

# Ultralytics loads the trained YOLO gesture model.
from ultralytics import YOLO


# How long to collect gestures before choosing a winner.
VOTE_WINDOW_SECONDS = 1.0

# A gesture must be seen this many times before it is confirmed.
MIN_CLASS_VOTES = 5


def parse_args() -> argparse.Namespace:
    """Read all webcam and YOLO options from the command line."""
    parser = argparse.ArgumentParser(description="Split-screen gesture test")

    # Required: path to the trained YOLO gesture .pt file.
    parser.add_argument("--weights", type=str, required=True,
                        help="Path to trained .pt weights")

    # Optional: choose GPU 0, another GPU, or CPU.
    parser.add_argument("--device", type=str, default=None,
                        help="Device: 0, 0,1 or cpu")

    # Optional: webcam index, where 0 is usually the default camera.
    parser.add_argument("--camera", type=int, default=0,
                        help="Webcam index")

    # Optional: size used to resize frames for YOLO inference.
    parser.add_argument("--imgsz", type=int, default=640,
                        help="Inference image size")

    # Optional: minimum confidence needed for YOLO to accept a gesture.
    parser.add_argument("--conf", type=float, default=0.25,
                        help="Confidence threshold")

    # Optional: amount of overlap allowed before YOLO removes duplicate boxes.
    parser.add_argument("--iou", type=float, default=0.45,
                        help="NMS IoU threshold")

    return parser.parse_args()


def split_gesture_detect(boxes, frame_width):
    """Separate item, conveyor, and control gestures using screen position."""
    # Sets keep each gesture ID only once within the current frame.
    item_ids = set()
    conveyor_ids = set()
    control_ids = set()

    # There are no gestures if YOLO found no boxes.
    if boxes is None:
        return item_ids, conveyor_ids, control_ids

    # The camera frame is divided exactly in half horizontally.
    split_x = frame_width // 2

    # box coordinates and class IDs are returned in matching list positions.
    for coordinates, class_value in zip(boxes.xyxy.tolist(), boxes.cls.tolist()):
        # Convert the YOLO class tensor value into an ordinary integer.
        class_id = int(class_value)

        # Gestures 4 and 5 are global controls, so side position is ignored.
        if class_id in (4, 5):
            control_ids.add(class_id)
            continue

        # The left/right edge values can be used to find the box centre.
        center_x = (coordinates[0] + coordinates[2]) / 2

        # Gestures 1 and 2 on the left select conveyor 1 or conveyor 2.
        if center_x < split_x and class_id in (1, 2):
            conveyor_ids.add(class_id)

        # Gestures 0-3 on the right select one of the four pickup items.
        elif center_x >= split_x and class_id in (0, 1, 2, 3):
            item_ids.add(class_id)

    return item_ids, conveyor_ids, control_ids


def stable_winner(votes):
    """Return one strong, unique gesture winner from the vote dictionary."""
    # An empty dictionary means no gesture was counted.
    if not votes:
        return None

    # Find the largest number of frames for a gesture.
    highest_count = max(votes.values())

    # Find every gesture that reached that highest count.
    winners = [
        class_id for class_id, count in votes.items()
        if count == highest_count
    ]

    # A choice is stable only if it reached the threshold and has no tie.
    if highest_count >= MIN_CLASS_VOTES and len(winners) == 1:
        return winners[0]

    # A weak or tied choice is not allowed to trigger a confirmed selection.
    return None


def main() -> None:
    # Parse command-line values such as --weights and --camera.
    args = parse_args()

    # Convert the weights path to an absolute path and verify that it exists.
    weights_path = Path(args.weights).expanduser().resolve()
    if not weights_path.exists():
        print(f"Weights not found: {weights_path}")
        sys.exit(1)

    # Load the trained gesture YOLO model.
    model = YOLO(str(weights_path))

    # Move inference to the requested GPU or CPU if --device was provided.
    if args.device is not None:
        model.to(args.device)

    # Open the selected webcam.
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"Could not open camera index {args.camera}")
        sys.exit(1)

    # Create the window used to show the split-screen YOLO preview.
    window_name = "Split-Screen Gesture Test"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    # Separate dictionaries allow item, conveyor, and control votes to run.
    item_votes = {}
    conveyor_votes = {}
    control_votes = {}

    # One stopwatch records the start of the current one-second vote window.
    vote_started_at = None

    # These variables retain confirmed choices between frames.
    selected_item = None
    selected_conveyor = None
    paused = False

    while True:
        # Read one webcam frame; ret is False if the camera stops supplying it.
        ret, frame = cap.read()
        if not ret:
            print("Failed to read frame from camera")
            break

        # Send the frame to YOLO and receive boxes, classes, and confidences.
        results = model.predict(
            source=frame,
            imgsz=args.imgsz,
            conf=args.conf,
            iou=args.iou,
            verbose=False,
        )

        # Draw YOLO boxes and labels onto a copy of the webcam frame.
        plotted = results[0].plot()

        # Store the frame dimensions and calculate the exact screen midpoint.
        frame_height, frame_width = frame.shape[:2]
        split_x = frame_width // 2

        # Draw a yellow vertical line to show the item/conveyor boundary.
        cv2.line(
            plotted,
            (split_x, 0),
            (split_x, frame_height),
            (0, 255, 255),
            2,
        )

        # Display the currently latched selections in the window.
        cv2.putText(
            plotted,
            f"Item: {selected_item}  Conveyor: {selected_conveyor}  Paused: {paused}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
        )

        # Read the YOLO detections for this frame.
        boxes = results[0].boxes

        # Show every raw YOLO class and confidence for debugging.
        raw_detections = []
        if boxes is not None and len(boxes) > 0:
            for class_value, confidence in zip(boxes.cls.tolist(), boxes.conf.tolist()):
                raw_detections.append(f"{int(class_value)}:{confidence:.2f}")

        cv2.putText(
            plotted,
            "Raw: " + (", ".join(raw_detections) if raw_detections else "none"),
            (10, 65),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            2,
        )

        # Sort each detected gesture into item, conveyor, or control lists.
        item_ids, conveyor_ids, control_ids = split_gesture_detect(
            boxes,
            frame_width,
        )

        # Count visible choices only after at least one valid gesture appears.
        if item_ids or conveyor_ids or control_ids:
            # Start the window on the first frame containing a valid gesture.
            if vote_started_at is None:
                vote_started_at = time.monotonic()

                # Clear previous counts so this window starts from zero.
                item_votes.clear()
                conveyor_votes.clear()
                control_votes.clear()

            # Add one vote for each item gesture visible in this frame.
            for class_id in item_ids:
                item_votes[class_id] = item_votes.get(class_id, 0) + 1

            # Add one vote for each conveyor gesture visible in this frame.
            for class_id in conveyor_ids:
                conveyor_votes[class_id] = conveyor_votes.get(class_id, 0) + 1

            # Add one vote for pause or resume if it is visible in this frame.
            for class_id in control_ids:
                control_votes[class_id] = control_votes.get(class_id, 0) + 1

        # After one second, try to confirm item, conveyor, and control choices.
        if (
            vote_started_at is not None
            and time.monotonic() - vote_started_at >= VOTE_WINDOW_SECONDS
        ):
            item_choice = stable_winner(item_votes)
            conveyor_choice = stable_winner(conveyor_votes)
            control_choice = stable_winner(control_votes)

            # Store a confirmed item selection in its persistent variable.
            if item_choice is not None:
                selected_item = item_choice
                print(f"Item selected: {item_choice}")

            # Store a confirmed conveyor selection in its persistent variable.
            if conveyor_choice is not None:
                selected_conveyor = conveyor_choice
                print(f"Conveyor selected: {conveyor_choice}")

            # Gesture 4 pauses; gesture 5 resumes.
            if control_choice == 4:
                paused = True
                print("Paused")
            elif control_choice == 5:
                paused = False
                print("Resumed")

            # Report when both required choices are ready.
            if selected_item is not None and selected_conveyor is not None:
                print(
                    f"READY: item {selected_item}, "
                    f"conveyor {selected_conveyor}, paused={paused}"
                )

            # Clear all votes and start a fresh window for the next gesture.
            item_votes.clear()
            conveyor_votes.clear()
            control_votes.clear()
            vote_started_at = None

        # Display the processed frame, including the split line and status text.
        cv2.imshow(window_name, plotted)

        # q or Escape closes the test window.
        key = cv2.waitKey(1) & 0xFF
        if key == 27 or key == ord("q"):
            break

    # Release the webcam and close every OpenCV window before exiting.
    cap.release()
    cv2.destroyAllWindows()


# Run main() only when this file is started directly.
if __name__ == "__main__":
    main()
