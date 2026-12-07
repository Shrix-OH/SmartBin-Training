def gesture_box_side(coordinates, split_x):
    """Return the side containing most of the box, or None for an even split."""
    x_min, _, x_max, _ = coordinates
    midpoint = (x_min + x_max) / 2
    if midpoint < split_x:
        return "left"
    if midpoint > split_x:
        return "right"
    return None


def split_gesture_detect(boxes, frame_width, split_ratio=0.5):
    """Separate YOLO detections into item, conveyor, and pause/resume gestures.

    ``boxes`` is the detection result from YOLO, and ``frame_width`` is the
    camera image width in pixels. The image is split at ``split_ratio`` of its
    width. Item gestures 0-3 are accepted on the right, conveyor gestures 1-2
    on the left, and control gestures 4-5 anywhere. Returns three sets:
    item IDs, conveyor IDs, and pause/resume IDs.
    """


#---------Logic--------------------------------------------------------------------------------------------------------

    # Sets hold unique IDs, so the same gesture is counted only once per frame.
    item_ids = set()
    conveyor_ids = set()
    control_ids = set()

    # YOLO can return no detections; return empty sets in that case.
    if boxes is None:
        return item_ids, conveyor_ids, control_ids

    # Convert the screen split from a proportion into a pixel coordinate.
    split_x = int(frame_width * split_ratio)
    seen_sides = set()

    # Match each detection's box coordinates with its predicted class ID.
    for coordinates, class_value in zip(boxes.xyxy.tolist(), boxes.cls.tolist()):
        class_id = int(class_value)  # YOLO class IDs are numeric tensors.

        # Use the side containing most of the box. An even split is ambiguous.
        side = gesture_box_side(coordinates, split_x)
        if side is None or side in seen_sides:
            return set(), set(), set()
        seen_sides.add(side)

        # Pause (4) and resume (5) work on either side of the screen.
        if class_id in (4, 5):
            control_ids.add(class_id)
        # On the left, gestures 1 and 2 choose conveyor 1 or 2.
        elif side == "left" and class_id in (1, 2):
            conveyor_ids.add(class_id)
        # On the right, gestures 0-3 choose which item pickup pose to use.
        elif side == "right" and class_id in (0, 1, 2, 3):
            item_ids.add(class_id)

    # Control commands take priority and conflicting commands get no vote.
    if control_ids:
        return set(), set(), control_ids if len(control_ids) == 1 else set()

    # The caller votes on a pickup/conveyor pair from the same frame.
    return item_ids, conveyor_ids, control_ids

#--------------------------------------------------------------------------------------------------------------------

def stable_winner(votes, minimum_votes):
    """Return the most-voted gesture or pair, or None if votes are weak or tied.

    ``votes`` maps gestures or pairs to their frame counts. Requiring a unique winner
    avoids choosing between equally likely gestures.
    """
    if not votes:
        return None

    # Find the largest number of frames in which any class was detected.
    highest_count = max(votes.values())
    # Keep every class tied for the highest count.
    winners = [class_id for class_id, count in votes.items() if count == highest_count]

    # Accept a choice only when it has enough votes and there is no tie.
    if highest_count >= minimum_votes and len(winners) == 1:
        return winners[0]

    # None means there was no confident, unambiguous choice.
    return None
