# Which side of the camera image shows the item gesture. The other side shows the drop location.
# If your hands appear swapped in the YOLO window (camera not mirrored), change this to "right".
ITEM_SIDE = "left"

ITEM_GESTURES = (0, 1, 2, 3)   # which item to pick up
DROP_GESTURES = (1, 2)         # which drop location / conveyor
PAUSE = 4                      # shown on both sides: toggle pause mode
ACCEPT = 5                     # shown on both sides: run the queue


def read_gestures(boxes, frame_width, split_ratio=0.5):
    """Turn one frame's YOLO detections into a single vote.

    Returns:
        ("pair", item, drop)  - an item gesture on one side, a drop gesture on the other
        ("control", 4 or 5)   - the same pause/accept gesture on both sides
        None                  - anything else (one hand, two on one side, invalid combo)
    """
    # Need exactly one gesture on each side.
    if boxes is None or len(boxes) != 2:
        return None

    split_x = frame_width * split_ratio
    sides = {}
    for (x_min, _, x_max, _), class_value in zip(boxes.xyxy.tolist(), boxes.cls.tolist()):
        midpoint = (x_min + x_max) / 2
        if midpoint == split_x:
            return None  # sitting exactly on the split line is ambiguous
        side = "left" if midpoint < split_x else "right"
        sides[side] = int(class_value)

    # Both boxes landed on the same side.
    if len(sides) != 2:
        return None

    left, right = sides["left"], sides["right"]

    # Pause / accept: same gesture on both sides.
    if left == right and left in (PAUSE, ACCEPT):
        return ("control", left)

    item, drop = (left, right) if ITEM_SIDE == "left" else (right, left)
    if item in ITEM_GESTURES and drop in DROP_GESTURES:
        return ("pair", item, drop)

    return None


def stable_winner(votes, minimum_votes):
    """Return the most-voted entry in ``votes``, or None if it has too few votes or is tied."""
    if not votes:
        return None

    highest = max(votes.values())
    winners = [vote for vote, count in votes.items() if count == highest]

    if highest >= minimum_votes and len(winners) == 1:
        return winners[0]
    return None
