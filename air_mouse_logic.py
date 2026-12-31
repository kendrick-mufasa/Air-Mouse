import math


def dist(p1, p2):
    """Calculate Euclidean distance between two hand landmarks."""
    return math.hypot(p1.x - p2.x, p1.y - p2.y)


def fingers_up(landmarks):
    """
    Return [index, middle, ring, pinky].
    True means the finger is raised.
    """
    tips = [8, 12, 16, 20]
    pips = [6, 10, 14, 18]

    return [
        landmarks[tip].y < landmarks[pip].y
        for tip, pip in zip(tips, pips)
    ]


def pick_edges(rect, x, y):
    """Identify which window edges should be resized."""

    left, top, right, bottom = rect

    zone_x = min((right - left) / 3, 250)
    zone_y = min((bottom - top) / 3, 250)

    edges = ""

    if x - left < zone_x:
        edges += "L"
    elif right - x < zone_x:
        edges += "R"

    if y - top < zone_y:
        edges += "T"
    elif bottom - y < zone_y:
        edges += "B"

    return edges


def compute_resize_rect(
    target,
    dx,
    dy,
    screen_w,
    screen_h,
    min_w=300,
    min_h=200,
):
    """Calculate the new window rectangle."""

    left, top, right, bottom = target["rect"]
    edges = target["edges"]

    if "L" in edges:
        left = min(left + dx, right - min_w)

    if "R" in edges:
        right = max(right + dx, left + min_w)

    if "T" in edges:
        top = min(top + dy, bottom - min_h)

    if "B" in edges:
        bottom = max(bottom + dy, top + min_h)

    left = max(left, -10)
    top = max(top, -10)
    right = min(right, screen_w + 10)
    bottom = min(bottom, screen_h + 10)

    return left, top, right, bottom
