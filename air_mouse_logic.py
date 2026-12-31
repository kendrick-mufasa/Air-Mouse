"""
Air Mouse - Core Logic Module
=============================

This module contains the independent mathematical and gesture-related
functions used by the Air Mouse application.

Keeping these functions separate from main.py makes the project:

1. Easier to understand and maintain.
2. Easier to test using pytest.
3. Easier to reuse in other projects.
4. Less dependent on Windows-specific libraries.

The functions in this module do not directly control the mouse,
webcam, or Windows operating system.
"""

import math


# ============================================================
# 1. DISTANCE BETWEEN TWO HAND LANDMARKS
# ============================================================

def dist(p1, p2):
    """
    Calculate the Euclidean distance between two hand landmarks.

    MediaPipe represents each hand landmark using normalized
    x, y and z coordinates.

    The x and y coordinates are used here to calculate the
    distance between two points in the camera image.

    Mathematical formula:

        distance = sqrt((x2 - x1)^2 + (y2 - y1)^2)

    Parameters:
        p1: First MediaPipe hand landmark.
        p2: Second MediaPipe hand landmark.

    Returns:
        The Euclidean distance as a floating-point number.
    """

    dx = p1.x - p2.x
    dy = p1.y - p2.y

    return math.hypot(dx, dy)


# ============================================================
# 2. DETECT WHICH FINGERS ARE RAISED
# ============================================================

def fingers_up(lm):
    """
    Determine which of the four fingers are raised.

    This function checks the index, middle, ring and pinky
    fingers using their MediaPipe landmark positions.

    MediaPipe hand landmark IDs:

        Index finger:
            8 = fingertip
            6 = middle joint

        Middle finger:
            12 = fingertip
            10 = middle joint

        Ring finger:
            16 = fingertip
            14 = middle joint

        Pinky finger:
            20 = fingertip
            18 = middle joint

    In the camera coordinate system, the y-coordinate
    decreases as a point moves upward.

    Therefore:

        fingertip.y < joint.y

    usually means the finger is raised.

    Parameters:
        lm: List of MediaPipe hand landmarks.

    Returns:
        A list of four Boolean values:

        [
            index_finger,
            middle_finger,
            ring_finger,
            pinky_finger
        ]

        True means the finger is raised.
        False means the finger is lowered.
    """

    # Landmark IDs for the fingertips.
    tips = [8, 12, 16, 20]

    # Landmark IDs for the corresponding middle joints.
    pips = [6, 10, 14, 18]

    # Compare each fingertip with its corresponding joint.
    raised_fingers = [
        lm[tip].y < lm[joint].y
        for tip, joint in zip(tips, pips)
    ]

    return raised_fingers


# ============================================================
# 3. IDENTIFY WHICH WINDOW EDGE SHOULD BE RESIZED
# ============================================================

def pick_edges(rect, x, y):
    """
    Identify the window edge or corner closest to the cursor.

    The window is divided into outer zones and a central area.

    If the cursor is near an edge, that edge can be resized.

    Examples:

        "L"  = Left edge
        "R"  = Right edge
        "T"  = Top edge
        "B"  = Bottom edge

        "LT" = Top-left corner
        "RB" = Bottom-right corner

        ""   = Cursor is in the middle of the window.

    The outer resizing zones are approximately one-third
    of the window dimensions, with a maximum of 250 pixels.

    Parameters:
        rect: Tuple containing:
              (left, top, right, bottom)

        x: Current cursor x-coordinate.
        y: Current cursor y-coordinate.

    Returns:
        A string identifying the selected edge or corner.
    """

    left, top, right, bottom = rect

    # Determine the width of the horizontal edge zones.
    zone_x = min((right - left) / 3, 250)

    # Determine the height of the vertical edge zones.
    zone_y = min((bottom - top) / 3, 250)

    edges = ""

    # Check whether the cursor is near the left or right edge.
    if x - left < zone_x:
        edges += "L"

    elif right - x < zone_x:
        edges += "R"

    # Check whether the cursor is near the top or bottom edge.
    if y - top < zone_y:
        edges += "T"

    elif bottom - y < zone_y:
        edges += "B"

    return edges


# ============================================================
# 4. CALCULATE THE NEW WINDOW SIZE AND POSITION
# ============================================================

def compute_resize_rect(
    target,
    dx,
    dy,
    screen_w,
    screen_h,
    min_win_w=300,
    min_win_h=200
):
    """
    Calculate the new dimensions of a window during resizing.

    The function uses the selected window edges and the
    movement of the user's hand.

    For example:

        If the right edge is selected and dx is positive,
        the right edge moves towards the right.

        If the left edge is selected and dx is positive,
        the left edge moves towards the right.

        If the bottom edge is selected and dy is positive,
        the bottom edge moves downwards.

    The function also prevents:

        1. The window from becoming too small.
        2. The window from extending too far beyond the screen.

    Parameters:
        target:
            Dictionary containing the original window rectangle
            and selected resizing edges.

        dx:
            Horizontal movement of the hand in screen pixels.

        dy:
            Vertical movement of the hand in screen pixels.

        screen_w:
            Width of the computer screen.

        screen_h:
            Height of the computer screen.

        min_win_w:
            Minimum permitted window width.

        min_win_h:
            Minimum permitted window height.

    Returns:
        A tuple containing:

            (left, top, right, bottom)

        These coordinates describe the new window rectangle.
    """

    # Retrieve the original window coordinates.
    left, top, right, bottom = target["rect"]

    # Determine which edges are allowed to move.
    edges = target["edges"]

    # --------------------------------------------------------
    # Move the selected horizontal edges.
    # --------------------------------------------------------

    if "L" in edges:

        # Move the left edge while preserving minimum width.
        left = min(
            left + dx,
            right - min_win_w
        )

    if "R" in edges:

        # Move the right edge while preserving minimum width.
        right = max(
            right + dx,
            left + min_win_w
        )

    # --------------------------------------------------------
    # Move the selected vertical edges.
    # --------------------------------------------------------

    if "T" in edges:

        # Move the top edge while preserving minimum height.
        top = min(
            top + dy,
            bottom - min_win_h
        )

    if "B" in edges:

        # Move the bottom edge while preserving minimum height.
        bottom = max(
            bottom + dy,
            top + min_win_h
        )

    # --------------------------------------------------------
    # Prevent the window from moving too far outside the screen.
    # A small allowance of 10 pixels is provided.
    # --------------------------------------------------------

    left = max(left, -10)
    top = max(top, -10)

    right = min(right, screen_w + 10)
    bottom = min(bottom, screen_h + 10)

    # Return the updated window rectangle.
    return left, top, right, bottom


# ============================================================
# END OF AIR MOUSE LOGIC MODULE
# ============================================================
