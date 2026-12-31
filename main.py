
"""
AIR MOUSE
=========

A computer vision-based virtual mouse controlled by hand gestures.

Features:
- Real-time hand tracking using MediaPipe.
- Cursor movement with One Euro smoothing.
- Left click and double click.
- Right click.
- Drag and drop.
- Vertical scrolling.
- Horizontal scrolling.
- Window resizing.
- Low-light camera enhancement.

Platform: Windows
"""

import os
import sys
import math
import time
import ctypes
import atexit

import cv2
import numpy as np
import mediapipe as mp
import pyautogui

from ctypes import wintypes

# Import reusable functions from our logic module.
from air_mouse_logic import (
    dist,
    fingers_up,
    pick_edges,
    compute_resize_rect
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

CAM_W, CAM_H = 640, 480

MARGIN_X = int(CAM_W * 0.1)
MARGIN_TOP = 1
MARGIN_BOTTOM = int(CAM_H * 0.30)

CLICK_THRESHOLD = 0.30
RIGHT_CLICK_THRESHOLD = 0.30
RESIZE_THRESHOLD = 0.30

PINCH_FRAMES = 2

CLICK_FREEZE = 0.6
DRAG_HOLD_TIME = 1.5
RESIZE_HOLD_TIME = 0.5

RESIZE_SPEED = 1.0

MIN_WIN_W = 300
MIN_WIN_H = 200

DOUBLE_CLICK_MS = 900

FREEZE_THRESHOLD = 0.35

SCROLL_SPEED = 1.5
HSCROLL_SPEED = 1.0

DEAD_ZONE = 4

ZOOM = 1.0


# ============================================================
# 2. HANDLE MISSING TERMINAL OUTPUT
# ============================================================

# Some environments may not provide standard output streams.
# Redirect missing streams to the operating system's null device.

if sys.stdout is None:
    sys.stdout = open(os.devnull, "w")

if sys.stderr is None:
    sys.stderr = open(os.devnull, "w")


# ============================================================
# 3. ONE EURO FILTER
# ============================================================

class OneEuro:
    """
    Adaptive low-pass filter for smooth cursor movement.

    The One Euro Filter reduces small hand movements and
    camera tracking noise while maintaining responsiveness.

    Slow movements receive more smoothing.
    Fast movements receive less smoothing.
    """

    def __init__(
        self,
        min_cutoff=1.0,
        beta=0.05,
        d_cutoff=1.0
    ):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff

        self.x_prev = None
        self.dx_prev = 0.0
        self.t_prev = None

    @staticmethod
    def _alpha(cutoff, dt):
        """Calculate the smoothing coefficient."""

        tau = 1.0 / (2 * math.pi * cutoff)

        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x, t):
        """Filter a new measurement."""

        # The first measurement initializes the filter.
        if self.x_prev is None:
            self.x_prev = x
            self.t_prev = t
            return x

        # Calculate the elapsed time between measurements.
        dt = max(t - self.t_prev, 1e-6)

        # Estimate the velocity of the input.
        dx = (x - self.x_prev) / dt

        # Smooth the estimated velocity.
        a_d = self._alpha(self.d_cutoff, dt)

        dx_hat = (
            a_d * dx +
            (1 - a_d) * self.dx_prev
        )

        # Increase the cutoff when movement becomes faster.
        cutoff = (
            self.min_cutoff +
            self.beta * abs(dx_hat)
        )

        # Smooth the actual input.
        a = self._alpha(cutoff, dt)

        x_hat = (
            a * x +
            (1 - a) * self.x_prev
        )

        self.x_prev = x_hat
        self.dx_prev = dx_hat
        self.t_prev = t

        return x_hat


# ============================================================
# 4. INITIALIZE MOUSE AND SCREEN
# ============================================================

pyautogui.FAILSAFE = False
pyautogui.PAUSE = 0

screen_w, screen_h = pyautogui.size()

# Create a Windows API reference for window manipulation.
u32 = ctypes.WinDLL("user32")

u32.WindowFromPoint.argtypes = [wintypes.POINT]
u32.WindowFromPoint.restype = wintypes.HWND

u32.GetAncestor.argtypes = [
    wintypes.HWND,
    wintypes.UINT
]
u32.GetAncestor.restype = wintypes.HWND

u32.GetClassNameW.argtypes = [
    wintypes.HWND,
    wintypes.LPWSTR,
    ctypes.c_int
]

u32.GetWindowLongW.argtypes = [
    wintypes.HWND,
    ctypes.c_int
]
u32.GetWindowLongW.restype = ctypes.c_long

u32.GetWindowRect.argtypes = [
    wintypes.HWND,
    ctypes.POINTER(wintypes.RECT)
]

u32.IsZoomed.argtypes = [wintypes.HWND]

u32.ShowWindow.argtypes = [
    wintypes.HWND,
    ctypes.c_int
]

u32.SetWindowPos.argtypes = [
    wintypes.HWND,
    wintypes.HWND,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,
    wintypes.UINT
]


# ============================================================
# 5. RESTORE WINDOWS DOUBLE-CLICK SETTINGS
# ============================================================

# Two hand pinches take longer than ordinary mouse clicks.
# Temporarily increase Windows' double-click interval.

old_double_click_ms = ctypes.windll.user32.GetDoubleClickTime()

if DOUBLE_CLICK_MS:
    ctypes.windll.user32.SetDoubleClickTime(DOUBLE_CLICK_MS)


def restore_double_click_time():
    """Restore the user's original Windows double-click interval."""

    if DOUBLE_CLICK_MS:
        ctypes.windll.user32.SetDoubleClickTime(
            old_double_click_ms
        )


atexit.register(restore_double_click_time)


# ============================================================
# 6. CAMERA INITIALIZATION
# ============================================================

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

cap.set(
    cv2.CAP_PROP_FOURCC,
    cv2.VideoWriter_fourcc(*"MJPG")
)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_W)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)
cap.set(cv2.CAP_PROP_FPS, 30)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

if not cap.isOpened():
    raise RuntimeError("Unable to open the webcam.")


# ============================================================
# 7. MEDIAPIPE HAND TRACKING
# ============================================================

mp_hands = mp.solutions.hands

hands = mp_hands.Hands(
    max_num_hands=1,
    model_complexity=0,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

mp_draw = mp.solutions.drawing_utils


# ============================================================
# 8. LOW-LIGHT IMAGE ENHANCEMENT
# ============================================================

# CLAHE improves local image contrast.
clahe = cv2.createCLAHE(
    clipLimit=3.0,
    tileGridSize=(8, 8)
)


def enhance_low_light(frame):
    """
    Improve visibility in dark camera environments.

    The image is converted to LAB colour space so that
    brightness can be enhanced independently of colour.

    CLAHE is applied to the brightness channel.
    """

    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)

    l, a, b = cv2.split(lab)

    l = clahe.apply(l)

    enhanced = cv2.merge((l, a, b))

    frame = cv2.cvtColor(
        enhanced,
        cv2.COLOR_LAB2BGR
    )

    return cv2.convertScaleAbs(
        frame,
        alpha=1.3,
        beta=25
    )


# ============================================================
# 9. MOUSE CONTROL FUNCTIONS
# ============================================================

def hscroll(amount):
    """Send a horizontal mouse-wheel event to Windows."""

    ctypes.windll.user32.mouse_event(
        0x01000, 0, 0, amount, 0
    )


def steady_move(x, y):
    """
    Move the cursor while ignoring tiny movements.

    The dead zone prevents small tracking fluctuations
    from making the cursor shake.
    """

    px, py = pyautogui.position()

    if math.hypot(x - px, y - py) < DEAD_ZONE:
        return

    ctypes.windll.user32.mouse_event(
        0x8001,
        int(x * 65535 / (screen_w - 1)),
        int(y * 65535 / (screen_h - 1)),
        0,
        0
    )


def mouse_click(down_flag, up_flag):
    """Generate a mouse click using Windows mouse events."""

    u = ctypes.windll.user32

    u.mouse_event(down_flag, 0, 0, 0, 0)

    time.sleep(0.06)

    u.mouse_event(up_flag, 0, 0, 0, 0)


def own_window():
    """
    Check whether the cursor is over the Air Mouse window.

    This is important because dragging the camera window
    requires special handling.
    """

    hwnd = ctypes.windll.user32.FindWindowW(
        None,
        "Air Mouse"
    )

    if not hwnd:
        return None

    rect = wintypes.RECT()

    ctypes.windll.user32.GetWindowRect(
        hwnd,
        ctypes.byref(rect)
    )

    x, y = pyautogui.position()

    if (
        rect.left <= x < rect.right and
        rect.top <= y < rect.bottom
    ):
        return (
            hwnd,
            x - rect.left,
            y - rect.top
        )

    return None


def over_own_window():
    """Return True when the cursor is over the camera window."""

    return own_window() is not None


# ============================================================
# 10. MOUSE DRAG STATE MANAGEMENT
# ============================================================

left_held = False
dragging = False
own_pending = False
grab = None


def release_left():
    """
    Release the left mouse button safely.

    This prevents the mouse button from remaining pressed
    if the user removes their hand from the camera view.
    """

    global left_held
    global dragging
    global own_pending
    global grab

    if left_held:
        ctypes.windll.user32.mouse_event(
            0x0004, 0, 0, 0, 0
        )

    left_held = False
    dragging = False
    own_pending = False
    grab = None


# ============================================================
# 11. WINDOW RESIZING
# ============================================================

def find_resizable_window(x, y):
    """Find a resizable application window under the cursor."""

    hwnd = u32.WindowFromPoint(
        wintypes.POINT(int(x), int(y))
    )

    if not hwnd:
        return None

    # Retrieve the root window rather than a child control.
    root = u32.GetAncestor(hwnd, 2)

    if not root:
        return None

    name = ctypes.create_unicode_buffer(256)

    u32.GetClassNameW(root, name, 256)

    # Do not attempt to resize the desktop or taskbar.
    if name.value in (
        "Progman",
        "WorkerW",
        "Shell_TrayWnd",
        "Shell_SecondaryTrayWnd"
    ):
        return None

    style = u32.GetWindowLongW(root, -16)

    # Check whether the window has a resizable border.
    if not (style & 0x00040000):
        return None

    return root


def start_resize(x, y):
    """Select a window and determine which edge should move."""

    hwnd = find_resizable_window(x, y)

    if not hwnd:
        return None

    # Restore maximized windows before resizing.
    if u32.IsZoomed(hwnd):
        u32.ShowWindow(hwnd, 9)

    rect = wintypes.RECT()

    u32.GetWindowRect(
        hwnd,
        ctypes.byref(rect)
    )

    window_rect = (
        rect.left,
        rect.top,
        rect.right,
        rect.bottom
    )

    edges = pick_edges(
        window_rect,
        x,
        y
    )

    if not edges:
        return None

    return {
        "hwnd": hwnd,
        "rect": window_rect,
        "edges": edges
    }


def set_window_rect(hwnd, rect):
    """Apply the new window dimensions."""

    left, top, right, bottom = rect

    u32.SetWindowPos(
        hwnd,
        None,
        int(left),
        int(top),
        int(right - left),
        int(bottom - top),
        0x0014
    )


# ============================================================
# 12. APPLICATION STATE
# ============================================================

prev_scroll_y = None
prev_hx = None
prev_hx_time = 0

low_light = False
prev_time = 0

last_rclick = 0
freeze_until = 0
palm_until = 0

pinch_press_time = 0
ring_press_time = 0

pinch_down = False
mid_pinch_down = False
ring_down = False

lpinch_frames = 0
rpinch_frames = 0

left_armed = False
right_armed = False
ring_armed = False

ring_ignored = False

resizing = False
resize_target = None

resize_start = (0.0, 0.0)
resize_fx = None
resize_fy = None

active = False
pose_start = None
last_seen = 0

mode = "rest"

offset_x = 0.0
offset_y = 0.0

pos_history = []

filter_x = OneEuro(
    min_cutoff=0.5,
    beta=0.01
)

filter_y = OneEuro(
    min_cutoff=0.5,
    beta=0.01
)


# ============================================================
# 13. CAMERA WINDOW
# ============================================================

cv2.namedWindow(
    "Air Mouse",
    cv2.WINDOW_NORMAL
)

cv2.resizeWindow(
    "Air Mouse",
    800,
    450
)

cv2.moveWindow(
    "Air Mouse",
    0,
    0
)

print("================================")
print("       AIR MOUSE STARTED")
print("================================")
print("L = Toggle low-light mode")
print("Q = Quit application")
print("Point with index finger to activate")
print("================================")


# ============================================================
# 14. MAIN APPLICATION LOOP
# ============================================================

try:

    while True:

        # ----------------------------------------------------
        # Read a frame from the webcam.
        # ----------------------------------------------------

        ok, frame = cap.read()

        if not ok:
            print("Camera frame unavailable.")
            break

        # Mirror the camera image for natural hand movement.
        frame = cv2.flip(frame, 1)

        # ----------------------------------------------------
        # Apply digital zoom.
        # ----------------------------------------------------

        h, w = frame.shape[:2]

        ch = int(h / ZOOM)
        cw = int(ch * CAM_W / CAM_H)

        y0 = (h - ch) // 2
        x0 = (w - cw) // 2

        frame = frame[
            y0:y0 + ch,
            x0:x0 + cw
        ]

        frame = cv2.resize(
            frame,
            (CAM_W, CAM_H)
        )

        # Apply brightness enhancement when enabled.
        if low_light:
            frame = enhance_low_light(frame)

        # MediaPipe expects RGB rather than OpenCV's BGR.
        rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        result = hands.process(rgb)

        # Draw the area mapped to the computer screen.
        cv2.rectangle(
            frame,
            (MARGIN_X, MARGIN_TOP),
            (CAM_W - MARGIN_X, CAM_H - MARGIN_BOTTOM),
            (255, 0, 255),
            2
        )

        # ----------------------------------------------------
        # HANDLE THE CASE WHERE NO HAND IS DETECTED.
        # ----------------------------------------------------

        if not result.multi_hand_landmarks:

            pinch_down = False
            mid_pinch_down = False
            ring_down = False

            lpinch_frames = 0
            rpinch_frames = 0

            left_armed = False
            right_armed = False
            ring_armed = False

            resizing = False
            resize_target = None
            ring_ignored = False

            mode = "rest"

            release_left()

            pose_start = None

            if time.time() - last_seen > 1:
                active = False

        # ----------------------------------------------------
        # HANDLE DETECTED HAND.
        # ----------------------------------------------------

        if result.multi_hand_landmarks:

            hand = result.multi_hand_landmarks[0]

            lm = hand.landmark

            mp_draw.draw_landmarks(
                frame,
                hand,
                mp_hands.HAND_CONNECTIONS
            )

            now = time.time()

            up = fingers_up(lm)

            hand_size = max(
                dist(lm[0], lm[9]),
                1e-6
            )

            # ------------------------------------------------
            # Calculate fingertip distances.
            # ------------------------------------------------

            pinch_d = dist(lm[4], lm[8]) / hand_size
            im_d = dist(lm[8], lm[12]) / hand_size
            tm_d = dist(lm[4], lm[12]) / hand_size
            tr_d = dist(lm[4], lm[16]) / hand_size

            last_seen = now

            # Display gesture measurements for debugging.
            cv2.putText(
                frame,
                f"Pinch: {pinch_d:.2f}",
                (10, 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"I-M: {im_d:.2f}",
                (10, 120),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 0, 255),
                2
            )

            cv2.putText(
                frame,
                f"T-M: {tm_d:.2f}",
                (10, 180),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 165, 255),
                2
            )

            cv2.putText(
                frame,
                f"T-R: {tr_d:.2f}",
                (10, 210),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2
            )

            # ------------------------------------------------
            # ARMING SYSTEM
            #
            # Fingers must first be separated before a pinch
            # can trigger a new action.
            # ------------------------------------------------

            if pinch_d > CLICK_THRESHOLD + 0.1:
                left_armed = True

            if tm_d > RIGHT_CLICK_THRESHOLD + 0.1:
                right_armed = True

            if tr_d > RESIZE_THRESHOLD + 0.1:
                ring_armed = True

            # ------------------------------------------------
            # ACTIVATION GESTURE
            #
            # Point with only the index finger for 0.4 seconds.
            # ------------------------------------------------

            if not active:

                pointing = (
                    up[0] and
                    not any(up[1:])
                )

                if not pointing:
                    pose_start = None

                elif pose_start is None:
                    pose_start = now

                elif now - pose_start > 0.4:
                    active = True

            # Ignore gestures until activation.
            if not active:

                up = [False] * 4

                pinch_d = 9
                im_d = 9
                tm_d = 9
                tr_d = 9

            cv2.putText(
                frame,
                "ACTIVE" if active else "Point to start",
                (10, 150),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            # ------------------------------------------------
            # OPEN PALM: HORIZONTAL SCROLL PROTECTION
            # ------------------------------------------------

            open_palm = (
                all(up) and
                dist(lm[4], lm[17]) / hand_size > 1.2
            )

            if open_palm:
                palm_until = now + 0.6

            clicks_ok = now > palm_until

            # =================================================
            # LEFT CLICK AND DRAG
            # =================================================

            left_ok = (
                pinch_d <= im_d and
                pinch_d <= tm_d and
                pinch_d <= tr_d
            )

            if pinch_down:

                pinched = (
                    pinch_d < CLICK_THRESHOLD + 0.1
                )

                lpinch_frames = 0

            else:

                if (
                    pinch_d < CLICK_THRESHOLD
                    and left_ok
                    and left_armed
                    and clicks_ok
                    and not ring_down
                ):
                    lpinch_frames += 1

                else:
                    lpinch_frames = 0

                pinched = (
                    lpinch_frames >= PINCH_FRAMES
                )

            # Detect the beginning of a pinch.
            if pinched and not pinch_down:

                left_armed = False

                pinch_press_time = now

                grab = own_window()

                if grab:

                    own_pending = True

                else:

                    ctypes.windll.user32.mouse_event(
                        0x0002,
                        0,
                        0,
                        0,
                        0
                    )

                    left_held = True

            # Holding a pinch long enough starts dragging.
            if (
                pinched
                and (left_held or own_pending)
                and not dragging
                and now - pinch_press_time > DRAG_HOLD_TIME
            ):

                dragging = True
                freeze_until = 0

                print("DRAG START")

            # Releasing the fingers completes the click or drag.
            if (
                not pinched
                and pinch_down
                and (left_held or own_pending)
            ):

                was_dragging = dragging
                was_own = own_pending

                release_left()

                if was_own and not was_dragging:

                    mouse_click(
                        0x0002,
                        0x0004
                    )

                if was_dragging:

                    print("DROP")

                else:

                    print("LEFT CLICK")

                    freeze_until = now + CLICK_FREEZE

            pinch_down = pinched

            # =================================================
            # RIGHT CLICK
            # =================================================

            right_ok = (
                tm_d < pinch_d
                and tm_d <= im_d
                and tm_d <= tr_d
            )

            if mid_pinch_down:

                mpinched = (
                    tm_d < RIGHT_CLICK_THRESHOLD + 0.1
                    and right_ok
                )

            else:

                mpinched = (
                    tm_d < RIGHT_CLICK_THRESHOLD
                    and right_ok
                    and right_armed
                    and not ring_down
                )

            if mpinched:
                rpinch_frames += 1
            else:
                rpinch_frames = 0

            if (
                rpinch_frames == PINCH_FRAMES
                and clicks_ok
                and not pinch_down
                and not left_held
                and not ring_down
                and not over_own_window()
                and now - last_rclick > 0.15
            ):

                mouse_click(
                    0x0008,
                    0x0010
                )

                last_rclick = now
                right_armed = False

                print("RIGHT CLICK")

            mid_pinch_down = mpinched

            # =================================================
            # WINDOW RESIZING
            # =================================================

            ring_ok = (
                tr_d < pinch_d
                and tr_d < tm_d
            )

            if ring_down:

                ring_pinched = (
                    tr_d < RESIZE_THRESHOLD + 0.1
                )

            else:

                ring_pinched = (
                    tr_d < RESIZE_THRESHOLD
                    and ring_ok
                    and ring_armed
                    and clicks_ok
                    and not pinch_down
                    and not mid_pinch_down
                    and not left_held
                )

            if ring_pinched and not ring_down:

                ring_armed = False
                ring_press_time = now

            # Convert the middle knuckle position into screen pixels.
            hand_sx = np.interp(
                lm[9].x * CAM_W,
                (MARGIN_X, CAM_W - MARGIN_X),
                (0, screen_w)
            )

            hand_sy = np.interp(
                lm[9].y * CAM_H,
                (MARGIN_TOP, CAM_H - MARGIN_BOTTOM),
                (0, screen_h)
            )

            # Start resizing after the required hold duration.
            if (
                ring_pinched
                and not resizing
                and not ring_ignored
                and now - ring_press_time > RESIZE_HOLD_TIME
            ):

                cur_pos = pyautogui.position()

                resize_target = start_resize(
                    cur_pos[0],
                    cur_pos[1]
                )

                if resize_target:

                    resizing = True

                    resize_fx = OneEuro(
                        min_cutoff=0.8,
                        beta=0.02
                    )

                    resize_fy = OneEuro(
                        min_cutoff=0.8,
                        beta=0.02
                    )

                    resize_start = (
                        resize_fx(hand_sx, now),
                        resize_fy(hand_sy, now)
                    )

                    print(
                        "RESIZE START",
                        resize_target["edges"]
                    )

                else:

                    ring_ignored = True

                    print(
                        "RESIZE: No resizable window edge found."
                    )

            # Update the selected window while resizing.
            if resizing and ring_pinched:

                rx = resize_fx(hand_sx, now)
                ry = resize_fy(hand_sy, now)

                new_rect = compute_resize_rect(
                    resize_target,
                    (rx - resize_start[0]) * RESIZE_SPEED,
                    (ry - resize_start[1]) * RESIZE_SPEED,
                    screen_w,
                    screen_h,
                    MIN_WIN_W,
                    MIN_WIN_H
                )

                set_window_rect(
                    resize_target["hwnd"],
                    new_rect
                )

                cv2.putText(
                    frame,
                    f"RESIZE {resize_target['edges']}",
                    (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 255),
                    2
                )

            # Stop resizing when the fingers open.
            if not ring_pinched and ring_down:

                if resizing:
                    print("RESIZE END")

                resizing = False
                resize_target = None
                ring_ignored = False

            ring_down = ring_pinched

            # =================================================
            # DRAGGING THE AIR MOUSE CAMERA WINDOW
            # =================================================

            if dragging and grab:

                px, py = pyautogui.position()

                ctypes.windll.user32.SetWindowPos(
                    grab[0],
                    0,
                    px - grab[1],
                    py - grab[2],
                    0,
                    0,
                    0x15
                )

            # =================================================
            # MODE 1: CURSOR MOVEMENT
            # =================================================

            if (
                dragging
                or pinch_down
                or ring_down
                or (
                    (up[0] or pinch_d < FREEZE_THRESHOLD)
                    and not up[1]
                )
            ):

                prev_scroll_y = None

                ix = lm[8].x * CAM_W
                iy = lm[8].y * CAM_H

                sx = np.interp(
                    ix,
                    (MARGIN_X, CAM_W - MARGIN_X),
                    (0, screen_w)
                )

                sy = np.interp(
                    iy,
                    (MARGIN_TOP, CAM_H - MARGIN_BOTTOM),
                    (0, screen_h)
                )

                # Preserve the cursor position when switching modes.
                if mode != "move":

                    cx, cy = pyautogui.position()

                    offset_x = cx - sx
                    offset_y = cy - sy

                offset_x *= 0.9
                offset_y *= 0.9

                sx = float(
                    np.clip(
                        sx + offset_x,
                        0,
                        screen_w - 1
                    )
                )

                sy = float(
                    np.clip(
                        sy + offset_y,
                        0,
                        screen_h - 1
                    )
                )

                mode = "move"

                # Do not move during an active pinch or click freeze.
                can_move = (
                    dragging
                    or (
                        now >= freeze_until
                        and not mid_pinch_down
                        and not pinch_down
                        and not ring_down
                        and pinch_d > FREEZE_THRESHOLD
                    )
                )

                if can_move:

                    cur_x = filter_x(sx, now)
                    cur_y = filter_y(sy, now)

                    steady_move(cur_x, cur_y)

                    pos_history.append(
                        (now, cur_x, cur_y)
                    )

                    pos_history[:] = [
                        hh for hh in pos_history
                        if now - hh[0] < 0.6
                    ]

            # =================================================
            # MODE 2: VERTICAL SCROLLING
            # =================================================

            elif (
                up[0]
                and up[1]
                and not up[2]
                and not up[3]
                and not mid_pinch_down
                and not ring_down
            ):

                mode = "scroll"

                y = lm[8].y * CAM_H

                if prev_scroll_y is not None:

                    delta = prev_scroll_y - y

                    if abs(delta) > 2:

                        pyautogui.scroll(
                            int(delta * SCROLL_SPEED * 10)
                        )

                prev_scroll_y = y

                cv2.putText(
                    frame,
                    "SCROLL",
                    (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 255),
                    2
                )

            # =================================================
            # MODE 3: HORIZONTAL SCROLLING
            # =================================================

            elif (
                all(up)
                and dist(lm[4], lm[17]) / hand_size > 1.2
            ):

                mode = "side"

                prev_scroll_y = None

                raw = lm[9].x * CAM_W

                if (
                    prev_hx is None
                    or now - prev_hx_time > 0.2
                ):

                    x = raw

                else:

                    x = prev_hx + 0.5 * (
                        raw - prev_hx
                    )

                    dx = prev_hx - x

                    if abs(dx) > 3:

                        hscroll(
                            int(-dx * HSCROLL_SPEED * 10)
                        )

                prev_hx = x
                prev_hx_time = now

                cv2.putText(
                    frame,
                    "SIDEWAYS",
                    (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 255),
                    2
                )

            # =================================================
            # MODE 4: REST
            # =================================================

            else:

                mode = "rest"

                prev_scroll_y = None

                release_left()

        # ----------------------------------------------------
        # RESET WHEN THE HAND DISAPPEARS.
        # ----------------------------------------------------

        else:

            prev_scroll_y = None

            release_left()

        # =====================================================
        # 15. FPS COUNTER
        # =====================================================

        cur_time = time.time()

        fps = (
            1 / (cur_time - prev_time)
            if prev_time else 0
        )

        prev_time = cur_time

        cv2.putText(
            frame,
            f"FPS: {int(fps)}  LowLight: {'ON' if low_light else 'OFF'}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        # Display the processed camera frame.
        cv2.imshow("Air Mouse", frame)

        # ----------------------------------------------------
        # KEYBOARD CONTROLS
        # ----------------------------------------------------

        key = cv2.waitKey(1) & 0xFF

        # Q closes the application.
        if (
            key == ord("q")
            or cv2.getWindowProperty(
                "Air Mouse",
                cv2.WND_PROP_VISIBLE
            ) < 1
        ):
            break

        # L enables or disables low-light enhancement.
        elif key == ord("l"):

            low_light = not low_light

            print(
                "Low-light mode:",
                "ON" if low_light else "OFF"
            )


# ============================================================
# 16. CLEANUP
# ============================================================

finally:

    # Always release the mouse button before exiting.
    release_left()

    # Release the webcam.
    cap.release()

    # Close MediaPipe resources.
    hands.close()

    # Close OpenCV windows.
    cv2.destroyAllWindows()

    print("Air Mouse stopped safely.")
