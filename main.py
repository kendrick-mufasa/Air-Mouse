import os, sys
if sys.stdout is None:
    sys.stdout = open(os.devnull, "w")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w")

from ctypes import wintypes
import atexit
import cv2
import ctypes
import math
import time
import numpy as np
import mediapipe as mp
import pyautogui

# -------------------- SETTINGS (tweak these) --------------------
CAM_W, CAM_H = 640, 480                    # Camera resolution (lower = faster)
MARGIN_X = int(CAM_W * 0.1)                # Left/right margin of the pink box
MARGIN_TOP = 1                             # Top margin of the pink box
MARGIN_BOTTOM = int(CAM_H * 0.30)          # Bottom margin (bigger = bottom of screen is easier to reach)

CLICK_THRESHOLD = 0.30                     # Thumb-index distance (relative to hand size) that counts as a pinch
RIGHT_CLICK_THRESHOLD = 0.30               # Thumb-middle distance (relative to hand size) that counts as a pinch
RESIZE_THRESHOLD = 0.30                    # Thumb-ring distance (relative to hand size) that counts as a pinch
PINCH_FRAMES = 2                           # A pinch must last this many frames in a row before it counts (blocks accidents)
CLICK_FREEZE = 0.6                         # Seconds the cursor stays still after a click (keeps double clicks on one spot)
DRAG_HOLD_TIME = 1.5                       # Seconds to keep pinching before it becomes a drag (a faster pinch is a click)
RESIZE_HOLD_TIME = 0.5                     # Seconds to hold thumb + ring before resizing starts
RESIZE_SPEED = 1.0                         # Higher = the window edge moves more for the same hand movement
MIN_WIN_W, MIN_WIN_H = 300, 200            # A window can never be made smaller than this (pixels)
DOUBLE_CLICK_MS = 900                      # Windows double-click speed while this program runs (0 = do not change Windows)
FREEZE_THRESHOLD = 0.35                    # Thumb-index distance below which the cursor freezes
SCROLL_SPEED = 1.5                         # Higher = faster scrolling
HSCROLL_SPEED = 1.0                        # Higher = faster sideways scrolling
DEAD_ZONE = 4                              # Pixels of shake to ignore
# ----------------------------------------------------------------


class OneEuro:
    """Smooths a value: steady when slow, instant when fast (no shaky cursor)."""
    def __init__(self, min_cutoff=1.0, beta=0.05, d_cutoff=1.0):
        self.min_cutoff = min_cutoff   # Lower = steadier when your hand is still
        self.beta = beta               # Higher = less lag when moving fast
        self.d_cutoff = d_cutoff
        self.x_prev = None
        self.dx_prev = 0.0
        self.t_prev = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x, t):
        if self.x_prev is None:        # First value: nothing to smooth yet
            self.x_prev, self.t_prev = x, t
            return x
        dt = max(t - self.t_prev, 1e-6)
        dx = (x - self.x_prev) / dt    # How fast the value is changing
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1 - a_d) * self.dx_prev
        cutoff = self.min_cutoff + self.beta * abs(dx_hat)  # Faster = less smoothing
        a = self._alpha(cutoff, dt)
        x_hat = a * x + (1 - a) * self.x_prev
        self.x_prev, self.dx_prev, self.t_prev = x_hat, dx_hat, t
        return x_hat


pyautogui.FAILSAFE = False   # Don't crash if the cursor hits a screen corner
pyautogui.PAUSE = 0          # Remove PyAutoGUI's built-in delay (speed boost)

screen_w, screen_h = pyautogui.size()

# A separate copy of user32 with typed arguments, used only by the window-resize code
# (so it cannot change how the other mouse code below calls Windows).
u32 = ctypes.WinDLL("user32")
u32.WindowFromPoint.argtypes = [wintypes.POINT]
u32.WindowFromPoint.restype = wintypes.HWND
u32.GetAncestor.argtypes = [wintypes.HWND, wintypes.UINT]
u32.GetAncestor.restype = wintypes.HWND
u32.GetClassNameW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
u32.GetWindowLongW.argtypes = [wintypes.HWND, ctypes.c_int]
u32.GetWindowLongW.restype = ctypes.c_long
u32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
u32.IsZoomed.argtypes = [wintypes.HWND]
u32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
u32.SetWindowPos.argtypes = [wintypes.HWND, wintypes.HWND, ctypes.c_int, ctypes.c_int,
                             ctypes.c_int, ctypes.c_int, wintypes.UINT]

# Windows only counts two clicks as a double click if they are close together in time.
# Two pinches take longer than two mouse clicks, so the limit is raised while this program
# runs and put back to the original value when the program closes.
old_double_click_ms = ctypes.windll.user32.GetDoubleClickTime()
if DOUBLE_CLICK_MS:
    ctypes.windll.user32.SetDoubleClickTime(DOUBLE_CLICK_MS)


def restore_double_click_time():
    """Puts the Windows double-click speed back the way it was."""
    if DOUBLE_CLICK_MS:
        ctypes.windll.user32.SetDoubleClickTime(old_double_click_ms)


atexit.register(restore_double_click_time)   # Runs when the program ends (also after an error)

# Webcam setup (CAP_DSHOW starts faster on Windows)
ZOOM = 1.0                         # Digital zoom on the center (1 = none, 2 = strong)

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))  # Keeps 30 FPS
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_FPS, 30)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

# MediaPipe hand tracking (complexity 1 = more accurate, 0 = faster)
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=1,
    model_complexity=0,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5,
)

mp_draw = mp.solutions.drawing_utils

# CLAHE brightens dark frames while keeping detail
clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))


def enhance_low_light(frame):
    """Brightens a dark frame so MediaPipe can still see the hand."""
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = clahe.apply(l)                                       # Boost contrast on brightness channel
    frame = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)
    return cv2.convertScaleAbs(frame, alpha=1.3, beta=25)    # Extra brightness


def dist(p1, p2):
    """Distance between two landmarks."""
    return np.hypot(p1.x - p2.x, p1.y - p2.y)


def fingers_up(lm):
    """Returns [index, middle, ring, pinky] -> True if the finger is raised."""
    tips = [8, 12, 16, 20]   # Fingertip landmark ids
    pips = [6, 10, 14, 18]   # Middle joint ids
    return [lm[t].y < lm[p].y for t, p in zip(tips, pips)]


def hscroll(amount):
    """Scrolls sideways (0x01000 = horizontal wheel event)."""
    ctypes.windll.user32.mouse_event(0x01000, 0, 0, amount, 0)


def steady_move(x, y):
    """Moves the cursor, but ignores tiny shakes (dead zone)."""
    px, py = pyautogui.position()
    if math.hypot(x - px, y - py) < DEAD_ZONE:
        return  # just shake, stay still
    ctypes.windll.user32.mouse_event(
        0x8001,   # 0x0001 = move + 0x8000 = absolute position
        int(x * 65535 / (screen_w - 1)),
        int(y * 65535 / (screen_h - 1)), 0, 0)


def own_window():
    """Returns (window, x offset, y offset) if the cursor is on the Air Mouse window, else None."""
    u = ctypes.windll.user32
    hwnd = u.FindWindowW(None, "Air Mouse")
    if not hwnd:
        return None
    r = wintypes.RECT()
    u.GetWindowRect(hwnd, ctypes.byref(r))
    x, y = pyautogui.position()
    if r.left <= x < r.right and r.top <= y < r.bottom:
        return hwnd, x - r.left, y - r.top
    return None


def over_own_window():
    """True if the mouse cursor is on top of the Air Mouse camera window."""
    return own_window() is not None


def mouse_click(down_flag, up_flag):
    """Presses and releases a mouse button with a tiny pause so Windows registers it."""
    u = ctypes.windll.user32
    u.mouse_event(down_flag, 0, 0, 0, 0)   # button down
    time.sleep(0.06)                       # hold for 60 ms (apps ignore instant clicks)
    u.mouse_event(up_flag, 0, 0, 0, 0)     # button up


def release_left():
    """Lets go of the left mouse button if it is being held, and ends any drag."""
    global left_held, dragging, own_pending, grab
    if left_held:
        ctypes.windll.user32.mouse_event(0x0004, 0, 0, 0, 0)   # left button up
    left_held = False
    dragging = False
    own_pending = False   # forget a camera-window grab
    grab = None


def rewind_cursor(now):
    """Puts the cursor back to where it was about 0.3 s ago, before your hand changed pose."""
    old = [h for h in pos_history if now - h[0] >= 0.3]
    src = old[-1] if old else (pos_history[0] if pos_history else None)
    if src:
        _, x, y = src
        ctypes.windll.user32.mouse_event(0x8001, int(x * 65535 / (screen_w - 1)),
                                         int(y * 65535 / (screen_h - 1)), 0, 0)
    pos_history.clear()


# ------------------------------- Window resize helpers ------------------------------
def pick_edges(rect, x, y):
    """Decides which edges of a window move, from where the cursor is on it.
    Returns letters: L = left edge, R = right edge, T = top edge, B = bottom edge.
    Corners give two letters (for example "RB" = bottom-right corner).
    The window is split into outer zones (a third of its size, at most 250 px) and a middle.
    The middle gives "" (nothing to resize)."""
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


def compute_resize_rect(target, dx, dy):
    """Returns the new (left, top, right, bottom) of the window.
    The chosen edges follow your hand: dx > 0 = hand moved right, dy > 0 = hand moved down."""
    left, top, right, bottom = target["rect"]
    edges = target["edges"]
    if "L" in edges:
        left = min(left + dx, right - MIN_WIN_W)      # never narrower than the minimum
    if "R" in edges:
        right = max(right + dx, left + MIN_WIN_W)
    if "T" in edges:
        top = min(top + dy, bottom - MIN_WIN_H)       # never shorter than the minimum
    if "B" in edges:
        bottom = max(bottom + dy, top + MIN_WIN_H)
    # Keep the window from growing past the edges of the screen
    left = max(left, -10)
    top = max(top, -10)
    right = min(right, screen_w + 10)
    bottom = min(bottom, screen_h + 10)
    return left, top, right, bottom


def find_resizable_window(x, y):
    """Returns the whole window under the screen point (x, y) if it can be resized, else None."""
    hwnd = u32.WindowFromPoint(wintypes.POINT(int(x), int(y)))
    if not hwnd:
        return None
    root = u32.GetAncestor(hwnd, 2)               # 2 = the whole window, not a button inside it
    if not root:
        return None
    name = ctypes.create_unicode_buffer(256)
    u32.GetClassNameW(root, name, 256)
    if name.value in ("Progman", "WorkerW", "Shell_TrayWnd", "Shell_SecondaryTrayWnd"):
        return None                               # desktop and taskbar are not windows to resize
    style = u32.GetWindowLongW(root, -16)         # -16 = window style
    if not (style & 0x00040000):                  # 0x00040000 = has a resizable border
        return None
    return root


def start_resize(x, y):
    """Locks onto the window under the cursor. Returns the resize target, or None if nothing to resize."""
    hwnd = find_resizable_window(x, y)
    if not hwnd:
        return None
    if u32.IsZoomed(hwnd):
        u32.ShowWindow(hwnd, 9)                   # 9 = restore a maximized window to normal size
    r = wintypes.RECT()
    u32.GetWindowRect(hwnd, ctypes.byref(r))
    rect = (r.left, r.top, r.right, r.bottom)
    edges = pick_edges(rect, x, y)
    if not edges:
        return None                               # cursor is in the middle of the window
    return {"hwnd": hwnd, "rect": rect, "edges": edges}


def set_window_rect(hwnd, rect):
    """Moves / resizes the window to the given (left, top, right, bottom)."""
    left, top, right, bottom = rect
    # 0x0004 = keep stacking order, 0x0010 = do not steal focus
    u32.SetWindowPos(hwnd, None, int(left), int(top), int(right - left), int(bottom - top), 0x0014)


# ------------------------------- State variables ------------------------------------
prev_scroll_y = None        # Previous hand height (for scrolling)
low_light = False           # Toggle with the 'l' key
prev_time = 0               # For the FPS counter
prev_hx = None              # Previous hand position left/right (for sideways scroll)
prev_hx_time = 0            # When it was recorded
dragging = False            # True while a drag is in progress
last_rclick = 0             # Time of the last right click
freeze_until = 0            # Cursor stays still until this time (keeps double clicks on the same spot)
left_held = False           # True while the left button is physically held down
pinch_press_time = 0        # When the current thumb-index pinch started
own_pending = False         # True while a pinch started on the camera window itself
mode = "rest"               # Last gesture mode: "move", "scroll", "side" or "rest"
pos_history = []            # Recent cursor positions: (time, x, y)
offset_x = 0.0              # Smoothing offset used when coming back from scrolling
offset_y = 0.0
palm_until = 0              # No clicks until this time (set while the hand is open for sideways scroll)
pinch_down = False          # True while thumb + index are pinched (left click / drag)
mid_pinch_down = False      # True while thumb + middle are pinched (right click)
ring_down = False           # True while thumb + ring are pinched (resize)
lpinch_frames = 0           # Frames in a row the thumb-index pinch has been seen
rpinch_frames = 0           # Frames in a row the thumb-middle pinch has been seen
left_armed = False          # True once the thumb and index have been clearly apart
right_armed = False         # True once the thumb and middle have been clearly apart
ring_armed = False          # True once the thumb and ring have been clearly apart
ring_press_time = 0         # When the current thumb-ring pinch started
ring_ignored = False        # True if this thumb-ring pinch found nothing to resize (ignored until you open)
resizing = False            # True while a window is being resized
resize_target = None        # The window being resized: {"hwnd", "rect", "edges"}
resize_start = (0.0, 0.0)   # Where your hand was (screen pixels) when resizing began
resize_fx = None            # Smooths your hand position (x) while resizing
resize_fy = None            # Smooths your hand position (y) while resizing
active = False              # Gestures only work after you point to start
pose_start = None           # When the "point to start" pose began
last_seen = 0               # Last time a hand was seen
grab = None                 # (window, x offset, y offset) while dragging the camera window
# ------------------------------------------------------------------------------------

filter_x = OneEuro(min_cutoff=0.5, beta=0.01)   # Smooths cursor X
filter_y = OneEuro(min_cutoff=0.5, beta=0.01)   # Smooths cursor Y

print("Controls: 'l' = toggle low-light mode, 'q' = quit")

# Resizable window (drag corners or use the maximize button)
cv2.namedWindow("Air Mouse", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Air Mouse", 800, 450)
cv2.moveWindow("Air Mouse", 0, 0)


while True:
    ok, frame = cap.read()
    if not ok:
        break

    frame = cv2.flip(frame, 1)   # Mirror the image so movement feels natural
    # Digital zoom: crop the center of the picture, then resize to the working size
    h, w = frame.shape[:2]
    ch = int(h / ZOOM)
    cw = int(ch * CAM_W / CAM_H)
    y0, x0 = (h - ch) // 2, (w - cw) // 2
    frame = frame[y0:y0 + ch, x0:x0 + cw]
    frame = cv2.resize(frame, (CAM_W, CAM_H))

    if low_light:
        frame = enhance_low_light(frame)

    # MediaPipe needs RGB, OpenCV gives BGR
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    # Pink box = the area that maps to your whole screen
    cv2.rectangle(frame, (MARGIN_X, MARGIN_TOP),
                  (CAM_W - MARGIN_X, CAM_H - MARGIN_BOTTOM), (255, 0, 255), 2)

    # ---------- NO HAND: reset everything ----------
    if not result.multi_hand_landmarks:
        pinch_down = False
        mid_pinch_down = False
        ring_down = False
        lpinch_frames = 0
        rpinch_frames = 0
        left_armed = False      # fingers must be seen apart again before a pinch counts
        right_armed = False
        ring_armed = False
        if resizing:
            print("RESIZE END")  # hand lost: the window keeps the size it has
        resizing = False
        resize_target = None
        ring_ignored = False
        mode = "rest"
        release_left()          # never leave the mouse button stuck down
        pose_start = None
        if time.time() - last_seen > 1:
            active = False

    # ---------- HAND FOUND ----------
    if result.multi_hand_landmarks:
        hand = result.multi_hand_landmarks[0]
        lm = hand.landmark
        mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

        up = fingers_up(lm)                              # [index, middle, ring, pinky]
        hand_size = max(dist(lm[0], lm[9]), 1e-6)        # Wrist to middle knuckle (never zero)
        now = time.time()

        # Distances between fingertips, relative to hand size
        pinch_d = dist(lm[4], lm[8]) / hand_size         # thumb - index   (left click / drag)
        im_d = dist(lm[8], lm[12]) / hand_size           # index - middle  (only used to tell pinches apart)
        tm_d = dist(lm[4], lm[12]) / hand_size           # thumb - middle  (right click)
        tr_d = dist(lm[4], lm[16]) / hand_size           # thumb - ring    (resize a window)

        cv2.putText(frame, f"Pinch: {pinch_d:.2f}", (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        cv2.putText(frame, f"I-M Pinch: {im_d:.2f}", (10, 120),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 255), 2)
        cv2.putText(frame, f"T-M Pinch: {tm_d:.2f}", (10, 180),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)
        cv2.putText(frame, f"T-R Pinch: {tr_d:.2f}", (10, 210),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        last_seen = now

        # Arming: a pinch only counts if the fingers were clearly APART first.
        # This stops a thumb that is just resting on a finger from clicking by accident.
        if pinch_d > CLICK_THRESHOLD + 0.1:
            left_armed = True
        if tm_d > RIGHT_CLICK_THRESHOLD + 0.1:
            right_armed = True
        if tr_d > RESIZE_THRESHOLD + 0.1:
            ring_armed = True

        # Activation: point with only the index finger for 0.4 s to turn gestures on
        if not active:
            if not (up[0] and not any(up[1:])):
                pose_start = None

            elif pose_start is None:
                pose_start = now

            elif now - pose_start > 0.4:
                active = True

        if not active:
            up = [False] * 4   # ignore all gestures
            pinch_d = 9        # thumb-index pinch is ignored too
            im_d = 9           # index-middle distance is ignored too
            tm_d = 9           # thumb-middle pinch is ignored too
            tr_d = 9           # thumb-ring pinch is ignored too

        cv2.putText(frame, "ACTIVE" if active else "Point to start", (10, 150),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        # Open hand = sideways scroll pose. Never click during it, or for 0.6 s after it.
        open_palm = all(up) and dist(lm[4], lm[17]) / hand_size > 1.2
        if open_palm:
            palm_until = now + 0.6
        clicks_ok = now > palm_until

        # ---------- LEFT BUTTON: thumb + index pinch (click / double click / drag) ----------
        # Only counts if thumb-index is the closest pair of fingertips
        left_ok = pinch_d <= im_d and pinch_d <= tm_d and pinch_d <= tr_d
        if pinch_down:
            # Already pinching: keep holding until the fingers open past the release distance
            pinched = pinch_d < CLICK_THRESHOLD + 0.1
            lpinch_frames = 0
        else:
            # A new pinch must be clear, armed, and last PINCH_FRAMES frames in a row
            if pinch_d < CLICK_THRESHOLD and left_ok and left_armed and clicks_ok and not ring_down:
                lpinch_frames += 1
            else:
                lpinch_frames = 0
            pinched = lpinch_frames >= PINCH_FRAMES

        # Pinch just started
        if pinched and not pinch_down:
            left_armed = False                 # fingers must open again before the next pinch counts
            pinch_press_time = now
            grab = own_window()               # (window, x offset, y offset) if the cursor is on the camera window, else None
            if grab:
                own_pending = True            # camera window: no real button press (it would freeze the program)
            else:
                ctypes.windll.user32.mouse_event(0x0002, 0, 0, 0, 0)   # left button DOWN, stays held
                left_held = True

        # Pinch held long enough: start dragging (the cursor now follows your finger)
        if pinched and (left_held or own_pending) and not dragging and now - pinch_press_time > DRAG_HOLD_TIME:
            dragging = True
            freeze_until = 0
            print("DRAG START")

        # Fingers opened: let go (click finishes, or the drag is dropped)
        if not pinched and pinch_down and (left_held or own_pending):
            was_dragging = dragging
            was_own = own_pending
            release_left()
            if was_own and not was_dragging:
                mouse_click(0x0002, 0x0004)   # quick click on the camera window (e.g. its X button)
            if was_dragging:
                print("DROP")
            else:
                print("LEFT CLICK")
                freeze_until = now + CLICK_FREEZE   # hold the cursor still so a 2nd pinch double-clicks
        pinch_down = pinched

        # ---------- RIGHT CLICK: thumb + middle pinch ----------
        # Only counts if thumb-middle is the closest pair of fingertips
        right_ok = tm_d < pinch_d and tm_d <= im_d and tm_d <= tr_d
        if mid_pinch_down:
            # Already pinching: keep holding until the fingers open past the release distance
            mpinched = tm_d < RIGHT_CLICK_THRESHOLD + 0.1 and right_ok
        else:
            # A new pinch must be clear and armed (fingers were apart first)
            mpinched = tm_d < RIGHT_CLICK_THRESHOLD and right_ok and right_armed and not ring_down

        if mpinched:
            rpinch_frames += 1      # frames in a row that the thumb-middle pinch has been held
        else:
            rpinch_frames = 0

        # Fires once, when the pinch has lasted PINCH_FRAMES frames (ignores a thumb just passing by).
        # Blocked over the camera window, because its menu would freeze the program.
        if (rpinch_frames == PINCH_FRAMES and clicks_ok and not pinch_down and not left_held
                and not ring_down and not over_own_window() and now - last_rclick > 0.15):
            mouse_click(0x0008, 0x0010)   # right button down / up
            last_rclick = now
            right_armed = False           # fingers must open again before the next right click
            print("RIGHT CLICK")
        mid_pinch_down = mpinched

        # ---------- RESIZE: thumb + ring pinch (hold, then move your hand) ----------
        # Only counts if thumb-ring is the closest pair of the thumb's fingertips
        ring_ok = tr_d < pinch_d and tr_d < tm_d
        if ring_down:
            # Already pinching: keep holding until the fingers open past the release distance
            ring_pinched = tr_d < RESIZE_THRESHOLD + 0.1
        else:
            # A new pinch must be clear and armed, and no other pinch may be in progress
            ring_pinched = (tr_d < RESIZE_THRESHOLD and ring_ok and ring_armed and clicks_ok
                            and not pinch_down and not mid_pinch_down and not left_held)

        # Pinch just started: note the time (resizing begins after RESIZE_HOLD_TIME)
        if ring_pinched and not ring_down:
            ring_armed = False            # fingers must open again before the next resize pinch counts
            ring_press_time = now

        # Your hand's position (middle knuckle) mapped to screen pixels, used to measure hand movement
        hand_sx = np.interp(lm[9].x * CAM_W, (MARGIN_X, CAM_W - MARGIN_X), (0, screen_w))
        hand_sy = np.interp(lm[9].y * CAM_H, (MARGIN_TOP, CAM_H - MARGIN_BOTTOM), (0, screen_h))

        # Held long enough: lock onto the window under the cursor and choose which edges move
        if ring_pinched and not resizing and not ring_ignored and now - ring_press_time > RESIZE_HOLD_TIME:
            cur_pos = pyautogui.position()
            resize_target = start_resize(cur_pos[0], cur_pos[1])
            if resize_target:
                resizing = True
                resize_fx = OneEuro(min_cutoff=0.8, beta=0.02)   # fresh smoothing for this resize
                resize_fy = OneEuro(min_cutoff=0.8, beta=0.02)
                resize_start = (resize_fx(hand_sx, now), resize_fy(hand_sy, now))
                print("RESIZE START", resize_target["edges"])
            else:
                ring_ignored = True       # nothing to resize here: ignore this pinch until the fingers open
                print("RESIZE: nothing to resize here (put the cursor near a window edge or corner)")

        # Resizing: the chosen edges follow your hand
        if resizing and ring_pinched:
            rx = resize_fx(hand_sx, now)
            ry = resize_fy(hand_sy, now)
            new_rect = compute_resize_rect(resize_target,
                                           (rx - resize_start[0]) * RESIZE_SPEED,
                                           (ry - resize_start[1]) * RESIZE_SPEED)
            set_window_rect(resize_target["hwnd"], new_rect)
            cv2.putText(frame, f"RESIZE {resize_target['edges']}", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

        # Fingers opened: stop resizing (the window keeps its new size)
        if not ring_pinched and ring_down:
            if resizing:
                print("RESIZE END")
            resizing = False
            resize_target = None
            ring_ignored = False
        ring_down = ring_pinched

        # Move the camera window along with the cursor while you drag it
        if dragging and grab:
            px, py = pyautogui.position()
            ctypes.windll.user32.SetWindowPos(grab[0], 0, px - grab[1], py - grab[2], 0, 0, 0x15)

        # ---------- MODE 1: MOVE + CLICK (index up, OR fingers pinched) ----------
        if dragging or pinch_down or ring_down or ((up[0] or pinch_d < FREEZE_THRESHOLD) and not up[1]):
            prev_scroll_y = None

            # Index fingertip in camera pixels
            ix, iy = lm[8].x * CAM_W, lm[8].y * CAM_H

            # Map the pink box to the full screen
            sx = np.interp(ix, (MARGIN_X, CAM_W - MARGIN_X), (0, screen_w))
            sy = np.interp(iy, (MARGIN_TOP, CAM_H - MARGIN_BOTTOM), (0, screen_h))

            # Coming back from scroll / sideways: keep the cursor where it is, then ease it back to your finger
            if mode != "move":
                cx, cy = pyautogui.position()
                offset_x, offset_y = cx - sx, cy - sy
            offset_x *= 0.9
            offset_y *= 0.9
            sx = float(np.clip(sx + offset_x, 0, screen_w - 1))
            sy = float(np.clip(sy + offset_y, 0, screen_h - 1))
            mode = "move"

            # Move the cursor (frozen while a pinch is happening, and briefly after a click)
            can_move = dragging or (now >= freeze_until and not mid_pinch_down and not pinch_down
                                    and not ring_down and pinch_d > FREEZE_THRESHOLD)
            if can_move:
                cur_x = filter_x(sx, now)
                cur_y = filter_y(sy, now)
                steady_move(cur_x, cur_y)
                pos_history.append((now, cur_x, cur_y))
                pos_history[:] = [hh for hh in pos_history if now - hh[0] < 0.6]   # keep the last 0.6 s
# ------------------------------------------------------------------------------------------------------

        # ---------- MODE 2: SCROLL UP/DOWN (index + middle up, others down) ----------
        # "not mid_pinch_down" / "not ring_down" stop scrolling while you right click or resize
        elif up[0] and up[1] and not up[2] and not up[3] and not mid_pinch_down and not ring_down:
            if mode == "move":
                rewind_cursor(now)   # just left pointing: put the cursor back
            mode = "scroll"
            y = lm[8].y * CAM_H
            if prev_scroll_y is not None:
                delta = prev_scroll_y - y            # Hand up = scroll up
                if abs(delta) > 2:                   # Ignore tiny shakes
                    pyautogui.scroll(int(delta * SCROLL_SPEED * 10))
            prev_scroll_y = y
            cv2.putText(frame, "SCROLL", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

        # ---------- MODE 3: SCROLL LEFT/RIGHT (all fingers up) ----------
        elif all(up) and dist(lm[4], lm[17]) / hand_size > 1.2:
            if mode == "move":
                rewind_cursor(now)   # just left pointing: put the cursor back
            mode = "side"
            prev_scroll_y = None

            raw = lm[9].x * CAM_W      # Knuckle shakes less than a fingertip
            if prev_hx is None or now - prev_hx_time > 0.2:   # Ignore stale positions
                x = raw

            else:
                x = prev_hx + 0.5 * (raw - prev_hx)           # Smooth the movement
                dx = prev_hx - x
                if abs(dx) > 3:                               # Ignore tiny shakes
                    hscroll(int(-dx * HSCROLL_SPEED * 10))

            prev_hx, prev_hx_time = x, now
            cv2.putText(frame, "SIDEWAYS", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

        # ---------- ANY OTHER GESTURE: rest mode, do nothing ----------
        else:
            mode = "rest"
            prev_scroll_y = None
            release_left()

    else:
        # No hand = stop everything
        prev_scroll_y = None
        release_left()

    # FPS counter
    cur_time = time.time()
    fps = 1 / (cur_time - prev_time) if prev_time else 0
    prev_time = cur_time
    cv2.putText(frame, f"FPS: {int(fps)}  LowLight: {'ON' if low_light else 'OFF'}",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    cv2.imshow("Air Mouse", frame)

    # Keyboard: 'q' or closing the window = quit, 'l' = toggle low-light mode
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q') or cv2.getWindowProperty("Air Mouse", cv2.WND_PROP_VISIBLE) < 1:
        break
    elif key == ord('l'):
        low_light = not low_light   # Toggle low-light enhancement

# Clean up: release the mouse button, camera and windows
release_left()
cap.release()
cv2.destroyAllWindows()
# Run this first   =   .venv311\Scripts\Activate.ps1
# Run this second  =   python main.py