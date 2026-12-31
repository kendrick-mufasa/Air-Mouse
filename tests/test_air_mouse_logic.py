from types import SimpleNamespace

from air_mouse_logic import (
    dist,
    fingers_up,
    pick_edges,
    compute_resize_rect,
)


def test_distance_between_landmarks():
    p1 = SimpleNamespace(x=0, y=0)
    p2 = SimpleNamespace(x=3, y=4)

    assert dist(p1, p2) == 5


def test_fingers_up():
    landmarks = [
        SimpleNamespace(x=0, y=0)
        for _ in range(21)
    ]

    # Index and ring fingers are raised.
    for tip in [8, 16]:
        landmarks[tip].y = 0.2

    for pip in [6, 14]:
        landmarks[pip].y = 0.5

    assert fingers_up(landmarks) == [
        True, False, True, False
    ]


def test_pick_left_edge():
    rect = (100, 100, 700, 600)

    assert pick_edges(rect, 110, 350) == "L"


def test_pick_right_bottom_corner():
    rect = (100, 100, 700, 600)

    assert pick_edges(rect, 690, 590) == "RB"


def test_pick_window_middle():
    rect = (100, 100, 700, 600)

    assert pick_edges(rect, 400, 350) == ""


def test_resize_right_edge():
    target = {
        "rect": (100, 100, 500, 400),
        "edges": "R",
    }

    result = compute_resize_rect(
        target, 50, 0, 1920, 1080
    )

    assert result == (100, 100, 550, 400)


def test_resize_respects_minimum_width():
    target = {
        "rect": (100, 100, 500, 400),
        "edges": "R",
    }

    result = compute_resize_rect(
        target, -500, 0, 1920, 1080
    )

    assert result[2] - result[0] == 300
