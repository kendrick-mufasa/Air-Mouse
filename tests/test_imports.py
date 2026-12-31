import cv2
import mediapipe as mp


def test_opencv_import():
    assert cv2.__version__ is not None


def test_mediapipe_import():
    assert mp is not None


def test_opencv_version():
    version = cv2.__version__
    assert isinstance(version, str)
    assert len(version) > 0
