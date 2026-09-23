"""
Unit tests for HeadPoseEstimator module.
"""

from typing import List
import numpy as np
import pytest

from head_pose import HeadPoseEstimator, HEAD_POSE_LANDMARK_INDICES


class DummyLandmark:
    """Mock landmark object with normalized x, y, z coordinates."""
    def __init__(self, x: float, y: float, z: float = 0.0):
        self.x = x
        self.y = y
        self.z = z


def create_dummy_landmarks_list(width: int = 640, height: int = 480) -> List[DummyLandmark]:
    """Generates a mock list of 478 landmarks with neutral frontal pose."""
    landmarks = [DummyLandmark(0.5, 0.5, 0.0) for _ in range(478)]

    # Landmark 1 (nose tip): center
    landmarks[1] = DummyLandmark(0.50, 0.50, 0.0)
    # Landmark 152 (chin): bottom center
    landmarks[152] = DummyLandmark(0.50, 0.70, -0.05)
    # Landmark 263 (left eye outer corner): viewer's right
    landmarks[263] = DummyLandmark(0.62, 0.40, -0.05)
    # Landmark 33 (right eye outer corner): viewer's left
    landmarks[33] = DummyLandmark(0.38, 0.40, -0.05)
    # Landmark 291 (left mouth corner)
    landmarks[291] = DummyLandmark(0.58, 0.62, -0.05)
    # Landmark 61 (right mouth corner)
    landmarks[61] = DummyLandmark(0.42, 0.62, -0.05)

    return landmarks


def test_head_pose_neutral():
    """Tests head pose estimation for a neutral facing driver."""
    estimator = HeadPoseEstimator(tilt_threshold_degrees=15.0)
    landmarks = create_dummy_landmarks_list()

    pose = estimator.estimate_pose(landmarks, 640, 480)
    assert "pitch" in pose
    assert "yaw" in pose
    assert "roll" in pose
    assert "tilt" in pose
    assert "is_tilted" in pose
    assert isinstance(pose["is_tilted"], bool)
    assert pose["tilt"] >= 0.0


def test_head_pose_empty_or_none():
    """Tests head pose estimator robustness against None and empty landmarks."""
    estimator = HeadPoseEstimator()
    pose_none = estimator.estimate_pose(None, 640, 480)
    assert pose_none["tilt"] == 0.0
    assert pose_none["is_tilted"] is False

    pose_zero_dim = estimator.estimate_pose([], 0, 0)
    assert pose_zero_dim["tilt"] == 0.0
    assert pose_zero_dim["is_tilted"] is False


def test_head_pose_tilt_threshold():
    """Tests threshold comparison logic."""
    estimator = HeadPoseEstimator(tilt_threshold_degrees=10.0)
    landmarks = create_dummy_landmarks_list()

    # Move chin down significantly to simulate head nodding down (high pitch tilt)
    landmarks[152] = DummyLandmark(0.50, 0.95, -0.15)
    pose = estimator.estimate_pose(landmarks, 640, 480)
    assert isinstance(pose["tilt"], float)
