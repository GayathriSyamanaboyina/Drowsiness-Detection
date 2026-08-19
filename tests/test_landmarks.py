"""
Unit Tests for Facial Landmark Extraction.
"""

from dataclasses import dataclass
import numpy as np
import pytest
from landmarks import (
    LEFT_EYE_INDICES,
    RIGHT_EYE_INDICES,
    extract_landmarks_points,
    extract_eye_landmarks,
)


@dataclass
class MockNormalizedLandmark:
    x: float
    y: float
    z: float = 0.0


def test_extract_landmarks_points():
    """Tests landmark coordinate extraction and scaling from normalized space to pixel space."""
    # Create mock 468-point landmarks
    mock_landmarks = [MockNormalizedLandmark(x=i / 500.0, y=i / 500.0) for i in range(468)]

    width, height = 640, 480
    extracted = extract_landmarks_points(mock_landmarks, LEFT_EYE_INDICES, width, height)

    assert isinstance(extracted, np.ndarray)
    assert extracted.shape == (len(LEFT_EYE_INDICES), 2)

    # Verify first landmark point pixel scaling
    first_idx = LEFT_EYE_INDICES[0]
    expected_x = mock_landmarks[first_idx].x * width
    expected_y = mock_landmarks[first_idx].y * height
    assert pytest.approx(extracted[0][0], rel=1e-4) == expected_x
    assert pytest.approx(extracted[0][1], rel=1e-4) == expected_y


def test_extract_eye_landmarks():
    """Tests simultaneous extraction of both left and right eye landmark sets."""
    mock_landmarks = [MockNormalizedLandmark(x=0.5, y=0.5) for _ in range(468)]
    width, height = 1280, 720

    left_pts, right_pts = extract_eye_landmarks(mock_landmarks, width, height)

    assert left_pts.shape == (6, 2)
    assert right_pts.shape == (6, 2)
    assert np.allclose(left_pts[:, 0], 640.0)
    assert np.allclose(left_pts[:, 1], 360.0)
