"""
Unit Tests for Facial Landmark Extraction.
"""

from dataclasses import dataclass
import numpy as np
import pytest
from landmarks import (
    LEFT_EYE_INDICES,
    RIGHT_EYE_INDICES,
    MOUTH_INDICES,
    extract_landmarks_points,
    extract_eye_landmarks,
    extract_mouth_landmarks,
    extract_face_bbox,
)


@dataclass
class MockNormalizedLandmark:
    x: float
    y: float
    z: float = 0.0


def test_extract_landmarks_points():
    """Tests landmark coordinate extraction and scaling from normalized space to pixel space."""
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


def test_extract_mouth_landmarks():
    """Tests mouth landmark extraction."""
    mock_landmarks = [MockNormalizedLandmark(x=0.5, y=0.6) for _ in range(468)]
    width, height = 640, 480

    mouth_pts = extract_mouth_landmarks(mock_landmarks, width, height)
    assert mouth_pts.shape == (len(MOUTH_INDICES), 2)
    assert np.allclose(mouth_pts[:, 0], 320.0)
    assert np.allclose(mouth_pts[:, 1], 288.0)


def test_extract_face_bbox():
    """Tests face bounding box extraction with margin."""
    mock_landmarks = [
        MockNormalizedLandmark(x=0.4, y=0.3),
        MockNormalizedLandmark(x=0.6, y=0.7),
    ]
    width, height = 640, 480

    bbox = extract_face_bbox(mock_landmarks, width, height)
    assert bbox is not None
    x1, y1, x2, y2 = bbox
    assert 0 <= x1 < x2 <= width
    assert 0 <= y1 < y2 <= height
    # Check that bounding box encloses all landmark points
    assert x1 <= 0.4 * width
    assert x2 >= 0.6 * width
    assert y1 <= 0.3 * height
    assert y2 >= 0.7 * height


def test_extract_face_bbox_empty():
    """Tests empty landmarks handling in extract_face_bbox."""
    assert extract_face_bbox(None, 640, 480) is None
    assert extract_face_bbox([], 640, 480) is None
