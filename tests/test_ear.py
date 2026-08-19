"""
Unit Tests for Eye Aspect Ratio (EAR) and Mouth Aspect Ratio (MAR) Calculation.
"""

import numpy as np
import pytest
from ear import calculate_ear, calculate_combined_ear, calculate_mar, euclidean_distance


def test_euclidean_distance():
    """Verifies Euclidean distance between known 2D points."""
    p1 = np.array([0.0, 0.0])
    p2 = np.array([3.0, 4.0])
    assert pytest.approx(euclidean_distance(p1, p2), rel=1e-5) == 5.0

    p3 = (1.0, 1.0)
    p4 = (1.0, 5.0)
    assert pytest.approx(euclidean_distance(p3, p4), rel=1e-5) == 4.0


def test_calculate_ear_open_eye():
    """
    Tests EAR calculation for a typical open eye.
    p1: (0, 0), p4: (100, 0) -> width = 100
    p2: (30, 15), p6: (30, -15) -> vertical 1 = 30
    p3: (70, 15), p5: (70, -15) -> vertical 2 = 30
    EAR = (30 + 30) / (2 * 100) = 60 / 200 = 0.30
    """
    open_eye = np.array([
        [0.0, 0.0],    # p1 (corner 1)
        [30.0, 15.0],  # p2 (top 1)
        [70.0, 15.0],  # p3 (top 2)
        [100.0, 0.0],  # p4 (corner 2)
        [70.0, -15.0], # p5 (bottom 2)
        [30.0, -15.0], # p6 (bottom 1)
    ])
    ear_val = calculate_ear(open_eye)
    assert pytest.approx(ear_val, rel=1e-5) == 0.30
    assert ear_val > 0.21  # Should be above default drowsiness threshold


def test_calculate_ear_closed_eye():
    """
    Tests EAR calculation for a closed eye where vertical distances are near zero.
    p1: (0, 0), p4: (100, 0) -> width = 100
    p2: (30, 2), p6: (30, -2) -> vertical 1 = 4
    p3: (70, 2), p5: (70, -2) -> vertical 2 = 4
    EAR = (4 + 4) / (2 * 100) = 8 / 200 = 0.04
    """
    closed_eye = np.array([
        [0.0, 0.0],
        [30.0, 2.0],
        [70.0, 2.0],
        [100.0, 0.0],
        [70.0, -2.0],
        [30.0, -2.0],
    ])
    ear_val = calculate_ear(closed_eye)
    assert pytest.approx(ear_val, rel=1e-5) == 0.04
    assert ear_val < 0.21  # Should be below default drowsiness threshold


def test_calculate_ear_degenerate_zero_distance():
    """Tests EAR calculation when horizontal points coincide (zero distance)."""
    degenerate_eye = np.zeros((6, 2))
    ear_val = calculate_ear(degenerate_eye)
    assert ear_val == 0.0


def test_calculate_ear_invalid_input():
    """Tests EAR calculation with None or insufficient points."""
    assert calculate_ear(None) == 0.0
    assert calculate_ear(np.array([[0, 0], [1, 1]])) == 0.0


def test_calculate_combined_ear():
    """Tests individual and average EAR computation for both eyes."""
    left_eye = np.array([
        [0.0, 0.0], [30.0, 15.0], [70.0, 15.0], [100.0, 0.0], [70.0, -15.0], [30.0, -15.0]
    ])
    right_eye = np.array([
        [0.0, 0.0], [30.0, 20.0], [70.0, 20.0], [100.0, 0.0], [70.0, -20.0], [30.0, -20.0]
    ])
    left_ear, right_ear, avg_ear = calculate_combined_ear(left_eye, right_eye)

    assert pytest.approx(left_ear, rel=1e-5) == 0.30
    assert pytest.approx(right_ear, rel=1e-5) == 0.40
    assert pytest.approx(avg_ear, rel=1e-5) == 0.35


def test_calculate_mar():
    """Tests Mouth Aspect Ratio calculation for open/yawning mouth."""
    # Synthetic mouth: width = 100, height = 60
    mouth_open = np.array([
        [0.0, 0.0],    # p1 (left corner)
        [100.0, 0.0],  # p2 (right corner)
        [30.0, 30.0],  # p3 (top-1)
        [50.0, 35.0],  # p4 (top-mid)
        [30.0, -30.0], # p5 (bottom-1)
        [50.0, -35.0], # p6 (bottom-mid)
        [70.0, 30.0],  # p7 (top-2)
        [70.0, -30.0], # p8 (bottom-2)
    ])
    mar_val = calculate_mar(mouth_open)
    assert mar_val > 0.60
