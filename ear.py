"""
Eye Aspect Ratio (EAR) and Mouth Aspect Ratio (MAR) Module.

Implements the standard Euclidean distance metric formulas for real-time
ocular and mouth aspect ratio calculation with numerical stability safeguards.
"""

from typing import Tuple, Union
import numpy as np


def euclidean_distance(point_a: Union[np.ndarray, Tuple[float, float]], point_b: Union[np.ndarray, Tuple[float, float]]) -> float:
    """
    Computes Euclidean distance between two 2D points.

    Args:
        point_a: First point coordinates (x, y)
        point_b: Second point coordinates (x, y)

    Returns:
        float: Euclidean distance
    """
    pa = np.asarray(point_a, dtype=np.float64)
    pb = np.asarray(point_b, dtype=np.float64)
    return float(np.linalg.norm(pa - pb))


def calculate_ear(eye_points: np.ndarray) -> float:
    """
    Calculates the Eye Aspect Ratio (EAR) for a single eye given 6 landmarks.

    Formula (Soukupova & Cech, 2016):
        EAR = (||p2 - p6|| + ||p3 - p5||) / (2.0 * ||p1 - p4||)

    Landmark order:
        p1: eye_points[0] (corner 1)
        p2: eye_points[1] (top 1)
        p3: eye_points[2] (top 2)
        p4: eye_points[3] (corner 2)
        p5: eye_points[4] (bottom 2)
        p6: eye_points[5] (bottom 1)

    Args:
        eye_points: np.ndarray of shape (6, 2)

    Returns:
        float: Computed EAR, or 0.0 if horizontal distance is degenerate.
    """
    if eye_points is None or len(eye_points) < 6:
        return 0.0

    p1, p2, p3, p4, p5, p6 = eye_points[:6]

    # Compute vertical Euclidean distances
    vert_dist_1 = euclidean_distance(p2, p6)
    vert_dist_2 = euclidean_distance(p3, p5)

    # Compute horizontal Euclidean distance
    horiz_dist = euclidean_distance(p1, p4)

    # Safeguard against zero/near-zero division
    if horiz_dist < 1e-6:
        return 0.0

    ear = (vert_dist_1 + vert_dist_2) / (2.0 * horiz_dist)
    return float(ear)


def calculate_combined_ear(left_eye_points: np.ndarray, right_eye_points: np.ndarray) -> Tuple[float, float, float]:
    """
    Calculates individual and average EAR for both eyes.

    Args:
        left_eye_points: Left eye landmarks (6, 2)
        right_eye_points: Right eye landmarks (6, 2)

    Returns:
        Tuple[float, float, float]: (left_ear, right_ear, average_ear)
    """
    left_ear = calculate_ear(left_eye_points)
    right_ear = calculate_ear(right_eye_points)
    avg_ear = (left_ear + right_ear) / 2.0
    return left_ear, right_ear, avg_ear


def calculate_mar(mouth_points: np.ndarray) -> float:
    """
    Calculates Mouth Aspect Ratio (MAR) for yawn detection scaffolding.

    Args:
        mouth_points: np.ndarray of shape (8, 2)

    Returns:
        float: Computed MAR value
    """
    if mouth_points is None or len(mouth_points) < 6:
        return 0.0

    p1, p2 = mouth_points[0], mouth_points[1]  # Horizontal corners
    horiz_dist = euclidean_distance(p1, p2)

    if horiz_dist < 1e-6:
        return 0.0

    if len(mouth_points) >= 8:
        # Standard 3-vertical distance model
        p3, p4, p5, p6, p7, p8 = mouth_points[2:8]
        v1 = euclidean_distance(p3, p5)
        v2 = euclidean_distance(p4, p6)
        v3 = euclidean_distance(p7, p8)
        mar = (v1 + v2 + v3) / (3.0 * horiz_dist)
    else:
        # Fallback 2-vertical distance model
        p3, p4, p5, p6 = mouth_points[2:6]
        v1 = euclidean_distance(p3, p5)
        v2 = euclidean_distance(p4, p6)
        mar = (v1 + v2) / (2.0 * horiz_dist)

    return float(mar)
