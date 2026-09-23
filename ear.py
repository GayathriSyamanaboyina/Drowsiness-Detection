"""
Eye Aspect Ratio (EAR) and Mouth Aspect Ratio (MAR) Module.

Implements the standard Euclidean distance metric formulas for real-time
ocular and mouth aspect ratio calculation with numerical stability safeguards,
as well as multi-factor drowsiness risk scoring.
"""

from typing import Dict, Tuple, Union
import numpy as np


def euclidean_distance(
    point_a: Union[np.ndarray, Tuple[float, float]],
    point_b: Union[np.ndarray, Tuple[float, float]],
) -> float:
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


def calculate_combined_ear(
    left_eye_points: np.ndarray,
    right_eye_points: np.ndarray,
) -> Tuple[float, float, float]:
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
    Calculates Mouth Aspect Ratio (MAR) for accurate yawn detection.

    Landmark ordering:
        p0: left corner
        p1: right corner
        p2: top center
        p3: bottom center
        p4: top left
        p5: bottom left
        p6: top right
        p7: bottom right

    Vertical distances are paired top-to-bottom across 3 points.
    """
    if mouth_points is None or len(mouth_points) < 4:
        return 0.0

    p_left, p_right = mouth_points[0], mouth_points[1]
    horiz_dist = euclidean_distance(p_left, p_right)

    if horiz_dist < 1e-6:
        return 0.0

    if len(mouth_points) >= 8:
        # Proper top-to-bottom vertical pairings
        v_center = euclidean_distance(mouth_points[2], mouth_points[3])
        v_left = euclidean_distance(mouth_points[4], mouth_points[5])
        v_right = euclidean_distance(mouth_points[6], mouth_points[7])
        mar = (v_left + v_center + v_right) / (2.0 * horiz_dist)
    else:
        v_center = euclidean_distance(mouth_points[2], mouth_points[3])
        mar = v_center / horiz_dist

    return float(mar)


def evaluate_drowsiness_score(
    ear: float,
    mar: float,
    head_tilt: float,
    ear_threshold: float = 0.21,
    mar_threshold: float = 0.60,
    head_tilt_threshold: float = 15.0,
) -> Tuple[int, Dict[str, bool]]:
    """
    Evaluates multi-factor drowsiness risk score (0 to 3) based on:
    - Eye closure (EAR < threshold)
    - Yawning (MAR > threshold)
    - Head nodding / tilting (Tilt > threshold)
    """
    eyes_closed = bool(ear < ear_threshold) if ear > 0.0 else False
    yawning = bool(mar > mar_threshold) if mar > 0.0 else False
    head_tilted = bool(head_tilt >= head_tilt_threshold)

    score = int(eyes_closed) + int(yawning) + int(head_tilted)
    breakdown = {
        "eyes_closed": eyes_closed,
        "yawning": yawning,
        "head_tilted": head_tilted,
    }
    return score, breakdown
