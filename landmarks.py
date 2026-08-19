"""
Landmark Definition and Extraction Module.

Defines canonical MediaPipe Face Mesh landmark indices for eye and mouth
regions and provides extraction functions to map normalized coordinates
to image pixel arrays.
"""

from typing import List, Tuple, Any
import numpy as np


# Standard 6-point landmark subsets for Eye Aspect Ratio (EAR)
# Left eye (subject's left, viewer's right)
LEFT_EYE_INDICES: List[int] = [362, 385, 387, 263, 373, 380]

# Right eye (subject's right, viewer's left)
RIGHT_EYE_INDICES: List[int] = [33, 160, 158, 133, 153, 144]

# Additional full eyelid contour indices for detailed visualization
LEFT_EYE_FULL_CONTOUR: List[int] = [
    362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398
]
RIGHT_EYE_FULL_CONTOUR: List[int] = [
    33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246
]

# Mouth indices for Mouth Aspect Ratio (MAR) yawn detection scaffolding
# [left corner, right corner, top-1, top-2, bottom-1, bottom-2, inner-top, inner-bottom]
MOUTH_INDICES: List[int] = [61, 291, 39, 181, 0, 17, 269, 405]


def extract_landmarks_points(
    landmarks: Any,
    indices: List[int],
    frame_width: int,
    frame_height: int,
) -> np.ndarray:
    """
    Extracts 2D pixel coordinates (x, y) for the specified landmark indices.

    Args:
        landmarks: MediaPipe NormalizedLandmarkList or list of landmark objects with x, y attrs
        indices: List of integer indices to extract
        frame_width: Width of the image frame in pixels
        frame_height: Height of the image frame in pixels

    Returns:
        np.ndarray: Array of shape (len(indices), 2) containing integer/float pixel coords
    """
    points = []
    # Support both list/sequence indexing and dictionary/object attribute access
    for idx in indices:
        if isinstance(landmarks, (list, tuple)):
            lm = landmarks[idx]
        elif hasattr(landmarks, "__getitem__"):
            lm = landmarks[idx]
        else:
            raise TypeError("Unsupported landmarks container type")

        # Extract normalized x, y and convert to pixel space
        if hasattr(lm, "x") and hasattr(lm, "y"):
            x = lm.x * frame_width
            y = lm.y * frame_height
        elif isinstance(lm, (list, tuple)) and len(lm) >= 2:
            x = lm[0] * frame_width if lm[0] <= 1.0 else lm[0]
            y = lm[1] * frame_height if lm[1] <= 1.0 else lm[1]
        elif isinstance(lm, dict) and "x" in lm and "y" in lm:
            x = lm["x"] * frame_width
            y = lm["y"] * frame_height
        else:
            raise ValueError(f"Unable to extract coordinates from landmark at index {idx}")

        points.append([x, y])

    return np.array(points, dtype=np.float64)


def extract_eye_landmarks(
    landmarks: Any,
    frame_width: int,
    frame_height: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extracts both left and right 6-point eye landmark coordinates.

    Args:
        landmarks: MediaPipe NormalizedLandmarkList
        frame_width: Image width in pixels
        frame_height: Image height in pixels

    Returns:
        Tuple[np.ndarray, np.ndarray]: (left_eye_points, right_eye_points)
    """
    left_eye = extract_landmarks_points(landmarks, LEFT_EYE_INDICES, frame_width, frame_height)
    right_eye = extract_landmarks_points(landmarks, RIGHT_EYE_INDICES, frame_width, frame_height)
    return left_eye, right_eye
