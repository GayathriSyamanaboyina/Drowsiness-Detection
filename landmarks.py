"""
Landmark Definition and Extraction Module.

Defines canonical MediaPipe Face Mesh landmark indices for eyes, mouth,
eyebrows, nose, face contour, and provides coordinate extraction functions
for aspect ratios, bounding boxes, and mesh visualization.
"""

from typing import List, Tuple, Any, Optional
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

# Inner lip indices for accurate oral aperture and yawn detection:
# [left_corner, right_corner, top_center, bottom_center, top_left, bottom_left, top_right, bottom_right]
MOUTH_INDICES: List[int] = [78, 308, 13, 14, 82, 87, 312, 317]

# Outer lip outline for visual rendering
LIPS_OUTLINE_INDICES: List[int] = [
    61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 185, 40, 39, 37, 0, 267, 269, 270, 409
]

# Facial feature landmark subsets for UI face mesh rendering
LEFT_EYEBROW_INDICES: List[int] = [70, 63, 105, 66, 107]
RIGHT_EYEBROW_INDICES: List[int] = [336, 296, 334, 293, 300]
NOSE_BRIDGE_INDICES: List[int] = [168, 6, 197, 195, 5, 4, 1, 19, 94, 2]
FACE_OVAL_INDICES: List[int] = [
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378,
    400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109
]

# Curated landmark points for facial mesh overlay
FACE_MESH_DISPLAY_INDICES: List[int] = sorted(list(set(
    LEFT_EYE_FULL_CONTOUR + RIGHT_EYE_FULL_CONTOUR +
    LEFT_EYEBROW_INDICES + RIGHT_EYEBROW_INDICES +
    NOSE_BRIDGE_INDICES + LIPS_OUTLINE_INDICES
)))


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
    """
    left_eye = extract_landmarks_points(landmarks, LEFT_EYE_INDICES, frame_width, frame_height)
    right_eye = extract_landmarks_points(landmarks, RIGHT_EYE_INDICES, frame_width, frame_height)
    return left_eye, right_eye


def extract_mouth_landmarks(
    landmarks: Any,
    frame_width: int,
    frame_height: int,
) -> np.ndarray:
    """
    Extracts inner mouth landmark coordinates for accurate MAR calculation.
    """
    return extract_landmarks_points(landmarks, MOUTH_INDICES, frame_width, frame_height)


def extract_face_bbox(
    landmarks: Any,
    frame_width: int,
    frame_height: int,
    margin_ratio: float = 0.10,
) -> Optional[Tuple[int, int, int, int]]:
    """
    Calculates the bounding box (x1, y1, x2, y2) around the face with margin.
    """
    if landmarks is None or len(landmarks) == 0:
        return None

    xs = []
    ys = []
    for lm in landmarks:
        if hasattr(lm, "x") and hasattr(lm, "y"):
            xs.append(lm.x * frame_width)
            ys.append(lm.y * frame_height)
        elif isinstance(lm, (list, tuple)) and len(lm) >= 2:
            xs.append(lm[0] * frame_width if lm[0] <= 1.0 else lm[0])
            ys.append(lm[1] * frame_height if lm[1] <= 1.0 else lm[1])

    if not xs or not ys:
        return None

    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)

    w = max_x - min_x
    h = max_y - min_y

    x1 = max(0, int(min_x - w * margin_ratio))
    y1 = max(0, int(min_y - h * (margin_ratio * 1.2)))
    x2 = min(frame_width, int(max_x + w * margin_ratio))
    y2 = min(frame_height, int(max_y + h * margin_ratio))

    return x1, y1, x2, y2
