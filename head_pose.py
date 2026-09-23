"""
Head Pose and Tilt Estimation Module.

Estimates 3D head orientation (Pitch, Yaw, Roll) and head tilt angle
using 2D facial landmark points, a canonical 3D facial model, and
OpenCV solvePnP with camera calibration geometry.
"""

from typing import Any, Dict, List, Optional, Tuple, Union
import cv2
import numpy as np

# Canonical 3D anthropometric facial model points (in mm, centered at nose bridge/tip)
FACE_3D_MODEL = np.array([
    [0.0, 0.0, 0.0],          # Nose tip (landmark 1 / 4)
    [0.0, -330.0, -65.0],      # Chin (landmark 152)
    [-225.0, 170.0, -135.0],   # Left eye outer corner (landmark 263)
    [225.0, 170.0, -135.0],    # Right eye outer corner (landmark 33)
    [-150.0, -150.0, -125.0],  # Left mouth corner (landmark 291)
    [150.0, -150.0, -125.0],   # Right mouth corner (landmark 61)
], dtype=np.float64)

# Corresponding landmark indices in MediaPipe Face Mesh
HEAD_POSE_LANDMARK_INDICES = [1, 152, 263, 33, 291, 61]


class HeadPoseEstimator:
    """
    Estimates 3D head pose and tilt angle from facial landmark detections.
    """

    def __init__(self, tilt_threshold_degrees: float = 15.0):
        """
        Args:
            tilt_threshold_degrees: Angle in degrees beyond which head is considered tilted.
        """
        self.tilt_threshold_degrees = tilt_threshold_degrees

    def estimate_pose(
        self,
        landmarks: Any,
        frame_width: int,
        frame_height: int,
    ) -> Dict[str, float]:
        """
        Computes 3D head pose angles (pitch, yaw, roll) and total tilt.

        Args:
            landmarks: MediaPipe NormalizedLandmarkList or list of landmark objects
            frame_width: Video frame width in pixels
            frame_height: Video frame height in pixels

        Returns:
            Dict[str, float]: {
                'pitch': pitch_degrees,
                'yaw': yaw_degrees,
                'roll': roll_degrees,
                'tilt': total_tilt_degrees,
                'is_tilted': bool
            }
        """
        default_result = {
            "pitch": 0.0,
            "yaw": 0.0,
            "roll": 0.0,
            "tilt": 0.0,
            "is_tilted": False,
        }

        if landmarks is None or frame_width <= 0 or frame_height <= 0:
            return default_result

        # Extract 2D image coordinates for the 6 key points
        image_points = []
        try:
            for idx in HEAD_POSE_LANDMARK_INDICES:
                lm = landmarks[idx]
                if hasattr(lm, "x") and hasattr(lm, "y"):
                    px = float(lm.x * frame_width)
                    py = float(lm.y * frame_height)
                elif isinstance(lm, (list, tuple)) and len(lm) >= 2:
                    px = float(lm[0] * frame_width if lm[0] <= 1.0 else lm[0])
                    py = float(lm[1] * frame_height if lm[1] <= 1.0 else lm[1])
                elif isinstance(lm, dict) and "x" in lm and "y" in lm:
                    px = float(lm["x"] * frame_width)
                    py = float(lm["y"] * frame_height)
                else:
                    return default_result
                image_points.append([px, py])
        except (IndexError, KeyError, TypeError):
            return default_result

        image_points_2d = np.array(image_points, dtype=np.float64)

        # Approximate camera intrinsic matrix assuming focal length ~= frame width
        focal_length = float(frame_width)
        center = (float(frame_width) / 2.0, float(frame_height) / 2.0)
        camera_matrix = np.array(
            [[focal_length, 0.0, center[0]], [0.0, focal_length, center[1]], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        dist_coeffs = np.zeros((4, 1), dtype=np.float64)

        # Solve Perspective-n-Point
        success, rvec, tvec = cv2.solvePnP(
            FACE_3D_MODEL,
            image_points_2d,
            camera_matrix,
            dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )

        if not success:
            return default_result

        # Convert rotation vector to rotation matrix
        rmat, _ = cv2.Rodrigues(rvec)

        # Decompose rotation matrix into Euler angles (degrees)
        euler_angles, _, _, _, _, _ = cv2.RQDecomp3x3(rmat)

        # In OpenCV RQDecomp:
        # euler_angles[0]: Pitch (X-axis rotation, nod forward/backward)
        # euler_angles[1]: Yaw   (Y-axis rotation, turn left/right)
        # euler_angles[2]: Roll  (Z-axis rotation, tilt sideways)
        pitch = float(euler_angles[0])
        yaw = float(euler_angles[1])
        roll = float(euler_angles[2])

        # Head tilt magnitude: pitch & roll deviation
        tilt = float(np.sqrt(pitch**2 + roll**2))
        is_tilted = tilt >= self.tilt_threshold_degrees

        return {
            "pitch": round(pitch, 1),
            "yaw": round(yaw, 1),
            "roll": round(roll, 1),
            "tilt": round(tilt, 1),
            "is_tilted": is_tilted,
        }
