"""
Face and Landmark Detector Module using MediaPipe.

Wraps MediaPipe Face Landmarker with automatic model provisioning,
BGR/RGB format handling, and clean error handling.
"""

from pathlib import Path
from typing import Any, List, Optional
import urllib.request
import numpy as np

import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from config import DEFAULT_CONFIG


class FaceLandmarkDetector:
    """
    Detects facial landmarks in real-time video frames using MediaPipe FaceLandmarker.
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        num_faces: int = DEFAULT_CONFIG.MAX_NUM_FACES,
        min_face_detection_confidence: float = DEFAULT_CONFIG.MIN_FACE_DETECTION_CONFIDENCE,
        min_face_presence_confidence: float = DEFAULT_CONFIG.MIN_FACE_PRESENCE_CONFIDENCE,
    ):
        """
        Initializes the Face Landmark Detector.

        Args:
            model_path: Path to face_landmarker.task model file.
            num_faces: Maximum number of faces to detect (default 1 for driver).
            min_face_detection_confidence: Minimum detection confidence threshold.
            min_face_presence_confidence: Minimum presence confidence threshold.
        """
        self.model_path = Path(model_path or DEFAULT_CONFIG.MODEL_PATH)
        self._ensure_model_exists()

        base_options = python.BaseOptions(model_asset_path=str(self.model_path))
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.IMAGE,
            num_faces=num_faces,
            min_face_detection_confidence=min_face_detection_confidence,
            min_face_presence_confidence=min_face_presence_confidence,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
        )
        self.landmarker = vision.FaceLandmarker.create_from_options(options)

    def _ensure_model_exists(self) -> None:
        """Downloads the MediaPipe Face Landmarker model if not present locally."""
        if not self.model_path.exists():
            print(f"[Detector] Downloading MediaPipe Face Landmarker model to {self.model_path}...")
            try:
                self.model_path.parent.mkdir(parents=True, exist_ok=True)
                urllib.request.urlretrieve(DEFAULT_CONFIG.MODEL_URL, str(self.model_path))
                print("[Detector] Model downloaded successfully.")
            except Exception as err:
                raise RuntimeError(
                    f"Failed to download Face Landmarker model from {DEFAULT_CONFIG.MODEL_URL}: {err}"
                ) from err

    def detect(self, frame_bgr: np.ndarray) -> Optional[List[Any]]:
        """
        Processes a BGR video frame and extracts facial landmarks for the primary face.

        Args:
            frame_bgr: Input video frame as a NumPy array (BGR format).

        Returns:
            Optional[List[Any]]: List of 478/468 landmark points for the first detected face,
                                 or None if no face is detected.
        """
        if frame_bgr is None or frame_bgr.size == 0:
            return None

        # Convert BGR (OpenCV) to RGB (MediaPipe)
        import cv2
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

        # Convert to MediaPipe Image
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)

        # Execute inference
        detection_result = self.landmarker.detect(mp_image)

        if detection_result and detection_result.face_landmarks:
            # Return landmarks of the primary face (index 0)
            return detection_result.face_landmarks[0]

        return None

    def close(self) -> None:
        """Closes and releases MediaPipe resources."""
        if hasattr(self, "landmarker") and self.landmarker is not None:
            self.landmarker.close()
