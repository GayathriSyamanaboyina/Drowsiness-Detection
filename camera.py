"""
Webcam Video Capture Module.

Provides robust OpenCV camera capture with configurable resolution/FPS,
exception handling, and context manager support.
"""

from typing import Optional, Tuple
import cv2
import numpy as np

from config import DEFAULT_CONFIG


class CameraError(Exception):
    """Custom exception raised when webcam initialization or capture fails."""
    pass


class Camera:
    """
    Manages OpenCV VideoCapture lifecycle with graceful error handling.
    """

    def __init__(
        self,
        camera_index: int = DEFAULT_CONFIG.CAMERA_INDEX,
        width: int = DEFAULT_CONFIG.FRAME_WIDTH,
        height: int = DEFAULT_CONFIG.FRAME_HEIGHT,
        fps: int = DEFAULT_CONFIG.TARGET_FPS,
    ):
        """
        Initializes the Camera stream.

        Args:
            camera_index: Device index of the webcam (default 0).
            width: Desired capture frame width.
            height: Desired capture frame height.
            fps: Desired target capture frame rate.
        """
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self.fps = fps
        self.cap: Optional[cv2.VideoCapture] = None

    def start(self) -> "Camera":
        """
        Opens and configures the webcam stream.

        Raises:
            CameraError: If camera cannot be opened or is in use by another application.
        """
        # Try DirectShow on Windows for fastest startup, fallback to default backend
        self.cap = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
        if not self.cap.isOpened():
            self.cap = cv2.VideoCapture(self.camera_index)

        if not self.cap.isOpened():
            raise CameraError(
                f"Failed to open camera at index {self.camera_index}. "
                f"Please verify your webcam is connected, drivers are active, "
                f"and no other application (e.g., Zoom, Teams) is currently using it."
            )

        # Apply camera properties
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self.cap.set(cv2.CAP_PROP_FPS, self.fps)

        return self

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        """
        Captures a single frame from the camera.

        Returns:
            Tuple[bool, Optional[np.ndarray]]: (success, frame)
        """
        if self.cap is None or not self.cap.isOpened():
            return False, None

        ret, frame = self.cap.read()
        return ret, frame

    def release(self) -> None:
        """Releases the camera hardware resource."""
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def __enter__(self) -> "Camera":
        return self.start()

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.release()
