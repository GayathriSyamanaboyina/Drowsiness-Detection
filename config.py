"""
Configuration Module for Driver Drowsiness Detection System.

Centralizes all default parameters, thresholds, paths, camera settings,
and UI dashboard styling tokens.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple


@dataclass
class AppConfig:
    """Application configuration settings."""

    # Drowsiness detection parameters
    EAR_THRESHOLD: float = 0.21
    CONSECUTIVE_TIME_WINDOW: float = 2.0  # seconds of continuous eye closure to trigger alert
    MAR_THRESHOLD: float = 0.60  # Mouth Aspect Ratio for yawn detection
    YAWN_CONSECUTIVE_TIME_WINDOW: float = 1.2  # seconds of continuous yawning to trigger alert
    HEAD_TILT_THRESHOLD: float = 15.0  # degrees of head tilt before marked as drowsy/tilting
    HEAD_TILT_CONSECUTIVE_TIME_WINDOW: float = 1.5  # seconds of continuous tilt to trigger alert

    # Alarm and alert settings
    ALARM_COOLDOWN_SECONDS: float = 3.0  # minimum seconds between repeated alarm audio triggers
    SOUND_DIR: Path = Path("assets")
    SOUND_FILE: str = "alarm.wav"

    # Camera and video capture settings
    CAMERA_INDEX: int = 0
    FRAME_WIDTH: int = 640
    FRAME_HEIGHT: int = 480
    TARGET_FPS: int = 30

    # Display dimensions (Standard pro view)
    DASHBOARD_WIDTH: int = 1024
    DASHBOARD_HEIGHT: int = 720

    # MediaPipe Face Landmarker model settings
    MODEL_PATH: str = "face_landmarker.task"
    MODEL_URL: str = (
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
        "face_landmarker/float16/latest/face_landmarker.task"
    )
    MIN_FACE_DETECTION_CONFIDENCE: float = 0.5
    MIN_FACE_PRESENCE_CONFIDENCE: float = 0.5
    MAX_NUM_FACES: int = 1

    # Logging settings
    LOG_FILE: str = "drowsiness_session.log"

    # UI Display and Color settings (BGR format for OpenCV)
    COLOR_SAFE: Tuple[int, int, int] = (67, 190, 71)          # Bright Green
    COLOR_WARNING: Tuple[int, int, int] = (0, 165, 255)       # Amber/Orange
    COLOR_ALERT: Tuple[int, int, int] = (47, 47, 220)         # Red
    COLOR_TEXT: Tuple[int, int, int] = (255, 255, 255)        # Pure White
    COLOR_TEXT_DIM: Tuple[int, int, int] = (190, 195, 205)    # Slate Gray
    COLOR_BG: Tuple[int, int, int] = (38, 20, 11)             # Dark Navy (#0b1426)
    COLOR_PANEL_BG: Tuple[int, int, int] = (58, 35, 18)       # Slate Card BG (#12233a)
    COLOR_FLOWCHART_BG: Tuple[int, int, int] = (72, 43, 15)   # Deep Blue (#0f2b48)
    COLOR_MESH_DOTS: Tuple[int, int, int] = (235, 200, 0)     # Vibrant Cyan
    COLOR_BBOX: Tuple[int, int, int] = (0, 220, 50)           # Bright Green Box
    COLOR_EYE_CONTOUR: Tuple[int, int, int] = (255, 230, 0)   # Cyan
    COLOR_BAR_BG: Tuple[int, int, int] = (60, 60, 60)         # Medium Gray

    # HUD Dimensions
    HUD_TOP_HEIGHT: int = 80
    HUD_BOTTOM_HEIGHT: int = 50


# Default singleton instance for easy import
DEFAULT_CONFIG = AppConfig()
