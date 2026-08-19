"""
Configuration Module for Driver Drowsiness Detection System.

Centralizes all default parameters, thresholds, paths, camera settings,
and UI styling tokens.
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
    MAR_THRESHOLD: float = 0.65  # Mouth Aspect Ratio for yawn detection (future/scaffolding)

    # Alarm and alert settings
    ALARM_COOLDOWN_SECONDS: float = 3.0  # minimum seconds between repeated alarm audio triggers
    SOUND_DIR: Path = Path("assets")
    SOUND_FILE: str = "alarm.wav"

    # Camera and video capture settings
    CAMERA_INDEX: int = 0
    FRAME_WIDTH: int = 640
    FRAME_HEIGHT: int = 480
    TARGET_FPS: int = 30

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
    COLOR_SAFE: Tuple[int, int, int] = (0, 220, 0)         # Bright Green
    COLOR_WARNING: Tuple[int, int, int] = (0, 165, 255)    # Orange
    COLOR_ALERT: Tuple[int, int, int] = (0, 0, 255)        # Pure Red
    COLOR_TEXT: Tuple[int, int, int] = (255, 255, 255)     # White
    COLOR_TEXT_DIM: Tuple[int, int, int] = (180, 180, 180) # Light Gray
    COLOR_BG: Tuple[int, int, int] = (24, 24, 24)          # Dark Slate
    COLOR_EYE_CONTOUR: Tuple[int, int, int] = (255, 255, 0)# Cyan/Yellow
    COLOR_BAR_BG: Tuple[int, int, int] = (60, 60, 60)      # Medium Gray

    # HUD Dimensions
    HUD_TOP_HEIGHT: int = 80
    HUD_BOTTOM_HEIGHT: int = 50


# Default singleton instance for easy import
DEFAULT_CONFIG = AppConfig()
