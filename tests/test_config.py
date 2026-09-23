"""
Unit Tests for Configuration Settings.
"""

from config import AppConfig, DEFAULT_CONFIG


def test_default_config_values():
    """Verifies that default config values match specifications."""
    assert DEFAULT_CONFIG.EAR_THRESHOLD == 0.21
    assert DEFAULT_CONFIG.CONSECUTIVE_TIME_WINDOW == 2.0
    assert DEFAULT_CONFIG.MAR_THRESHOLD == 0.60
    assert DEFAULT_CONFIG.HEAD_TILT_THRESHOLD == 15.0
    assert DEFAULT_CONFIG.ALARM_COOLDOWN_SECONDS == 3.0
    assert DEFAULT_CONFIG.CAMERA_INDEX == 0
    assert DEFAULT_CONFIG.FRAME_WIDTH == 640
    assert DEFAULT_CONFIG.FRAME_HEIGHT == 480
    assert DEFAULT_CONFIG.DASHBOARD_WIDTH == 1024
    assert DEFAULT_CONFIG.DASHBOARD_HEIGHT == 720
    assert DEFAULT_CONFIG.TARGET_FPS == 30
    assert DEFAULT_CONFIG.MAX_NUM_FACES == 1


def test_custom_config_override():
    """Verifies that custom configuration values can be set."""
    custom_cfg = AppConfig(
        EAR_THRESHOLD=0.25,
        CONSECUTIVE_TIME_WINDOW=1.5,
        MAR_THRESHOLD=0.70,
        HEAD_TILT_THRESHOLD=20.0,
        ALARM_COOLDOWN_SECONDS=5.0,
        CAMERA_INDEX=1,
    )
    assert custom_cfg.EAR_THRESHOLD == 0.25
    assert custom_cfg.CONSECUTIVE_TIME_WINDOW == 1.5
    assert custom_cfg.MAR_THRESHOLD == 0.70
    assert custom_cfg.HEAD_TILT_THRESHOLD == 20.0
    assert custom_cfg.ALARM_COOLDOWN_SECONDS == 5.0
    assert custom_cfg.CAMERA_INDEX == 1
