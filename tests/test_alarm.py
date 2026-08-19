"""
Unit Tests for Audio Alarm System.
"""

import time
from pathlib import Path
from alarm import AlarmSystem


def test_alarm_wav_generation(tmp_path):
    """Verifies that alert sound file is automatically generated if missing."""
    test_wav = tmp_path / "test_alarm.wav"
    alarm = AlarmSystem(sound_path=str(test_wav), cooldown_seconds=1.0)

    assert test_wav.exists()
    assert test_wav.stat().st_size > 0


def test_alarm_cooldown_logic(tmp_path):
    """Verifies that cooldown prevents overlapping audio triggers."""
    test_wav = tmp_path / "test_alarm.wav"
    alarm = AlarmSystem(sound_path=str(test_wav), cooldown_seconds=0.5)

    # First trigger should succeed
    first_trigger = alarm.trigger()
    assert first_trigger is True

    # Immediate second trigger within cooldown should be blocked
    second_trigger = alarm.trigger()
    assert second_trigger is False

    # Wait for cooldown to expire
    time.sleep(0.55)

    # Third trigger should succeed after cooldown
    third_trigger = alarm.trigger()
    assert third_trigger is True
