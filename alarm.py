"""
Non-Blocking Audio Alarm System Module.

Provides non-blocking audio alerting with pygame mixer, synthesized alert tone
generation for zero-dependency operation, cooldown enforcement, and multi-tier
fallback (winsound / console bell) if audio hardware is unavailable.
"""

import math
import struct
import sys
import threading
import time
import wave
from pathlib import Path
from typing import Optional


class AlarmSystem:
    """
    Manages non-blocking audio alarm playback with cooldown enforcement.
    """

    def __init__(
        self,
        sound_path: Optional[str] = None,
        cooldown_seconds: float = 3.0,
        frequency: int = 1200,
        duration_ms: int = 800,
    ):
        """
        Initializes the Alarm System.

        Args:
            sound_path: Path to .wav alarm file. If None or not found, synthesizes one.
            cooldown_seconds: Minimum cooldown between repeated alerts in seconds.
            frequency: Frequency in Hz for synthetic tone generation.
            duration_ms: Duration in milliseconds for synthetic tone generation.
        """
        self.cooldown_seconds = cooldown_seconds
        self.last_triggered_time: float = 0.0
        self.is_playing: bool = False
        self.pygame_available: bool = False
        self.sound_obj = None

        # Resolve or generate sound file
        assets_dir = Path("assets")
        assets_dir.mkdir(exist_ok=True)

        if sound_path is None:
            self.sound_path = assets_dir / "alarm.wav"
        else:
            self.sound_path = Path(sound_path)

        if not self.sound_path.exists():
            self._generate_alert_wav(self.sound_path, frequency=frequency, duration_ms=duration_ms)

        # Initialize Pygame Mixer
        self._init_audio()

    def _generate_alert_wav(self, file_path: Path, frequency: int = 1200, duration_ms: int = 800) -> None:
        """
        Generates a clean dual-pulse warning beep WAV file.
        """
        sample_rate = 44100
        num_samples = int(sample_rate * (duration_ms / 1000.0))

        try:
            with wave.open(str(file_path), "w") as wav_file:
                wav_file.setnchannels(1)       # Mono
                wav_file.setsampwidth(2)      # 16-bit
                wav_file.setframerate(sample_rate)

                data = bytearray()
                for i in range(num_samples):
                    t = float(i) / sample_rate
                    # Dual-pulse siren modulation (two 300ms pulses with 100ms gap)
                    pulse_time = t % 0.4
                    if pulse_time < 0.3:
                        # Frequency warble between f and f*1.25
                        inst_freq = frequency + 250.0 * math.sin(2.0 * math.pi * 8.0 * t)
                        sample = 0.75 * math.sin(2.0 * math.pi * inst_freq * t)
                    else:
                        sample = 0.0

                    int_sample = int(sample * 32767.0)
                    data.extend(struct.pack("<h", max(-32768, min(32767, int_sample))))

                wav_file.writeframes(data)
        except Exception as err:
            print(f"[AlarmSystem] Warning: Could not generate alert WAV file: {err}")

    def _init_audio(self) -> None:
        """Attempts to initialize pygame.mixer and load the sound file."""
        try:
            import pygame
            # Initialize mixer if not already initialized
            if not pygame.mixer.get_init():
                pygame.mixer.init(frequency=44100, size=-16, channels=2, buffer=512)
            if self.sound_path.exists():
                self.sound_obj = pygame.mixer.Sound(str(self.sound_path))
                self.pygame_available = True
        except Exception as err:
            self.pygame_available = False
            print(f"[AlarmSystem] Pygame mixer unavailable ({err}). Fallback mechanism enabled.")

    def trigger(self) -> bool:
        """
        Triggers the alarm if cooldown period has elapsed.
        Runs asynchronously in a non-blocking worker thread.

        Returns:
            bool: True if alarm was triggered, False if blocked by cooldown.
        """
        current_time = time.time()
        if (current_time - self.last_triggered_time) < self.cooldown_seconds:
            return False

        self.last_triggered_time = current_time
        # Launch non-blocking playback in separate daemon thread
        threading.Thread(target=self._play_sound_worker, daemon=True).start()
        return True

    def _play_sound_worker(self) -> None:
        """Worker thread to execute audio playback without blocking main video loop."""
        self.is_playing = True
        try:
            if self.pygame_available and self.sound_obj is not None:
                self.sound_obj.play()
            else:
                self._fallback_beep()
        except Exception as err:
            print(f"[AlarmSystem] Audio playback error: {err}")
            self._fallback_beep()
        finally:
            self.is_playing = False

    def _fallback_beep(self) -> None:
        """System fallback when Pygame audio is unavailable."""
        if sys.platform == "win32":
            try:
                import winsound
                winsound.Beep(1200, 500)
                return
            except Exception:
                pass
        # Terminal ASCII Bell fallback
        sys.stdout.write("\a")
        sys.stdout.flush()

    def stop(self) -> None:
        """Stops any currently playing audio."""
        if self.pygame_available and self.sound_obj is not None:
            try:
                self.sound_obj.stop()
            except Exception:
                pass
        self.is_playing = False
