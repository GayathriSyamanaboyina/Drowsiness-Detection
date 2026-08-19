# Real-Time Driver Drowsiness Detection System

A lightweight, real-time webcam-based drowsiness detection system built with **OpenCV** and **MediaPipe Face Landmarker**. Designed to monitor driver eye closure, calculate Eye Aspect Ratio (EAR), distinguish natural blinks from fatigue, and trigger non-blocking audible and visual alerts before micro-sleep leads to danger.

---

## Key Features

- **Real-Time Landmark Tracking**: Extracts 468+ facial landmarks using MediaPipe FaceLandmarker with CPU XNNPACK hardware acceleration.
- **Accurate EAR Math**: Computes Euclidean Eye Aspect Ratio (Soukupová & Čech formula) with zero-division safeguards.
- **Blink vs. Fatigue Discrimination**: Configurable time window (default 2.0s) prevents false positives caused by normal blinking.
- **Non-Blocking Audible Alerts**: Asynchronous sound playback with cooldown enforcement (default 3.0s) and fallback synthesized audio.
- **Modern HUD Overlay**: Real-time FPS, live EAR metric display, eye contour highlighting, closure progress bar, and flashing warning banner.
- **Session & Event Logging**: Automatically records timestamped alerts and full session summaries.
- **Zero-Configuration Setup**: Generates alert audio on-the-fly and downloads model assets automatically.

---

## Project Structure

```
drowsiness_detection/
├── app.py                     # Main application entry point & visualization HUD
├── config.py                  # Centralized configuration dataclass & parameters
├── camera.py                  # OpenCV VideoCapture wrapper & error handling
├── detector.py                # MediaPipe FaceLandmarker wrapper
├── landmarks.py               # Landmark indices & coordinate extraction helpers
├── ear.py                     # EAR and MAR mathematical computation
├── alarm.py                   # Non-blocking audio playback & synthesizers
├── requirements.txt           # Python dependencies
├── assets/                    # Audio assets (auto-generated)
├── docs/
│   ├── ARCHITECTURE.md        # System design, data-flow & state machine
│   └── CALIBRATION_GUIDE.md   # EAR threshold calibration instructions
└── tests/
    ├── test_ear.py            # Unit tests for EAR/MAR calculations
    ├── test_config.py         # Unit tests for config parameters
    ├── test_landmarks.py      # Unit tests for coordinate extraction
    └── test_alarm.py          # Unit tests for audio cooldown & fallback
```

---

## Installation & Quick Start

### 1. Prerequisites
- Python 3.10 or higher
- Standard RGB webcam

### 2. Install Dependencies
```powershell
pip install -r requirements.txt
```

### 3. Run Application
```powershell
python app.py
```

---

## Command-Line Options

You can customize parameters directly from the command line:

```powershell
python app.py [OPTIONS]
```

| Flag | Type | Default | Description |
|---|---|---|---|
| `--camera` | `int` | `0` | Webcam index (0 for default built-in camera) |
| `--ear-threshold` | `float` | `0.21` | EAR threshold below which eye is marked closed |
| `--time-window` | `float` | `2.0` | Continuous closed seconds before alarm triggers |
| `--cooldown` | `float` | `3.0` | Cooldown in seconds between audio alert sounds |
| `--width` | `int` | `640` | Video frame capture width |
| `--height` | `int` | `480` | Video frame capture height |
| `--show-mesh` | `flag` | `False` | Render full 468-point facial mesh points |
| `--log-file` | `str` | `drowsiness_session.log` | Destination file for session telemetry logs |

### Example CLI Usages:
```powershell
# Calibrate for a sensitive 1.5s warning window:
python app.py --ear-threshold 0.23 --time-window 1.5

# Use an external USB webcam (index 1) with full face mesh:
python app.py --camera 1 --show-mesh
```

---

## Keyboard Controls

| Key | Action |
|---|---|
| `q` or `ESC` | Exit application cleanly and print session summary |
| `m` | Toggle full face mesh points on/off |

---

## Running Unit Tests

Run the full automated test suite (no physical webcam required):
```powershell
python -m pytest tests/ -v
```

---

## License & Disclaimer

This software is developed for research, education, and prototyping purposes. It is not a certified Automotive Safety Integrity Level (ASIL) or Advanced Driver Assistance System (ADAS) device.
