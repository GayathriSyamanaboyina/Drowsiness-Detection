# Real-Time Driver Drowsiness Detection System

A real-time webcam-based multi-modal drowsiness monitoring system built with **OpenCV** and **MediaPipe Face Landmarker**. Designed to monitor driver alertness using **Eye Aspect Ratio (EAR)**, **Mouth Aspect Ratio (MAR) yawn detection**, and **3D Head Pose / Tilt estimation**, evaluating a composite **Drowsiness Risk Score (0/3 to 3/3)** and presenting a unified visual monitoring dashboard.

---

## Key Features

- **Multi-Modal Feature Tracking**:
  - **Eye Closure (EAR)**: Computes Eye Aspect Ratio (Soukupová & Čech formula) with zero-division protection.
  - **Yawn Detection (MAR)**: Monitors Mouth Aspect Ratio to identify fatigue-induced yawning.
  - **3D Head Pose & Tilt**: Estimates 3D head rotation angles (Pitch, Yaw, Roll) via OpenCV `solvePnP` and canonical facial models to detect head nodding/tilting.
- **Composite Drowsiness Scoring (0/3 to 3/3)**: Aggregates eye closure, yawning, and head nodding into an immediate risk assessment metric.
- **Unified Monitoring Dashboard**:
  - **Camera Feed View**: Live video with face bounding box (`Face Detected`), cyan facial landmark mesh, and in-feed HUD telemetry card.
  - **Status & Indicators Panel**: Dynamic status badge (`Status: ALERT / WARNING / DROWSY`), Drowsiness Score (`X/3`), individual status flags with icons, and driver safety banner (`Driver is Alert / Keep Going!` or warning card).
  - **Working Principle Sidebar**: Flowchart diagram detailing the end-to-end pipeline from Video Input through Alert Dispatch.
  - **Operational Reference Strip**: 5 operational state cards with real-time active state highlighting.
- **Non-Blocking Audible Alerts**: Asynchronous sound playback with cooldown enforcement (default 3.0s) and fallback synthesized audio.
- **Session & Event Logging**: Timestamped logging of all alert triggers with contributing metrics (EAR, MAR, Head Tilt, Score).

---

## Project Structure

```
drowsiness_detection/
├── app.py                     # Main application entry point & visualization pipeline
├── config.py                  # Centralized configuration dataclass & parameters
├── camera.py                  # OpenCV VideoCapture wrapper & error handling
├── detector.py                # MediaPipe FaceLandmarker wrapper
├── landmarks.py               # Landmark indices & coordinate extraction helpers
├── ear.py                     # EAR, MAR, and Drowsiness Risk calculation
├── head_pose.py               # 3D Head Pose & Tilt estimation using solvePnP
├── ui_dashboard.py            # High-resolution monitoring dashboard renderer
├── alarm.py                   # Non-blocking audio playback & synthesizers
├── requirements.txt           # Python dependencies
├── assets/                    # Audio alert assets (alarm.wav)
├── docs/
│   ├── ARCHITECTURE.md        # System design, data-flow & state machine
│   └── CALIBRATION_GUIDE.md   # EAR threshold calibration instructions
└── tests/
    ├── test_ear.py            # Unit tests for EAR/MAR/scoring calculations
    ├── test_head_pose.py      # Unit tests for 3D head pose and tilt estimation
    ├── test_config.py         # Unit tests for config parameters
    ├── test_landmarks.py      # Unit tests for coordinate extraction & bounding box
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

```powershell
python app.py [OPTIONS]
```

| Flag | Type | Default | Description |
|---|---|---|---|
| `--camera` | `int` | `0` | Webcam index (0 for default built-in camera) |
| `--ear-threshold` | `float` | `0.21` | EAR threshold below which eye is marked closed |
| `--mar-threshold` | `float` | `0.65` | MAR threshold above which mouth is marked yawning |
| `--head-tilt-threshold` | `float` | `15.0` | Head tilt angle in degrees before marked as tilted |
| `--time-window` | `float` | `2.0` | Continuous closed seconds before alarm triggers |
| `--yawn-window` | `float` | `1.5` | Continuous yawn seconds before alarm triggers |
| `--tilt-window` | `float` | `1.5` | Continuous tilt seconds before alarm triggers |
| `--cooldown` | `float` | `3.0` | Cooldown in seconds between audio alert sounds |
| `--width` | `int` | `640` | Video frame capture width |
| `--height` | `int` | `480` | Video frame capture height |
| `--show-mesh` | `flag` | `True` | Render facial landmark mesh points |
| `--log-file` | `str` | `drowsiness_session.log` | Destination file for session telemetry logs |

### Example CLI Usages:
```powershell
# Calibrate for a sensitive setup:
python app.py --ear-threshold 0.23 --mar-threshold 0.60 --head-tilt-threshold 12.0

# Use an external webcam (index 1):
python app.py --camera 1
```

---

## Keyboard Controls

| Key | Action |
|---|---|
| `q` or `ESC` | Exit application cleanly and print session summary |
| `m` | Toggle facial mesh landmark points on/off |

---

## Running Unit Tests

Run the full automated test suite:
```powershell
python -m pytest tests/ -v
```

---

## License & Disclaimer

This software is developed for research, education, and prototyping purposes. It is not a certified Automotive Safety Integrity Level (ASIL) or Advanced Driver Assistance System (ADAS) device.
