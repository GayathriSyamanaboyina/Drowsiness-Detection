# System Architecture

## Real-Time Driver Drowsiness Detection System

This document outlines the architecture, data-flow pipeline, state machine, and module responsibilities for the real-time driver drowsiness detection system.

---

## 1. High-Level Data Flow

```mermaid
flowchart TD
    A[Webcam Video Stream] -->|Raw BGR Frames| B[camera.py: Camera Capture]
    B -->|Mirror & Frame Sync| C[detector.py: MediaPipe FaceLandmarker]
    C -->|468+ 3D Normalized Landmarks| D[landmarks.py: Eye Subset Extraction]
    D -->|6-Point Pixel Coordinates| E[ear.py: Eye Aspect Ratio Computation]
    E -->|Average EAR Metric| F[app.py: Drowsiness State Machine]
    F -->|If Closed >= 2.0s| G[alarm.py: Audio Alert Dispatcher]
    F -->|Telemetry & Visual Cues| H[OpenCV Real-Time HUD Overlay]
    G -->|Non-blocking Playback| I[Pygame Mixer / Fallback Beep]
    H -->|Annotated Frame| J[Desktop Display Window]
```

---

## 2. Module Breakdown & Responsibilities

| Module | File | Primary Responsibility |
|---|---|---|
| **Configuration** | `config.py` | Centralizes default thresholds (`EAR_THRESHOLD = 0.21`, `CONSECUTIVE_TIME_WINDOW = 2.0s`), camera dimensions, audio paths, and HUD UI styling tokens. |
| **Camera Capture** | `camera.py` | Manages OpenCV `VideoCapture` streams, handles hardware connection errors gracefully with custom `CameraError`, and supports context managers. |
| **Landmark Detection** | `detector.py` | Interfaces with MediaPipe's high-performance `FaceLandmarker` task, automatically provisioned and accelerated via CPU XNNPACK delegates. |
| **Landmark Extraction** | `landmarks.py` | Maps canonical 6-point landmark indices for left/right eyes (`LEFT_EYE_INDICES`, `RIGHT_EYE_INDICES`) and converts normalized coordinates into pixel coordinates. |
| **EAR Math** | `ear.py` | Implements the Soukupová & Čech (2016) Eye Aspect Ratio formula with zero-division safeguards, combined multi-eye averaging, and Mouth Aspect Ratio (MAR) support. |
| **Alarm System** | `alarm.py` | Non-blocking audio alerting via `pygame.mixer` with automatic waveform synthesizer fallback and cooldown protection (`ALARM_COOLDOWN_SECONDS = 3.0s`). |
| **Application & HUD** | `app.py` | Orchestrates the video loop, state machine transitions (`ALERT`, `EYES_CLOSED`, `DROWSY`, `NO_FACE`), glowing eye contours, HUD telemetry, and session logging. |

---

## 3. Drowsiness State Machine

```mermaid
stateDiagram-v2
    [*] --> NO_FACE
    NO_FACE --> ALERT : Face detected
    ALERT --> NO_FACE : Face lost
    ALERT --> EYES_CLOSED : EAR < 0.21 (Start timer)
    EYES_CLOSED --> ALERT : EAR >= 0.21 (Reset timer)
    EYES_CLOSED --> NO_FACE : Face lost (Reset timer)
    EYES_CLOSED --> DROWSY : Closed time >= 2.0s (Trigger Alarm)
    DROWSY --> ALERT : EAR >= 0.21 (Reset timer & silence)
    DROWSY --> NO_FACE : Face lost (Reset timer)
```

### State Definitions:
- **`ALERT`**: Driver's eyes are open ($EAR \ge 0.21$). Normal operational state.
- **`EYES_CLOSED`**: Driver's eyes are closed ($EAR < 0.21$), but continuous duration is $< 2.0\text{s}$ (e.g. natural blinking).
- **`DROWSY`**: Eyes have remained closed continuously for $\ge 2.0\text{s}$. Audible alarm triggers and full-screen flashing alert activates.
- **`NO_FACE`**: No face detected in frame. Timer is reset immediately to prevent false alarms if driver briefly looks away.

---

## 4. Eye Aspect Ratio (EAR) Mathematical Formulation

For 6 canonical eye landmark points:
- $p_1, p_4$: Horizontal eye corners
- $p_2, p_6$: Vertical top-bottom pair 1
- $p_3, p_5$: Vertical top-bottom pair 2

$$\text{EAR} = \frac{\|p_2 - p_6\|_2 + \|p_3 - p_5\|_2}{2.0 \cdot \|p_1 - p_4\|_2}$$

When the eye is open, EAR is typically between **0.28 and 0.38**. When the eye is closed, EAR drops below **0.18**. A default threshold of **0.21** provides reliable separation with minimal false triggers.
