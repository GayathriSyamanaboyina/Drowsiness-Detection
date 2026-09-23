# System Architecture

## Real-Time Driver Drowsiness Detection System

This document outlines the architecture, data-flow pipeline, state machine, and module responsibilities for the multi-modal real-time driver drowsiness detection system.

---

## 1. High-Level Working Principle & Data Flow

The system operates on an automated multi-stage pipeline:

```mermaid
flowchart TD
    A[Video / Webcam Input] -->|Raw BGR Frames| B[MediaPipe Face Landmarks]
    B -->|468+ 3D Normalized Landmarks| C[Feature Extraction: EAR, MAR, Head Pose]
    C -->|Extracted Metrics| D[Temporal Analysis & Drowsiness Scoring]
    D -->|If Risk Thresholds Exceeded| E[Alert: Audio + Visual]
```

### End-to-End Component Flow:
```mermaid
flowchart TD
    A[camera.py: Video Capture] -->|Mirrored BGR Frame| B[detector.py: MediaPipe FaceLandmarker]
    B -->|468+ 3D Landmarks| C1[landmarks.py: Subset Extraction]
    C1 -->|Eye Landmarks| D1[ear.py: Eye Aspect Ratio]
    C1 -->|Mouth Landmarks| D2[ear.py: Mouth Aspect Ratio]
    C1 -->|3D Facial Keypoints| D3[head_pose.py: 3D Head Pose & Tilt]
    D1 & D2 & D3 --> E[app.py: Temporal State Machine & Scoring]
    E -->|When Risk / Drowsy| F[alarm.py: Audio Alert Dispatcher]
    E -->|Telemetry & Visual Overlays| G[ui_dashboard.py: Unified Dashboard Renderer]
    G -->|Composite Monitor Frame| H[OpenCV Display Window]
```

---

## 2. Module Breakdown & Responsibilities

| Module | File | Primary Responsibility |
|---|---|---|
| **Configuration** | `config.py` | Centralizes default thresholds (`EAR_THRESHOLD = 0.21`, `MAR_THRESHOLD = 0.65`, `HEAD_TILT_THRESHOLD = 15.0°`), timing parameters, dashboard dimensions, audio paths, and color tokens. |
| **Camera Capture** | `camera.py` | Manages OpenCV `VideoCapture` streams, handles hardware connection errors gracefully with custom `CameraError`, and supports context managers. |
| **Landmark Detection** | `detector.py` | Interfaces with MediaPipe's high-performance `FaceLandmarker` task, automatically provisioned and accelerated via CPU XNNPACK delegates. |
| **Landmark Extraction** | `landmarks.py` | Maps canonical landmark indices for eyes, mouth, eyebrows, nose, lips, jawline, and calculates face bounding boxes. |
| **EAR & MAR Math** | `ear.py` | Implements Euclidean Eye Aspect Ratio and Mouth Aspect Ratio formulas with zero-division safeguards, plus composite Drowsiness Scoring (0/3 to 3/3). |
| **Head Pose & Tilt** | `head_pose.py` | Computes 3D head orientation (Pitch, Yaw, Roll) and overall tilt angle using `cv2.solvePnP` with canonical 3D facial models. |
| **Dashboard Renderer** | `ui_dashboard.py` | Composites the 1024x682 monitoring dashboard: header bar, live camera feed with face bounding box & mesh, status panel with score & icons, Working Principle sidebar, and 5-state reference cards. |
| **Alarm System** | `alarm.py` | Non-blocking audio alerting via `pygame.mixer` with automatic waveform synthesizer fallback and cooldown protection (`ALARM_COOLDOWN_SECONDS = 3.0s`). |
| **Application State** | `app.py` | Orchestrates the video loop, multi-modal state machine, temporal duration counters, alarm triggers, and session logging. |

---

## 3. Drowsiness State Machine & Scoring

### Multi-Factor Scoring (0/3 to 3/3):
1. **Eyes Closed**: EAR $< 0.21$ (+1 point)
2. **Yawning**: MAR $> 0.65$ (+1 point)
3. **Head Nodding / Tilt**: Head Tilt $\ge 15.0^\circ$ (+1 point)

### Alarm Triggers:
The system transitions to `DROWSY` and sounds the alarm when any of the following conditions occur:
- Sustained Eye Closure: Duration $\ge 2.0\text{s}$
- Sustained Yawn: Duration $\ge 1.5\text{s}$
- Sustained Head Nod/Tilt: Duration $\ge 1.5\text{s}$
- Combined High Risk: Drowsiness Score $\ge 2/3$

---

## 4. Mathematical Formulations

### Eye Aspect Ratio (EAR)
$$\text{EAR} = \frac{\|p_2 - p_6\|_2 + \|p_3 - p_5\|_2}{2.0 \cdot \|p_1 - p_4\|_2}$$

### Mouth Aspect Ratio (MAR)
$$\text{MAR} = \frac{\|p_3 - p_5\|_2 + \|p_4 - p_6\|_2 + \|p_7 - p_8\|_2}{3.0 \cdot \|p_1 - p_2\|_2}$$

### 3D Head Pose & Tilt
Using canonical 3D anthropometric face model coordinates and camera perspective projection:
$$\begin{bmatrix} u \\ v \\ 1 \end{bmatrix} = \mathbf{K} \cdot [\mathbf{R} \mid \mathbf{t}] \begin{bmatrix} X \\ Y \\ Z \\ 1 \end{bmatrix}$$
From rotation matrix $\mathbf{R}$, Euler angles $(\theta_{\text{pitch}}, \theta_{\text{yaw}}, \theta_{\text{roll}})$ are extracted, yielding total tilt:
$$\text{Tilt} = \sqrt{\theta_{\text{pitch}}^2 + \theta_{\text{roll}}^2}$$
