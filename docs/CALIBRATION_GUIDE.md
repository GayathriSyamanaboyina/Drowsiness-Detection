# Calibration Guide: Driver Drowsiness Detection

This guide describes how to calibrate the Eye Aspect Ratio (EAR) threshold and closure time window for optimal performance across different users, lighting conditions, and camera angles.

---

## 1. Understanding the Metrics

- **Eye Aspect Ratio (EAR)**: A scalar metric representing eye openness.
  - **Open Eye**: Typically $0.28 - 0.38$
  - **Narrow / Squinting Eye**: $0.22 - 0.25$
  - **Closed Eye**: $0.05 - 0.18$
- **Closure Time Window**: The continuous duration (in seconds) the eyes must remain closed before the system flags the driver as drowsy.
  - **Normal Blink**: $0.15 - 0.40$ seconds
  - **Micro-sleep / Drowsy Closure**: $\ge 1.5 - 2.0$ seconds

---

## 2. Step-by-Step Calibration Procedure

### Step 1: Run the App in Monitoring Mode
Launch the application with live telemetry visible:
```powershell
python app.py
```

### Step 2: Observe Open-Eye Baseline
1. Look directly at the webcam with eyes normally open.
2. Note the average EAR value displayed in the top-right corner of the HUD (e.g. `EAR: 0.315`).

### Step 3: Observe Closed-Eye Baseline
1. Close your eyes naturally for 2–3 seconds.
2. Check the lowest EAR value reached (typically `EAR: 0.120 - 0.160`).

### Step 4: Determine the Optimal EAR Threshold
Calculate the midpoint threshold:
$$\text{Threshold} = \frac{\text{EAR}_{\text{closed}} + \text{EAR}_{\text{open}}}{2}$$
*Example: If Open is $0.32$ and Closed is $0.14$, a threshold of $0.21 - 0.23$ is ideal.*

### Step 5: Test and Adjust via CLI
Run the application with your custom threshold:
```powershell
python app.py --ear-threshold 0.23 --time-window 2.0
```

---

## 3. Recommended Settings by Scenario

| Scenario | Recommended `--ear-threshold` | Recommended `--time-window` | Tips |
|---|---|---|---|
| **Standard Daytime Driving** | `0.21` (default) | `2.0`s (default) | Standard baseline settings. |
| **Users with Deep-Set or Narrow Eyes** | `0.18 - 0.19` | `2.0`s | Lower threshold prevents false positives during normal blinking. |
| **Eyeglasses with Strong Frames** | `0.20 - 0.22` | `2.2`s | Position camera slightly to reduce glass glare/reflections. |
| **High-Risk / Fatigue-Prone Highway** | `0.22` | `1.5`s | Shorter time window alerts driver faster during micro-sleeps. |

---

## 4. Best Practices for Camera Placement

- **Position**: Mount camera at or near eye-level (e.g. top of dashboard or laptop display).
- **Lighting**: Avoid strong backlight (e.g. bright window directly behind the driver's head). Ensure even, forward illumination.
- **Distance**: Maintain a comfortable distance of 40–80 cm from the camera.
