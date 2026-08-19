# How the Drowsiness Detection System Works

A simple, high-level explanation of the real-time AI pipeline used to monitor driver alertness and prevent fatigue-related accidents.

---

## 1. High-Level Pipeline

```
[ Webcam Feed ]
       │
       ▼
[ 1. Face & Landmark Detection ] (MediaPipe Face Mesh)
       │
       ▼
[ 2. Eye Aspect Ratio (EAR) Calculation ] (Euclidean Math)
       │
       ▼
[ 3. Continuous Closure Timer ] (Blink vs. Drowsiness)
       │
       ▼
[ 4. Audible & Visual Alert ] (Pygame + OpenCV HUD)
```

---

## 2. The 4 Key Steps

### Step 1: Tracking the Face and Eyes
- The webcam captures frames at ~30 frames per second.
- **MediaPipe Face Mesh** detects the driver's face and places **468+ 3D landmark points** on facial contours in real time.
- The system isolates **6 landmark points per eye**:
  - 2 points at the inner/outer corners ($p_1, p_4$)
  - 4 points on the upper and lower eyelids ($p_2, p_3, p_5, p_6$)

```
       p2        p3          <-- Upper Eyelid
     •──────────────•
  p1 •              • p4     <-- Eye Corners (Width)
     •──────────────•
       p6        p5          <-- Lower Eyelid
```

---

### Step 2: Measuring Eye Openness (EAR Formula)
The system calculates the **Eye Aspect Ratio (EAR)** using the standard Soukupová & Čech formula:

$$\text{EAR} = \frac{\|p_2 - p_6\| + \|p_3 - p_5\|}{2.0 \times \|p_1 - p_4\|}$$

- **Open Eye**: Vertical eyelid distance is large $\rightarrow$ **$\text{EAR} \approx 0.28 - 0.35$**
- **Closed Eye**: Vertical eyelid distance drops to near zero $\rightarrow$ **$\text{EAR} < 0.21$**

---

### Step 3: Differentiating Blinks from Drowsiness
To avoid false alarms when the driver is just blinking normally, a continuous closure timer is used:

| Scenario | Eye State Duration | System Reaction |
|---|---|---|
| **Normal Blink** | $0.15 - 0.40$ seconds | Timer resets when eyes open. **No alarm triggered.** |
| **Drowsy / Micro-Sleep** | $\ge 2.0$ seconds continuously | Threshold exceeded. **Alarm triggers.** |

If the face is momentarily lost or the driver looks away, the timer resets automatically to prevent false triggers.

---

### Step 4: Alerting the Driver
When the **DROWSY** state is triggered:
1. **Audible Siren**: A loud, pulsed alert sound plays through the speakers in the background (non-blocking).
2. **Visual Flashing Banner**: A prominent red `!!! DROWSINESS DETECTED - WAKE UP !!!` warning flashes across the center of the screen.
3. **Immediate Recovery**: As soon as the driver opens their eyes ($\text{EAR} \ge 0.21$), the system immediately returns to the **ALERT** state and silences the warning.
