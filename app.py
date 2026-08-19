"""
Driver Drowsiness Detection System - Main Application.

Monitors driver eye aspect ratio (EAR) via webcam, detects sustained eye closure,
issues non-blocking audible and visual alerts, and displays a real-time HUD.
"""

import argparse
import datetime
import sys
import time
from typing import Any, Optional, Tuple
import cv2
import numpy as np

from alarm import AlarmSystem
from camera import Camera, CameraError
from config import AppConfig, DEFAULT_CONFIG
from detector import FaceLandmarkDetector
from ear import calculate_combined_ear
from landmarks import (
    LEFT_EYE_FULL_CONTOUR,
    RIGHT_EYE_FULL_CONTOUR,
    extract_eye_landmarks,
    extract_landmarks_points,
)


class DrowsinessDetectorApp:
    """
    Main application state machine and visualization pipeline.
    """

    def __init__(self, config: AppConfig, show_mesh: bool = False):
        self.config = config
        self.show_mesh = show_mesh

        # State tracking variables
        self.closed_start_time: Optional[float] = None
        self.current_state: str = "ALERT"  # States: ALERT, EYES_CLOSED, DROWSY, NO_FACE
        self.drowsy_events_count: int = 0
        self.total_frames_processed: int = 0
        self.session_start_time: float = time.time()

        # Performance monitoring
        self.fps: float = 0.0
        self.frame_times: list = []

        # System components
        self.detector = FaceLandmarkDetector(
            model_path=self.config.MODEL_PATH,
            min_face_detection_confidence=self.config.MIN_FACE_DETECTION_CONFIDENCE,
            min_face_presence_confidence=self.config.MIN_FACE_PRESENCE_CONFIDENCE,
        )
        self.alarm = AlarmSystem(
            sound_path=str(self.config.SOUND_DIR / self.config.SOUND_FILE),
            cooldown_seconds=self.config.ALARM_COOLDOWN_SECONDS,
        )

        # Initialize session logger
        self._init_logger()

    def _init_logger(self) -> None:
        """Initializes the session log file with header."""
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with open(self.config.LOG_FILE, "a", encoding="utf-8") as f:
            f.write(f"\n{'='*60}\n")
            f.write(f"--- Drowsiness Detection Session Started at {timestamp} ---\n")
            f.write(f"EAR Threshold: {self.config.EAR_THRESHOLD:.2f} | Time Window: {self.config.CONSECUTIVE_TIME_WINDOW:.2f}s\n")
            f.write(f"{'='*60}\n")

    def log_event(self, ear: float, duration: float) -> None:
        """Logs a detected drowsy event to the session log file."""
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        log_line = f"[{timestamp}] ALERT: Drowsiness Detected! EAR: {ear:.3f}, Closed Duration: {duration:.2f}s\n"
        with open(self.config.LOG_FILE, "a", encoding="utf-8") as f:
            f.write(log_line)

    def log_session_summary(self) -> None:
        """Logs the final session summary on exit."""
        elapsed_sec = max(0.1, time.time() - self.session_start_time)
        avg_fps = self.total_frames_processed / elapsed_sec
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        summary = (
            f"\n{'='*60}\n"
            f"--- Session Summary Ended at {timestamp} ---\n"
            f"Total Frames Processed: {self.total_frames_processed}\n"
            f"Total Elapsed Time:     {elapsed_sec:.2f} seconds ({elapsed_sec/60:.2f} min)\n"
            f"Average Frame Rate:     {avg_fps:.1f} FPS\n"
            f"Total Drowsy Events:    {self.drowsy_events_count}\n"
            f"{'='*60}\n"
        )
        print(summary)
        with open(self.config.LOG_FILE, "a", encoding="utf-8") as f:
            f.write(summary)

    def update_fps(self) -> None:
        """Calculates moving average FPS."""
        now = time.time()
        self.frame_times.append(now)
        # Keep frame times within the last 1.0 second
        self.frame_times = [t for t in self.frame_times if now - t <= 1.0]
        self.fps = float(len(self.frame_times))

    def process_frame(self, frame: np.ndarray) -> np.ndarray:
        """
        Executes face landmark extraction, EAR calculation, state machine transition,
        and HUD rendering on the input frame.
        """
        self.total_frames_processed += 1
        self.update_fps()
        current_time = time.time()
        height, width = frame.shape[:2]

        # 1. Detect facial landmarks
        landmarks = self.detector.detect(frame)

        avg_ear = 0.0
        closure_duration = 0.0

        if landmarks is None:
            # No face detected
            self.current_state = "NO_FACE"
            self.closed_start_time = None
        else:
            # 2. Extract Eye Landmarks and calculate EAR
            left_eye_pts, right_eye_pts = extract_eye_landmarks(landmarks, width, height)
            _, _, avg_ear = calculate_combined_ear(left_eye_pts, right_eye_pts)

            # 3. Draw eye contours
            self._draw_eye_contours(frame, landmarks, width, height)

            # 4. State Machine Evaluation
            if avg_ear < self.config.EAR_THRESHOLD:
                if self.closed_start_time is None:
                    self.closed_start_time = current_time

                closure_duration = current_time - self.closed_start_time

                if closure_duration >= self.config.CONSECUTIVE_TIME_WINDOW:
                    self.current_state = "DROWSY"
                    # Trigger alarm (non-blocking, cooldown managed)
                    triggered = self.alarm.trigger()
                    if triggered:
                        self.drowsy_events_count += 1
                        self.log_event(avg_ear, closure_duration)
                else:
                    self.current_state = "EYES_CLOSED"
            else:
                self.current_state = "ALERT"
                self.closed_start_time = None

        # 5. Render HUD and visual cues
        annotated_frame = self._render_hud(
            frame, avg_ear, closure_duration, width, height
        )

        return annotated_frame

    def _draw_eye_contours(self, frame: np.ndarray, landmarks: Any, width: int, height: int) -> None:
        """Draws glowing contours around both eyes."""
        left_contour = extract_landmarks_points(landmarks, LEFT_EYE_FULL_CONTOUR, width, height).astype(np.int32)
        right_contour = extract_landmarks_points(landmarks, RIGHT_EYE_FULL_CONTOUR, width, height).astype(np.int32)

        contour_color = self.config.COLOR_ALERT if self.current_state == "DROWSY" else self.config.COLOR_EYE_CONTOUR
        cv2.polylines(frame, [left_contour], isClosed=True, color=contour_color, thickness=1, lineType=cv2.LINE_AA)
        cv2.polylines(frame, [right_contour], isClosed=True, color=contour_color, thickness=1, lineType=cv2.LINE_AA)

        # Draw full face mesh points if enabled
        if self.show_mesh and landmarks:
            for idx in range(0, len(landmarks), 4):  # Subsample for smooth rendering
                lm = landmarks[idx]
                px = int(lm.x * width)
                py = int(lm.y * height)
                cv2.circle(frame, (px, py), 1, (120, 120, 120), -1)

    def _render_hud(
        self,
        frame: np.ndarray,
        ear: float,
        closure_duration: float,
        width: int,
        height: int,
    ) -> np.ndarray:
        """Renders the top and bottom telemetry overlay and alert banners."""
        overlay = frame.copy()

        # Top HUD Bar (Semi-transparent Dark Slate)
        cv2.rectangle(overlay, (0, 0), (width, self.config.HUD_TOP_HEIGHT), self.config.COLOR_BG, -1)
        # Bottom HUD Bar
        cv2.rectangle(overlay, (0, height - self.config.HUD_BOTTOM_HEIGHT), (width, height), self.config.COLOR_BG, -1)

        # Blend HUD rectangles for sleek glassmorphism effect
        alpha = 0.72
        frame = cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0)

        # Status badge color determination
        if self.current_state == "DROWSY":
            status_color = self.config.COLOR_ALERT
            status_text = "DROWSY (CRITICAL)"
        elif self.current_state == "EYES_CLOSED":
            status_color = self.config.COLOR_WARNING
            status_text = "EYES CLOSED (BLINKING)"
        elif self.current_state == "NO_FACE":
            status_color = self.config.COLOR_WARNING
            status_text = "NO FACE DETECTED"
        else:
            status_color = self.config.COLOR_SAFE
            status_text = "DRIVER ALERT"

        # Top Bar Texts
        # Title
        cv2.putText(
            frame, "AI DRIVER MONITOR", (15, 25),
            cv2.FONT_HERSHEY_DUPLEX, 0.65, self.config.COLOR_TEXT, 1, cv2.LINE_AA
        )

        # Driver Status Indicator
        cv2.putText(
            frame, f"STATUS: {status_text}", (15, 55),
            cv2.FONT_HERSHEY_DUPLEX, 0.60, status_color, 2, cv2.LINE_AA
        )

        # EAR & Threshold Metrics (Top Right)
        ear_text = f"EAR: {ear:.3f} (Thresh: {self.config.EAR_THRESHOLD:.2f})" if self.current_state != "NO_FACE" else "EAR: N/A"
        cv2.putText(
            frame, ear_text, (width - 290, 25),
            cv2.FONT_HERSHEY_DUPLEX, 0.52, self.config.COLOR_TEXT, 1, cv2.LINE_AA
        )

        # FPS & Alarm Events Counter
        fps_text = f"FPS: {self.fps:.1f} | Events: {self.drowsy_events_count}"
        cv2.putText(
            frame, fps_text, (width - 290, 55),
            cv2.FONT_HERSHEY_DUPLEX, 0.52, self.config.COLOR_TEXT_DIM, 1, cv2.LINE_AA
        )

        # Closure Progress Bar (Bottom HUD)
        progress_ratio = min(1.0, closure_duration / self.config.CONSECUTIVE_TIME_WINDOW) if self.config.CONSECUTIVE_TIME_WINDOW > 0 else 0.0
        bar_x1, bar_y1 = 15, height - 32
        bar_width = width - 230
        bar_x2, bar_y2 = bar_x1 + bar_width, height - 18

        # Bar background
        cv2.rectangle(frame, (bar_x1, bar_y1), (bar_x2, bar_y2), self.config.COLOR_BAR_BG, -1)

        # Filled progress
        fill_x2 = bar_x1 + int(bar_width * progress_ratio)
        bar_fill_color = self.config.COLOR_ALERT if progress_ratio >= 1.0 else (self.config.COLOR_WARNING if progress_ratio > 0.4 else self.config.COLOR_SAFE)
        if fill_x2 > bar_x1:
            cv2.rectangle(frame, (bar_x1, bar_y1), (fill_x2, bar_y2), bar_fill_color, -1)

        # Closure duration text
        duration_str = f"Closure: {closure_duration:.1f}s / {self.config.CONSECUTIVE_TIME_WINDOW:.1f}s"
        cv2.putText(
            frame, duration_str, (bar_x2 + 10, height - 20),
            cv2.FONT_HERSHEY_DUPLEX, 0.45, self.config.COLOR_TEXT, 1, cv2.LINE_AA
        )

        # Full-Screen Flashing Alert Banner when DROWSY
        if self.current_state == "DROWSY":
            # Pulsing effect based on current time
            pulse = int((time.time() * 5) % 2)
            if pulse == 0:
                banner_top = int(height * 0.40)
                banner_bottom = int(height * 0.60)
                # Draw red banner background
                banner_overlay = frame.copy()
                cv2.rectangle(banner_overlay, (0, banner_top), (width, banner_bottom), (0, 0, 200), -1)
                frame = cv2.addWeighted(banner_overlay, 0.85, frame, 0.15, 0)

                # Warning text
                warn_msg = "!!! DROWSINESS DETECTED - WAKE UP !!!"
                text_size = cv2.getTextSize(warn_msg, cv2.FONT_HERSHEY_DUPLEX, 0.75, 2)[0]
                text_x = (width - text_size[0]) // 2
                text_y = banner_top + (banner_bottom - banner_top + text_size[1]) // 2
                cv2.putText(
                    frame, warn_msg, (text_x, text_y),
                    cv2.FONT_HERSHEY_DUPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA
                )

        return frame

    def run(self) -> None:
        """Main camera acquisition and visualization loop."""
        print("[App] Starting Drowsiness Detection System...")
        print("[App] Controls: Press 'q' or 'ESC' to quit | 'm' to toggle face mesh")

        try:
            with Camera(
                camera_index=self.config.CAMERA_INDEX,
                width=self.config.FRAME_WIDTH,
                height=self.config.FRAME_HEIGHT,
                fps=self.config.TARGET_FPS,
            ) as camera:
                window_name = "Driver Drowsiness Detection - Real-Time Monitor"
                cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
                cv2.resizeWindow(window_name, self.config.FRAME_WIDTH, self.config.FRAME_HEIGHT)

                while True:
                    ret, frame = camera.read()
                    if not ret or frame is None:
                        print("[App] Warning: Lost video feed or frame capture failed. Retrying...")
                        time.sleep(0.05)
                        continue

                    # Mirror frame horizontally for natural webcam driver view
                    frame = cv2.flip(frame, 1)

                    # Process frame
                    annotated_frame = self.process_frame(frame)

                    # Display frame
                    cv2.imshow(window_name, annotated_frame)

                    # Handle user keyboard shortcuts
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27):  # 'q' or ESC
                        print("[App] Quit signal received from user.")
                        break
                    elif key == ord("m"):  # Toggle full face mesh
                        self.show_mesh = not self.show_mesh
                        print(f"[App] Mesh visualization toggled: {self.show_mesh}")

                cv2.destroyAllWindows()

        except CameraError as cam_err:
            print(f"\n[App Error] Camera Error: {cam_err}\n")
            sys.exit(1)
        except KeyboardInterrupt:
            print("\n[App] Stopped by user (KeyboardInterrupt).")
        finally:
            self.detector.close()
            self.alarm.stop()
            self.log_session_summary()


def parse_arguments() -> argparse.Namespace:
    """Parses command-line configuration arguments."""
    parser = argparse.ArgumentParser(
        description="Real-Time Driver Drowsiness Detection System Using MediaPipe and OpenCV"
    )
    parser.add_argument(
        "--camera", type=int, default=DEFAULT_CONFIG.CAMERA_INDEX,
        help=f"Webcam device index (default: {DEFAULT_CONFIG.CAMERA_INDEX})"
    )
    parser.add_argument(
        "--ear-threshold", type=float, default=DEFAULT_CONFIG.EAR_THRESHOLD,
        help=f"Eye Aspect Ratio (EAR) closure threshold (default: {DEFAULT_CONFIG.EAR_THRESHOLD})"
    )
    parser.add_argument(
        "--time-window", type=float, default=DEFAULT_CONFIG.CONSECUTIVE_TIME_WINDOW,
        help=f"Continuous eye closure time in seconds before alarm triggers (default: {DEFAULT_CONFIG.CONSECUTIVE_TIME_WINDOW}s)"
    )
    parser.add_argument(
        "--cooldown", type=float, default=DEFAULT_CONFIG.ALARM_COOLDOWN_SECONDS,
        help=f"Minimum seconds between repeated alarm audio triggers (default: {DEFAULT_CONFIG.ALARM_COOLDOWN_SECONDS}s)"
    )
    parser.add_argument(
        "--width", type=int, default=DEFAULT_CONFIG.FRAME_WIDTH,
        help=f"Camera frame width (default: {DEFAULT_CONFIG.FRAME_WIDTH})"
    )
    parser.add_argument(
        "--height", type=int, default=DEFAULT_CONFIG.FRAME_HEIGHT,
        help=f"Camera frame height (default: {DEFAULT_CONFIG.FRAME_HEIGHT})"
    )
    parser.add_argument(
        "--show-mesh", action="store_true", default=False,
        help="Enable full face mesh landmark overlay"
    )
    parser.add_argument(
        "--log-file", type=str, default=DEFAULT_CONFIG.LOG_FILE,
        help=f"Path to session log file (default: {DEFAULT_CONFIG.LOG_FILE})"
    )
    return parser.parse_args()


def main() -> None:
    """Entry point for CLI execution."""
    args = parse_arguments()
    config = AppConfig(
        CAMERA_INDEX=args.camera,
        EAR_THRESHOLD=args.ear_threshold,
        CONSECUTIVE_TIME_WINDOW=args.time_window,
        ALARM_COOLDOWN_SECONDS=args.cooldown,
        FRAME_WIDTH=args.width,
        FRAME_HEIGHT=args.height,
        LOG_FILE=args.log_file,
    )

    app = DrowsinessDetectorApp(config=config, show_mesh=args.show_mesh)
    app.run()


if __name__ == "__main__":
    main()
