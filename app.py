"""
Driver Drowsiness Detection System - Main Application.

Monitors driver alertness in real time using MediaPipe Face Landmarker and OpenCV.
Tracks Eye Aspect Ratio (EAR), Mouth Aspect Ratio (MAR), and 3D Head Tilt / Pose,
evaluates a multi-factor drowsiness score (0/3 to 3/3), triggers non-blocking audio/visual
alarms, and displays a unified dashboard interface.
"""

import argparse
import datetime
import sys
import time
from typing import Any, Dict, Optional, Tuple
import cv2
import numpy as np

from alarm import AlarmSystem
from camera import Camera, CameraError
from config import AppConfig, DEFAULT_CONFIG
from detector import FaceLandmarkDetector
from ear import calculate_combined_ear, calculate_mar, evaluate_drowsiness_score
from head_pose import HeadPoseEstimator
from landmarks import (
    LEFT_EYE_FULL_CONTOUR,
    RIGHT_EYE_FULL_CONTOUR,
    extract_eye_landmarks,
    extract_mouth_landmarks,
)
from ui_dashboard import DashboardRenderer


class DrowsinessDetectorApp:
    """
    Main application state machine, multi-modal metric processor,
    and dashboard visualization pipeline.
    """

    def __init__(self, config: AppConfig, show_mesh: bool = True):
        self.config = config
        self.show_mesh = show_mesh

        # State and temporal tracking variables
        self.closed_start_time: Optional[float] = None
        self.yawn_start_time: Optional[float] = None
        self.tilt_start_time: Optional[float] = None

        self.closure_duration: float = 0.0
        self.yawn_duration: float = 0.0
        self.tilt_duration: float = 0.0

        self.current_state: str = "ALERT"  # States: ALERT, EYES_CLOSED, YAWNING, HEAD_TILT, DROWSY, NO_FACE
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
        self.head_pose_estimator = HeadPoseEstimator(
            tilt_threshold_degrees=self.config.HEAD_TILT_THRESHOLD
        )
        self.dashboard_renderer = DashboardRenderer(config=self.config)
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
            f.write(
                f"EAR Thresh: {self.config.EAR_THRESHOLD:.2f} ({self.config.CONSECUTIVE_TIME_WINDOW:.1f}s) | "
                f"MAR Thresh: {self.config.MAR_THRESHOLD:.2f} ({self.config.YAWN_CONSECUTIVE_TIME_WINDOW:.1f}s) | "
                f"Tilt Thresh: {self.config.HEAD_TILT_THRESHOLD:.1f} deg ({self.config.HEAD_TILT_CONSECUTIVE_TIME_WINDOW:.1f}s)\n"
            )
            f.write(f"{'='*60}\n")

    def log_event(self, reason: str, ear: float, mar: float, tilt: float, score: int) -> None:
        """Logs a detected drowsy event to the session log file."""
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        log_line = (
            f"[{timestamp}] ALERT: Drowsiness Detected! Trigger: {reason} | "
            f"EAR: {ear:.3f}, MAR: {mar:.3f}, Head Tilt: {tilt:.1f} deg, Score: {score}/3\n"
        )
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
        Executes multi-modal feature extraction (EAR, MAR, Head Pose),
        drowsiness scoring, temporal state machine transition, and
        full dashboard compositing.
        """
        self.total_frames_processed += 1
        self.update_fps()
        current_time = time.time()
        height, width = frame.shape[:2]

        # 1. Detect facial landmarks
        landmarks = self.detector.detect(frame)

        avg_ear = 0.0
        mar = 0.0
        head_pose = {"pitch": 0.0, "yaw": 0.0, "roll": 0.0, "tilt": 0.0, "is_tilted": False}
        score = 0
        breakdown = {"eyes_closed": False, "yawning": False, "head_tilted": False}

        if landmarks is None:
            self.current_state = "NO_FACE"
            self.closed_start_time = None
            self.yawn_start_time = None
            self.tilt_start_time = None
            self.closure_duration = 0.0
            self.yawn_duration = 0.0
            self.tilt_duration = 0.0
        else:
            # 2. Extract Eye Landmarks and calculate EAR
            left_eye_pts, right_eye_pts = extract_eye_landmarks(landmarks, width, height)
            _, _, avg_ear = calculate_combined_ear(left_eye_pts, right_eye_pts)

            # 3. Extract Mouth Landmarks and calculate MAR
            mouth_pts = extract_mouth_landmarks(landmarks, width, height)
            mar = calculate_mar(mouth_pts)

            # 4. Compute 3D Head Pose and Head Tilt Angle
            head_pose = self.head_pose_estimator.estimate_pose(landmarks, width, height)

            # 5. Compute Composite Drowsiness Risk Score (0/3 to 3/3)
            score, breakdown = evaluate_drowsiness_score(
                ear=avg_ear,
                mar=mar,
                head_tilt=head_pose.get("tilt", 0.0),
                ear_threshold=self.config.EAR_THRESHOLD,
                mar_threshold=self.config.MAR_THRESHOLD,
                head_tilt_threshold=self.config.HEAD_TILT_THRESHOLD,
            )

            # 6. Temporal Duration Tracking
            # Eye closure duration
            if breakdown["eyes_closed"]:
                if self.closed_start_time is None:
                    self.closed_start_time = current_time
                self.closure_duration = current_time - self.closed_start_time
            else:
                self.closed_start_time = None
                self.closure_duration = 0.0

            # Yawn duration
            if breakdown["yawning"]:
                if self.yawn_start_time is None:
                    self.yawn_start_time = current_time
                self.yawn_duration = current_time - self.yawn_start_time
            else:
                self.yawn_start_time = None
                self.yawn_duration = 0.0

            # Head tilt duration
            if breakdown["head_tilted"]:
                if self.tilt_start_time is None:
                    self.tilt_start_time = current_time
                self.tilt_duration = current_time - self.tilt_start_time
            else:
                self.tilt_start_time = None
                self.tilt_duration = 0.0

            # 7. Multi-Modal State Machine Evaluation
            is_drowsy_trigger = (
                self.closure_duration >= self.config.CONSECUTIVE_TIME_WINDOW
                or self.yawn_duration >= self.config.YAWN_CONSECUTIVE_TIME_WINDOW
                or self.tilt_duration >= self.config.HEAD_TILT_CONSECUTIVE_TIME_WINDOW
                or score >= 2
            )

            if is_drowsy_trigger:
                self.current_state = "DROWSY"
                reason_parts = []
                if self.closure_duration >= self.config.CONSECUTIVE_TIME_WINDOW:
                    reason_parts.append(f"Eye Closure ({self.closure_duration:.1f}s)")
                if self.yawn_duration >= self.config.YAWN_CONSECUTIVE_TIME_WINDOW:
                    reason_parts.append(f"Yawn ({self.yawn_duration:.1f}s)")
                if self.tilt_duration >= self.config.HEAD_TILT_CONSECUTIVE_TIME_WINDOW:
                    reason_parts.append(f"Head Tilt ({self.tilt_duration:.1f}s)")
                if score >= 2:
                    reason_parts.append(f"High Risk Score ({score}/3)")
                reason_str = ", ".join(reason_parts) if reason_parts else "Drowsy Trigger"

                triggered = self.alarm.trigger()
                if triggered:
                    self.drowsy_events_count += 1
                    self.log_event(reason_str, avg_ear, mar, head_pose.get("tilt", 0.0), score)

            elif breakdown["eyes_closed"]:
                self.current_state = "EYES_CLOSED"
            elif breakdown["yawning"]:
                self.current_state = "YAWNING"
            elif breakdown["head_tilted"]:
                self.current_state = "HEAD_TILT"
            else:
                self.current_state = "ALERT"

        # 8. Render Complete High-Resolution Monitoring Dashboard
        dashboard = self.dashboard_renderer.render(
            frame=frame,
            landmarks=landmarks,
            ear=avg_ear,
            mar=mar,
            head_pose=head_pose,
            fps=self.fps,
            score=score,
            breakdown=breakdown,
            current_state=self.current_state,
            closure_duration=self.closure_duration,
            yawn_duration=self.yawn_duration,
            tilt_duration=self.tilt_duration,
            show_mesh=self.show_mesh,
        )

        return dashboard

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
                cv2.resizeWindow(window_name, self.config.DASHBOARD_WIDTH, self.config.DASHBOARD_HEIGHT)

                while True:
                    ret, frame = camera.read()
                    if not ret or frame is None:
                        print("[App] Warning: Lost video feed or frame capture failed. Retrying...")
                        time.sleep(0.05)
                        continue

                    # Mirror frame horizontally for natural webcam driver view
                    frame = cv2.flip(frame, 1)

                    # Process frame and composite dashboard
                    dashboard = self.process_frame(frame)

                    # Display composite dashboard
                    cv2.imshow(window_name, dashboard)

                    # Handle user keyboard shortcuts
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27):  # 'q' or ESC
                        print("[App] Quit signal received from user.")
                        break
                    elif key == ord("m"):  # Toggle face mesh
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
        description="Real-Time Driver Drowsiness Detection System with MediaPipe and OpenCV"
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
        "--mar-threshold", type=float, default=DEFAULT_CONFIG.MAR_THRESHOLD,
        help=f"Mouth Aspect Ratio (MAR) yawn threshold (default: {DEFAULT_CONFIG.MAR_THRESHOLD})"
    )
    parser.add_argument(
        "--head-tilt-threshold", type=float, default=DEFAULT_CONFIG.HEAD_TILT_THRESHOLD,
        help=f"Head tilt angle threshold in degrees (default: {DEFAULT_CONFIG.HEAD_TILT_THRESHOLD} deg)"
    )
    parser.add_argument(
        "--time-window", type=float, default=DEFAULT_CONFIG.CONSECUTIVE_TIME_WINDOW,
        help=f"Continuous eye closure time in seconds before alarm triggers (default: {DEFAULT_CONFIG.CONSECUTIVE_TIME_WINDOW}s)"
    )
    parser.add_argument(
        "--yawn-window", type=float, default=DEFAULT_CONFIG.YAWN_CONSECUTIVE_TIME_WINDOW,
        help=f"Continuous yawn time in seconds before alarm triggers (default: {DEFAULT_CONFIG.YAWN_CONSECUTIVE_TIME_WINDOW}s)"
    )
    parser.add_argument(
        "--tilt-window", type=float, default=DEFAULT_CONFIG.HEAD_TILT_CONSECUTIVE_TIME_WINDOW,
        help=f"Continuous tilt time in seconds before alarm triggers (default: {DEFAULT_CONFIG.HEAD_TILT_CONSECUTIVE_TIME_WINDOW}s)"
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
        "--show-mesh", action="store_true", default=True,
        help="Enable facial mesh landmark overlay (default: True)"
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
        MAR_THRESHOLD=args.mar_threshold,
        HEAD_TILT_THRESHOLD=args.head_tilt_threshold,
        CONSECUTIVE_TIME_WINDOW=args.time_window,
        YAWN_CONSECUTIVE_TIME_WINDOW=args.yawn_window,
        HEAD_TILT_CONSECUTIVE_TIME_WINDOW=args.tilt_window,
        ALARM_COOLDOWN_SECONDS=args.cooldown,
        FRAME_WIDTH=args.width,
        FRAME_HEIGHT=args.height,
        LOG_FILE=args.log_file,
    )

    app = DrowsinessDetectorApp(config=config, show_mesh=args.show_mesh)
    app.run()


if __name__ == "__main__":
    main()
