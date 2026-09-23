"""
Clean Professional Dashboard Renderer for Driver Drowsiness Detection System.

Renders a distraction-free, professional computer-vision HUD directly over the video stream:
- Full-frame high-resolution camera feed with minimal, purposeful overlays
- Clean top status bar with dynamic driver state pill and session timer
- Compact top-right telemetry card (EAR, MAR, Head Tilt, and FPS)
- Subtle face bounding box with precision corner brackets
- High-impact emergency alert banner when drowsiness is detected
- Minimal bottom footer with event count and controls
"""

from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from config import AppConfig, DEFAULT_CONFIG
from landmarks import (
    LEFT_EYE_FULL_CONTOUR,
    RIGHT_EYE_FULL_CONTOUR,
    LIPS_OUTLINE_INDICES,
    extract_face_bbox,
    extract_landmarks_points,
)


class DashboardRenderer:
    """
    Renders a clean, developer-grade HUD overlay with anti-aliased typography.
    """

    def __init__(self, config: Optional[AppConfig] = None):
        self.config = config or DEFAULT_CONFIG
        self.width = self.config.DASHBOARD_WIDTH
        self.height = self.config.DASHBOARD_HEIGHT
        self.init_time = time.time()
        self._init_fonts()

    def _init_fonts(self) -> None:
        """Loads crisp anti-aliased TrueType fonts."""
        def load_font(name: str, size: int) -> ImageFont.ImageFont:
            win_path = Path(f"C:/Windows/Fonts/{name}")
            if win_path.exists():
                try:
                    return ImageFont.truetype(str(win_path), size)
                except Exception:
                    pass
            try:
                return ImageFont.truetype("arial.ttf", size)
            except Exception:
                return ImageFont.load_default()

        self.font_title = load_font("segoeuib.ttf", 14)
        self.font_bold = load_font("segoeuib.ttf", 13)
        self.font_regular = load_font("segoeui.ttf", 12)
        self.font_small = load_font("segoeui.ttf", 11)
        self.font_alert = load_font("segoeuib.ttf", 18)

    def render(
        self,
        frame: np.ndarray,
        landmarks: Any,
        ear: float,
        mar: float,
        head_pose: Dict[str, float],
        fps: float,
        score: int,
        breakdown: Dict[str, bool],
        current_state: str,
        closure_duration: float,
        yawn_duration: float,
        tilt_duration: float,
        show_mesh: bool = False,
    ) -> np.ndarray:
        """
        Renders the clean professional HUD on the video frame.
        """
        # 1. Resize input frame to target display dimensions
        canvas = cv2.resize(frame, (self.width, self.height), interpolation=cv2.INTER_LINEAR)

        # 2. Draw subtle face tracking overlays
        if landmarks is not None:
            self._draw_face_tracking(canvas, landmarks, current_state, show_mesh)

        # 3. Draw emergency warning overlay if drowsy
        if current_state == "DROWSY":
            self._draw_drowsy_alert_banner(canvas)

        # 4. Render anti-aliased HUD elements via PIL
        canvas_pil = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(canvas_pil)

        # Top Bar (Header + State Pill + Timer)
        self._render_top_bar(
            draw, current_state, closure_duration, yawn_duration, tilt_duration, head_pose.get("tilt", 0.0)
        )

        # Top-Right Telemetry Card
        self._render_telemetry_card(draw, ear, mar, head_pose.get("tilt", 0.0), fps, breakdown)

        # Bottom Footer Bar
        self._render_bottom_bar(draw)

        # Convert back to OpenCV BGR
        final_frame = cv2.cvtColor(np.array(canvas_pil), cv2.COLOR_RGB2BGR)
        return final_frame

    def _draw_face_tracking(
        self,
        canvas: np.ndarray,
        landmarks: Any,
        current_state: str,
        show_mesh: bool,
    ) -> None:
        """Draws subtle, clean tactical corner brackets and contours around face."""
        h, w = canvas.shape[:2]
        bbox = extract_face_bbox(landmarks, w, h)

        if bbox is not None:
            x1, y1, x2, y2 = bbox

            # Choose accent color: green for safe, amber for warning, red for drowsy
            if current_state == "DROWSY":
                color = (40, 40, 230)  # Red (BGR)
            elif current_state in ("EYES_CLOSED", "YAWNING", "HEAD_TILT"):
                color = (0, 165, 255)  # Amber
            else:
                color = (0, 210, 110)  # Muted emerald green

            # Clean corner brackets
            c = min(22, (x2 - x1) // 5, (y2 - y1) // 5)
            # Top-left
            cv2.line(canvas, (x1, y1), (x1 + c, y1), color, 2, cv2.LINE_AA)
            cv2.line(canvas, (x1, y1), (x1, y1 + c), color, 2, cv2.LINE_AA)
            # Top-right
            cv2.line(canvas, (x2, y1), (x2 - c, y1), color, 2, cv2.LINE_AA)
            cv2.line(canvas, (x2, y1), (x2, y1 + c), color, 2, cv2.LINE_AA)
            # Bottom-left
            cv2.line(canvas, (x1, y2), (x1 + c, y2), color, 2, cv2.LINE_AA)
            cv2.line(canvas, (x1, y2), (x1, y2 - c), color, 2, cv2.LINE_AA)
            # Bottom-right
            cv2.line(canvas, (x2, y2), (x2 - c, y2), color, 2, cv2.LINE_AA)
            cv2.line(canvas, (x2, y2), (x2, y2 - c), color, 2, cv2.LINE_AA)

        # Optional subtle facial contours
        if show_mesh:
            left_eye = extract_landmarks_points(landmarks, LEFT_EYE_FULL_CONTOUR, w, h).astype(np.int32)
            right_eye = extract_landmarks_points(landmarks, RIGHT_EYE_FULL_CONTOUR, w, h).astype(np.int32)
            lips = extract_landmarks_points(landmarks, LIPS_OUTLINE_INDICES, w, h).astype(np.int32)

            contour_col = (0, 200, 240) if current_state != "DROWSY" else (40, 40, 230)
            cv2.polylines(canvas, [left_eye], isClosed=True, color=contour_col, thickness=1, lineType=cv2.LINE_AA)
            cv2.polylines(canvas, [right_eye], isClosed=True, color=contour_col, thickness=1, lineType=cv2.LINE_AA)
            cv2.polylines(canvas, [lips], isClosed=True, color=contour_col, thickness=1, lineType=cv2.LINE_AA)

    def _draw_drowsy_alert_banner(self, canvas: np.ndarray) -> None:
        """Draws flashing red alert border and banner across the frame."""
        h, w = canvas.shape[:2]
        # Pulsing red border
        pulse = int((time.time() * 5) % 2)
        border_col = (30, 30, 220) if pulse == 0 else (10, 10, 160)
        cv2.rectangle(canvas, (0, 0), (w - 1, h - 1), border_col, 4)

        # Alert banner across lower third
        by1 = int(h * 0.76)
        by2 = int(h * 0.88)
        sub = canvas[by1:by2, :]
        red_bg = np.full(sub.shape, (20, 20, 180), dtype=np.uint8)
        canvas[by1:by2, :] = cv2.addWeighted(sub, 0.25, red_bg, 0.75, 0)
        cv2.line(canvas, (0, by1), (w, by1), (40, 40, 240), 2)
        cv2.line(canvas, (0, by2), (w, by2), (40, 40, 240), 2)

    def _render_top_bar(
        self,
        draw: ImageDraw.ImageDraw,
        current_state: str,
        closure_duration: float,
        yawn_duration: float,
        tilt_duration: float,
        head_tilt: float,
    ) -> None:
        """Renders minimal top header with state badge and elapsed session time."""
        # Top translucent bar
        draw.rectangle([0, 0, self.width, 46], fill=(12, 16, 22))
        draw.line([0, 46, self.width, 46], fill=(28, 36, 48), width=1)

        # Title
        draw.text((20, 14), "Driver Safety Monitor", font=self.font_title, fill=(240, 245, 255))

        # Dynamic Status Pill (Centered)
        if current_state == "DROWSY":
            pill_text = "DROWSINESS DETECTED"
            pill_fill = (55, 18, 22)
            pill_border = (220, 50, 60)
            dot_color = (255, 60, 70)
        elif current_state == "EYES_CLOSED":
            pill_text = f"Eyes Closed: {closure_duration:.1f}s / {self.config.CONSECUTIVE_TIME_WINDOW:.1f}s"
            pill_fill = (50, 36, 16)
            pill_border = (210, 140, 30)
            dot_color = (255, 175, 20)
        elif current_state == "YAWNING":
            pill_text = f"Yawning: {yawn_duration:.1f}s / {self.config.YAWN_CONSECUTIVE_TIME_WINDOW:.1f}s"
            pill_fill = (50, 32, 16)
            pill_border = (215, 120, 30)
            dot_color = (255, 150, 20)
        elif current_state == "HEAD_TILT":
            pill_text = f"Head Tilt: {head_tilt:.1f}° ({tilt_duration:.1f}s / {self.config.HEAD_TILT_CONSECUTIVE_TIME_WINDOW:.1f}s)"
            pill_fill = (45, 25, 45)
            pill_border = (180, 90, 200)
            dot_color = (210, 120, 240)
        elif current_state == "NO_FACE":
            pill_text = "No Face Detected"
            pill_fill = (30, 34, 42)
            pill_border = (70, 78, 92)
            dot_color = (150, 160, 175)
        else:
            pill_text = "Driver Alert"
            pill_fill = (16, 38, 26)
            pill_border = (36, 120, 65)
            dot_color = (0, 230, 120)

        # Measure text width for centering
        pill_w = max(180, int(len(pill_text) * 8.5) + 40)
        px1 = (self.width - pill_w) // 2
        px2 = px1 + pill_w
        py1, py2 = 8, 38

        draw.rounded_rectangle([px1, py1, px2, py2], radius=15, fill=pill_fill, outline=pill_border, width=1)
        draw.ellipse([px1 + 14, py1 + 11, px1 + 22, py1 + 19], fill=dot_color)
        draw.text((px1 + 28, py1 + 7), pill_text, font=self.font_bold, fill=dot_color)

        # Session Timer (Right)
        uptime = int(time.time() - self.init_time)
        hrs, rem = divmod(uptime, 3600)
        mins, secs = divmod(rem, 60)
        time_str = f"SESSION  {hrs:02d}:{mins:02d}:{secs:02d}"
        draw.text((self.width - 150, 16), time_str, font=self.font_small, fill=(130, 145, 165))

        # Urgent text inside alert banner if drowsy
        if current_state == "DROWSY":
            msg = "WAKE UP: DROWSINESS DETECTED - PULL OVER SAFELY"
            mx = (self.width - int(len(msg) * 11.5)) // 2
            my = int(self.height * 0.80)
            draw.text((mx, my), msg, font=self.font_alert, fill=(255, 255, 255))

    def _render_telemetry_card(
        self,
        draw: ImageDraw.ImageDraw,
        ear: float,
        mar: float,
        head_tilt: float,
        fps: float,
        breakdown: Dict[str, bool],
    ) -> None:
        """Renders minimal top-right telemetry HUD card."""
        cw, ch = 175, 114
        cx = self.width - cw - 18
        cy = 58

        # Card container
        draw.rounded_rectangle([cx, cy, cx + cw, cy + ch], radius=8, fill=(14, 18, 26), outline=(32, 42, 56), width=1)

        # 1. EAR row
        ear_col = (255, 70, 80) if breakdown.get("eyes_closed") else (0, 230, 120)
        draw.text((cx + 14, cy + 12), "EAR", font=self.font_small, fill=(135, 150, 170))
        draw.text((cx + 56, cy + 10), f"{ear:.2f}", font=self.font_bold, fill=ear_col)
        draw.text((cx + 105, cy + 12), f"(>{self.config.EAR_THRESHOLD:.2f})", font=self.font_small, fill=(90, 105, 125))

        # 2. MAR row
        mar_col = (255, 140, 20) if breakdown.get("yawning") else (0, 230, 120)
        draw.text((cx + 14, cy + 34), "MAR", font=self.font_small, fill=(135, 150, 170))
        draw.text((cx + 56, cy + 32), f"{mar:.2f}", font=self.font_bold, fill=mar_col)
        draw.text((cx + 105, cy + 34), f"(<{self.config.MAR_THRESHOLD:.2f})", font=self.font_small, fill=(90, 105, 125))

        # 3. Head Tilt row
        tilt_col = (210, 120, 240) if breakdown.get("head_tilted") else (0, 230, 120)
        draw.text((cx + 14, cy + 56), "Tilt", font=self.font_small, fill=(135, 150, 170))
        draw.text((cx + 56, cy + 54), f"{head_tilt:.1f}°", font=self.font_bold, fill=tilt_col)
        draw.text((cx + 105, cy + 56), f"(<{self.config.HEAD_TILT_THRESHOLD:.0f}°)", font=self.font_small, fill=(90, 105, 125))

        # Divider
        draw.line([cx + 12, cy + 78, cx + cw - 12, cy + 78], fill=(28, 36, 48), width=1)

        # 4. FPS row
        draw.text((cx + 14, cy + 86), "Frame Rate", font=self.font_small, fill=(120, 135, 155))
        draw.text((cx + cw - 58, cy + 86), f"{int(fps)} FPS", font=self.font_bold, fill=(185, 205, 230))

    def _render_bottom_bar(self, draw: ImageDraw.ImageDraw) -> None:
        """Renders minimal bottom footer with navigation controls and status."""
        draw.rectangle([0, self.height - 30, self.width, self.height], fill=(12, 16, 22))
        draw.line([0, self.height - 30, self.width, self.height - 30], fill=(26, 34, 46), width=1)

        info_text = "System: Active  |  Controls: [q] Quit  |  [m] Toggle Mesh"
        draw.text((20, self.height - 22), info_text, font=self.font_small, fill=(115, 130, 150))
