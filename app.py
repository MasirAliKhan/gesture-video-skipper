"""
Gesture Video Skipper — control YouTube playback via facial winks.

Uses OpenCV for webcam capture, MediaPipe Face Landmarker for landmark tracking,
and PyAutoGUI for global keyboard simulation.
"""

from __future__ import annotations

import logging
import sys
import time
import urllib.request
from dataclasses import dataclass, field
from enum import Enum, auto
from pathlib import Path
from typing import Optional, Sequence, Tuple

import cv2
import numpy as np

try:
    import mediapipe as mp
except ImportError:
    mp = None  # type: ignore[assignment]

try:
    import pyautogui
except ImportError:
    pyautogui = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class AppConfig:
    """Central configuration — adjust these values to calibrate detection."""

    # Webcam
    camera_index: int = 0
    frame_width: int = 640
    frame_height: int = 480
    window_title: str = "Gesture Video Skipper — press 'q' to quit"

    # MediaPipe Face Landmarker (Tasks API — required for mediapipe >= 0.10.31)
    max_num_faces: int = 1
    min_face_detection_confidence: float = 0.5
    min_face_presence_confidence: float = 0.5
    min_tracking_confidence: float = 0.5
    model_filename: str = "face_landmarker.task"
    model_download_url: str = (
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
        "face_landmarker/float16/1/face_landmarker.task"
    )

    # Eye Aspect Ratio thresholds
    ear_closed_threshold: float = 0.18
    ear_open_threshold: float = 0.25
    ear_asymmetry_min: float = 0.06  # min EAR gap between eyes to count as a wink

    # Gesture timing
    debounce_frames: int = 5
    wink_cooldown_seconds: float = 1.5

    # Walk-away auto-pause. Face width is normalized screen width (max_x - min_x).
    auto_pause_enabled: bool = True
    pause_face_width_threshold: float = 0.16
    resume_face_width_threshold: float = 0.22
    distance_pause_frames: int = 12
    no_face_pause_frames: int = 18
    return_resume_frames: int = 10
    auto_pause_cooldown_seconds: float = 1.0

    # YouTube hotkeys (PyAutoGUI)
    fast_forward_key: str = "l"
    rewind_key: str = "j"
    play_pause_key: str = "space"

    # Face Mesh landmark indices (6 points per eye for EAR)
    left_eye_indices: Tuple[int, ...] = (33, 160, 158, 133, 153, 144)
    right_eye_indices: Tuple[int, ...] = (362, 385, 387, 263, 373, 380)


CONFIG = AppConfig()

MODEL_DIR = Path(__file__).resolve().parent / "models"


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("gesture_skipper")


def ensure_face_landmarker_model(config: AppConfig = CONFIG) -> Path:
    """Return the local model path, downloading the bundle on first run."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODEL_DIR / config.model_filename

    if model_path.is_file():
        return model_path

    logger.info("Downloading Face Landmarker model (one-time setup)...")
    try:
        urllib.request.urlretrieve(config.model_download_url, model_path)
    except OSError as exc:
        raise RuntimeError(
            f"Failed to download model to {model_path}: {exc}"
        ) from exc

    logger.info("Model saved to %s", model_path)
    return model_path


# ---------------------------------------------------------------------------
# Eye Aspect Ratio
# ---------------------------------------------------------------------------

def _euclidean(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b))


def compute_ear(landmarks: Sequence, indices: Sequence[int]) -> float:
    """
    Compute Eye Aspect Ratio from six landmark points.

    EAR = (|p2-p6| + |p3-p5|) / (2 * |p1-p4|)
    """
    points = [np.array([landmarks[i].x, landmarks[i].y]) for i in indices]
    vertical_1 = _euclidean(points[1], points[5])
    vertical_2 = _euclidean(points[2], points[4])
    horizontal = _euclidean(points[0], points[3])
    if horizontal == 0:
        return 0.0
    return (vertical_1 + vertical_2) / (2.0 * horizontal)


def compute_face_width(landmarks: Sequence) -> float:
    """Return the normalized width of the detected face silhouette."""
    xs = [point.x for point in landmarks]
    if not xs:
        return 0.0
    return max(xs) - min(xs)


# ---------------------------------------------------------------------------
# Gesture types & detection state
# ---------------------------------------------------------------------------

class GestureType(Enum):
    LEFT_WINK = auto()   # user's left eye  -> rewind
    RIGHT_WINK = auto()  # user's right eye -> fast forward


@dataclass
class WinkDetector:
    """Consecutive-frame wink detector with cooldown after each action."""

    config: AppConfig = field(default_factory=lambda: CONFIG)
    _left_closed_frames: int = 0
    _right_closed_frames: int = 0
    _last_action_at: float = 0.0

    def evaluate(
        self, left_ear: float, right_ear: float
    ) -> Optional[GestureType]:
        """
        Evaluate current EAR values and return a gesture if one is confirmed.

        A wink must hold for multiple consecutive frames while the opposite eye
        stays open. Natural blinks reset the counters before they can trigger.
        """
        cfg = self.config
        closed = cfg.ear_closed_threshold
        open_threshold = cfg.ear_open_threshold
        asymmetry = cfg.ear_asymmetry_min
        now = time.monotonic()

        left_closed = left_ear < closed
        right_closed = right_ear < closed
        left_open = left_ear > open_threshold
        right_open = right_ear > open_threshold

        if now - self._last_action_at <= cfg.wink_cooldown_seconds:
            return None

        # Natural blinks close both eyes, so reset immediately.
        if left_closed and right_closed:
            logger.debug(
                "Both eyes closed (blink) - L_EAR=%.3f R_EAR=%.3f - ignored",
                left_ear,
                right_ear,
            )
            self._left_closed_frames = 0
            self._right_closed_frames = 0
            return None

        gesture: Optional[GestureType] = None

        # Right wink: right eye shut, left eye clearly open.
        if (
            right_closed
            and left_open
            and (left_ear - right_ear) >= asymmetry
        ):
            self._right_closed_frames += 1
            self._left_closed_frames = 0
            logger.debug(
                "Evaluating RIGHT wink - frame %d/%d (L=%.3f R=%.3f)",
                self._right_closed_frames,
                cfg.debounce_frames,
                left_ear,
                right_ear,
            )
            if self._right_closed_frames >= cfg.debounce_frames:
                gesture = GestureType.RIGHT_WINK
                self._right_closed_frames = 0

        # Left wink: left eye shut, right eye clearly open.
        elif (
            left_closed
            and right_open
            and (right_ear - left_ear) >= asymmetry
        ):
            self._left_closed_frames += 1
            self._right_closed_frames = 0
            logger.debug(
                "Evaluating LEFT wink - frame %d/%d (L=%.3f R=%.3f)",
                self._left_closed_frames,
                cfg.debounce_frames,
                left_ear,
                right_ear,
            )
            if self._left_closed_frames >= cfg.debounce_frames:
                gesture = GestureType.LEFT_WINK
                self._left_closed_frames = 0
        else:
            self._left_closed_frames = 0
            self._right_closed_frames = 0

        if gesture is not None:
            self._last_action_at = now
            logger.info("Gesture confirmed: %s", gesture.name)

        return gesture


class AutoPauseEvent(Enum):
    PAUSE = auto()
    RESUME = auto()


@dataclass
class DistanceAutoPauseDetector:
    """Debounced walk-away detector based on face width and face presence."""

    config: AppConfig = field(default_factory=lambda: CONFIG)
    _away_frames: int = 0
    _return_frames: int = 0
    _auto_paused: bool = False
    _last_event_at: float = 0.0

    def evaluate(
        self, face_detected: bool, face_width: float
    ) -> Optional[AutoPauseEvent]:
        if not self.config.auto_pause_enabled:
            return None

        now = time.monotonic()
        if now - self._last_event_at < self.config.auto_pause_cooldown_seconds:
            return None

        if self._auto_paused:
            if face_detected and face_width >= self.config.resume_face_width_threshold:
                self._return_frames += 1
            else:
                self._return_frames = 0

            if self._return_frames >= self.config.return_resume_frames:
                self._return_frames = 0
                self._away_frames = 0
                self._auto_paused = False
                self._last_event_at = now
                logger.info("Walk-away resume confirmed (face width %.3f)", face_width)
                return AutoPauseEvent.RESUME

            return None

        pause_frames_required = (
            self.config.distance_pause_frames
            if face_detected
            else self.config.no_face_pause_frames
        )
        away = (not face_detected) or face_width <= self.config.pause_face_width_threshold

        if away:
            self._away_frames += 1
        else:
            self._away_frames = 0

        if self._away_frames >= pause_frames_required:
            self._away_frames = 0
            self._return_frames = 0
            self._auto_paused = True
            self._last_event_at = now
            logger.info(
                "Walk-away pause confirmed (%s, face width %.3f)",
                "no face" if not face_detected else "too far",
                face_width,
            )
            return AutoPauseEvent.PAUSE

        return None

    @property
    def auto_paused(self) -> bool:
        return self._auto_paused


# ---------------------------------------------------------------------------
# Input simulation
# ---------------------------------------------------------------------------

class KeyboardController:
    """Simulates global keyboard presses via PyAutoGUI."""

    def __init__(self, config: AppConfig = CONFIG) -> None:
        self.config = config
        if pyautogui is not None:
            pyautogui.FAILSAFE = True
            pyautogui.PAUSE = 0.05

    def execute(self, gesture: GestureType) -> None:
        if pyautogui is None:
            logger.error("PyAutoGUI is not installed — cannot send keystrokes.")
            return

        if gesture == GestureType.RIGHT_WINK:
            key = self.config.fast_forward_key
            action = "Fast Forward (+10s)"
        else:
            key = self.config.rewind_key
            action = "Rewind (-10s)"

        logger.info("ACTION TRIGGERED: %s — pressing '%s'", action, key)
        pyautogui.press(key)

    def toggle_playback(self, event: AutoPauseEvent) -> None:
        if pyautogui is None:
            logger.error("PyAutoGUI is not installed - cannot send keystrokes.")
            return

        action = "Pause" if event == AutoPauseEvent.PAUSE else "Resume"
        key = self.config.play_pause_key
        logger.info("ACTION TRIGGERED: Walk-away %s - pressing '%s'", action, key)
        pyautogui.press(key)


# ---------------------------------------------------------------------------
# Camera
# ---------------------------------------------------------------------------

class CameraCapture:
    """Wraps OpenCV VideoCapture with error handling."""

    def __init__(self, config: AppConfig = CONFIG) -> None:
        self.config = config
        self._cap: Optional[cv2.VideoCapture] = None

    def open(self) -> None:
        cap = cv2.VideoCapture(self.config.camera_index)
        if not cap.isOpened():
            raise RuntimeError(
                f"Could not open webcam at index {self.config.camera_index}. "
                "Check that a camera is connected and not in use by another app."
            )

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.frame_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.frame_height)
        self._cap = cap
        logger.info(
            "Webcam opened (index=%d, %dx%d)",
            self.config.camera_index,
            self.config.frame_width,
            self.config.frame_height,
        )

    def read(self) -> Optional[np.ndarray]:
        if self._cap is None:
            return None
        success, frame = self._cap.read()
        if not success or frame is None:
            logger.warning("Failed to read frame from webcam.")
            return None
        return cv2.flip(frame, 1)  # mirror for natural self-view

    def release(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
            logger.info("Webcam released.")


# ---------------------------------------------------------------------------
# Face tracking overlay
# ---------------------------------------------------------------------------

class FaceTracker:
    """MediaPipe Face Landmarker wrapper for real-time landmark extraction."""

    def __init__(self, config: AppConfig = CONFIG) -> None:
        if mp is None:
            raise ImportError(
                "MediaPipe is not installed. Run: pip install mediapipe"
            )
        if not hasattr(mp, "tasks"):
            raise ImportError(
                "This MediaPipe version no longer supports mp.solutions. "
                "Install mediapipe >= 0.10.31 or upgrade app.py to the Tasks API."
            )

        self.config = config
        model_path = ensure_face_landmarker_model(config)
        options = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_faces=config.max_num_faces,
            min_face_detection_confidence=config.min_face_detection_confidence,
            min_face_presence_confidence=config.min_face_presence_confidence,
            min_tracking_confidence=config.min_tracking_confidence,
        )
        self._landmarker = mp.tasks.vision.FaceLandmarker.create_from_options(
            options
        )
        self._start_time = time.monotonic()
        logger.info("Face Landmarker initialized (Tasks API).")

    def process(self, frame: np.ndarray) -> Optional[Sequence]:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        timestamp_ms = int((time.monotonic() - self._start_time) * 1000)
        result = self._landmarker.detect_for_video(mp_image, timestamp_ms)
        if not result.face_landmarks:
            return None
        return result.face_landmarks[0]

    def close(self) -> None:
        self._landmarker.close()


def draw_overlay(
    frame: np.ndarray,
    left_ear: float,
    right_ear: float,
    face_width: float,
    config: AppConfig,
    face_detected: bool,
    auto_paused: bool,
) -> None:
    """Render EAR values and status text on the live feed."""
    h, w = frame.shape[:2]

    if face_detected:
        status = "Face detected"
        color = (0, 255, 0)
    else:
        status = "No face detected"
        color = (0, 0, 255)

    cv2.putText(
        frame, status, (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA,
    )
    cv2.putText(
        frame, f"Left EAR:  {left_ear:.3f}", (10, 65),
        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2, cv2.LINE_AA,
    )
    cv2.putText(
        frame, f"Right EAR: {right_ear:.3f}", (10, 95),
        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2, cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"Closed<{config.ear_closed_threshold:.2f}  Open>{config.ear_open_threshold:.2f}  Hold={config.debounce_frames} frames",
        (10, 125),
        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"Face width: {face_width:.3f}  Pause<{config.pause_face_width_threshold:.2f}  Resume>={config.resume_face_width_threshold:.2f}",
        (10, 150),
        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"Walk-away: {'AUTO-PAUSED' if auto_paused else 'watching'}",
        (10, 175),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 180, 255) if auto_paused else (180, 180, 180),
        1,
        cv2.LINE_AA,
    )

    cv2.putText(
        frame, "Right wink -> FF (L)  |  Left wink -> RW (J)  |  Walk away -> Space",
        (10, h - 20),
        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1, cv2.LINE_AA,
    )


# ---------------------------------------------------------------------------
# Application entry point
# ---------------------------------------------------------------------------

class GestureVideoSkipperApp:
    """Main application orchestrator."""

    def __init__(self, config: AppConfig = CONFIG) -> None:
        self.config = config
        self.camera = CameraCapture(config)
        self.tracker = FaceTracker(config)
        self.detector = WinkDetector(config)
        self.auto_pause = DistanceAutoPauseDetector(config)
        self.keyboard = KeyboardController(config)

    def run(self) -> None:
        self._check_dependencies()
        self.camera.open()

        logger.info("Starting main loop. Focus a YouTube tab and wink to skip.")
        logger.info("Press 'q' in the preview window to quit.")

        try:
            while True:
                frame = self.camera.read()
                if frame is None:
                    continue

                landmarks = self.tracker.process(frame)
                left_ear = right_ear = 0.0
                face_width = 0.0
                face_detected = landmarks is not None

                if face_detected:
                    face_width = compute_face_width(landmarks)
                    left_ear = compute_ear(landmarks, self.config.left_eye_indices)
                    right_ear = compute_ear(landmarks, self.config.right_eye_indices)

                    gesture = self.detector.evaluate(left_ear, right_ear)
                    if gesture is not None:
                        self.keyboard.execute(gesture)

                auto_pause_event = self.auto_pause.evaluate(face_detected, face_width)
                if auto_pause_event is not None:
                    self.keyboard.toggle_playback(auto_pause_event)

                draw_overlay(
                    frame, left_ear, right_ear, face_width,
                    self.config, face_detected, self.auto_pause.auto_paused,
                )

                cv2.imshow(self.config.window_title, frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    logger.info("Quit key pressed — shutting down.")
                    break
        finally:
            self.shutdown()

    def shutdown(self) -> None:
        self.tracker.close()
        self.camera.release()
        cv2.destroyAllWindows()

    @staticmethod
    def _check_dependencies() -> None:
        missing = []
        if mp is None:
            missing.append("mediapipe")
        if pyautogui is None:
            missing.append("pyautogui")
        try:
            import cv2  # noqa: F401
        except ImportError:
            missing.append("opencv-python")

        if missing:
            packages = " ".join(missing)
            logger.error(
                "Missing dependencies: %s\nInstall with: pip install %s",
                ", ".join(missing),
                packages,
            )
            sys.exit(1)


def main() -> None:
    try:
        GestureVideoSkipperApp(CONFIG).run()
    except KeyboardInterrupt:
        logger.info("Interrupted by user.")
    except RuntimeError as exc:
        logger.error("%s", exc)
        sys.exit(1)
    except ImportError as exc:
        logger.error("%s", exc)
        sys.exit(1)


if __name__ == "__main__":
    main()

