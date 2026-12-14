"""Measure AprilTag poses in individual frames or preview them from a live camera."""

from collections import deque
from contextvars import ContextVar
from dataclasses import dataclass
from functools import cache
import json
from math import isfinite
from pathlib import Path
import sys
from threading import Event, Lock, Thread
import time

import cv2
import numpy as np

from target_observation import TargetObservation, measure_target


ACQUISITION_FPS = 15
CAMERA_INDEX = 0  # An OpenCV device index or a camera stream URL.
TARGET_ID = 0
TAG_SIZE_M = 0.127  # Side length of the outer black square, in metres.

PROJECT_DIR = Path(__file__).resolve().parent
CALIBRATION_PATH = PROJECT_DIR / "camera_calibration.json"
WINDOW_NAME = "AprilTag Acquisition"


@dataclass
class _LiveObservation:
    previous: TargetObservation | None = None
    points: np.ndarray | None = None


# Scope overlay corners and the notebook's adjacent-frame confidence term to live mode.
_live_observation: ContextVar[_LiveObservation | None] = ContextVar(
    "live_observation", default=None
)
_detector_lock = Lock()


@cache
def _pipeline() -> tuple[cv2.aruco.ArucoDetector, np.ndarray, np.ndarray, tuple[int, int]]:
    """Load the saved calibration and create the AprilTag detector once."""
    try:
        calibration = json.loads(CALIBRATION_PATH.read_text(encoding="utf-8"))
        size = (calibration["image_width"], calibration["image_height"])
        matrix = np.asarray(calibration["camera_matrix"], dtype=np.float64)
        distortion = np.asarray(calibration["distortion_coefficients"], dtype=np.float64)
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"Invalid camera calibration in {CALIBRATION_PATH}: {error}") from error
    if (any(type(dimension) is not int or dimension <= 0 for dimension in size)
            or matrix.shape != (3, 3) or distortion.shape not in {(4,), (5,), (8,), (12,), (14,)}
            or not np.isfinite(matrix).all() or not np.isfinite(distortion).all()
            or min(matrix[0, 0], matrix[1, 1]) <= 0):
        raise ValueError(f"Invalid camera calibration in {CALIBRATION_PATH}")

    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    parameters = cv2.aruco.DetectorParameters()
    parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    return cv2.aruco.ArucoDetector(dictionary, parameters), matrix, distortion, size


def acquire_target(frame: np.ndarray) -> TargetObservation | None:
    """Measure one frame at calibrated size, timestamped with monotonic seconds."""
    timestamp_s = time.monotonic()
    if frame.size == 0:
        return None

    with _detector_lock:
        detector, matrix, distortion, size = _pipeline()
        if (frame.shape[1], frame.shape[0]) != size:
            raise ValueError(f"Frame size {(frame.shape[1], frame.shape[0])} differs from calibration size {size}")
        gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = detector.detectMarkers(gray)

    matches = np.flatnonzero(ids.ravel() == TARGET_ID) if ids is not None else []
    if not len(matches):
        return None
    points = corners[matches[0]].reshape(4, 2)
    live = _live_observation.get()
    if live is not None:
        live.points = points
    previous = live.previous if live is not None else None
    observation = measure_target(timestamp_s, points, TAG_SIZE_M, matrix, distortion, previous)
    return observation if observation.detected else None


def _draw_preview(
    frame: np.ndarray,
    observation: TargetObservation | None,
    points: np.ndarray | None,
    held: bool,
    frame_count: int,
    actual_fps: float | None,
) -> np.ndarray:
    """Draw notebook overlays on a copy of the frame for display."""
    display = frame.copy()
    height, width = display.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.line(display, (width // 2, 0), (width // 2, height - 1), (255, 255, 0), 2)

    if points is not None:
        cv2.aruco.drawDetectedMarkers(display, [points.reshape(1, 4, 2)], np.array([TARGET_ID], np.int32))
        for number, (x, y) in enumerate(np.rint(points).astype(int)):
            cv2.circle(display, (x, y), 4, (0, 0, 255), -1)
            cv2.putText(display, str(number), (x + 7, y - 7), font, 0.6, (0, 255, 255), 2)
        center = tuple(np.rint(points.mean(axis=0)).astype(int))
        cv2.circle(display, center, 6, (255, 0, 255), -1)

    if observation is not None:
        heading_deg = np.degrees(observation.heading_error_rad)
        status = (f"ID {TARGET_ID} | {heading_deg:+.1f} deg | {observation.distance_m:.2f} m"
                  f" | Confidence {observation.confidence:.2f}")
        if held:
            status += " | Held"
        color = (0, 255, 0)
    elif points is not None:
        status, color = f"ID {TARGET_ID} | invalid measurement", (0, 165, 255)
    else:
        status, color = f"ID {TARGET_ID} not detected", (0, 0, 255)

    fps_label = "--" if actual_fps is None else f"{actual_fps:.1f}"
    cv2.putText(display, status, (16, 32), font, 0.6, color, 2)
    cv2.putText(display, f"Acquisition FPS {fps_label}", (16, 60), font, 0.6, (255, 255, 255), 2)
    cv2.putText(display, f"Frame {frame_count}", (16, height - 16), font, 0.6, (255, 255, 255), 2)
    return display


class LivePreview:
    """Measure and draw the same live preview for a window or an MJPEG stream."""

    def __init__(self) -> None:
        if not isfinite(ACQUISITION_FPS) or ACQUISITION_FPS <= 0:
            raise ValueError("ACQUISITION_FPS must be positive")
        with _detector_lock:
            _, _, _, self.size = _pipeline()
        self._interval = 1.0 / ACQUISITION_FPS
        self._shown_frame = self._acquired_frame = None
        self._render_count = 0
        self._next_acquisition = None
        self._starts = deque(maxlen=16)
        self._actual_fps = None
        self._live = _LiveObservation()
        self.measurement: tuple[float, TargetObservation | None] | None = None

    def render(self, frame: np.ndarray) -> np.ndarray | None:
        """Draw a new frame or refresh the current one when its measurement is due."""
        now = time.monotonic()
        acquired = (frame is not self._acquired_frame
                    and (self._next_acquisition is None or now >= self._next_acquisition))
        if acquired:
            if self._next_acquisition is None or now >= self._next_acquisition + self._interval:
                self._next_acquisition = now + self._interval
            else:
                self._next_acquisition += self._interval
            self._starts.append(now)
            if len(self._starts) > 1:
                self._actual_fps = (len(self._starts) - 1) / (self._starts[-1] - self._starts[0])

            self._live.points = None
            token = _live_observation.set(self._live)
            try:
                observation = acquire_target(frame)
            finally:
                _live_observation.reset(token)
            self._live.previous = observation
            self.measurement = (now, observation)
            self._acquired_frame = frame

        if frame is self._shown_frame and not acquired:
            return None
        if frame is not self._shown_frame:
            self._render_count += 1
        self._shown_frame = frame
        held = frame is not self._acquired_frame
        return _draw_preview(
            frame, self._live.previous, None if held else self._live.points,
            held, self._render_count, self._actual_fps,
        )


def run_live_acquisition() -> None:
    """Show the live camera feed and measure the newest frame at ACQUISITION_FPS."""
    if not cv2.currentUIFramework():
        print("Live preview requires an OpenCV build with GUI support.", file=sys.stderr)
        return

    preview = LivePreview()
    size = preview.size
    stop = Event()
    latest_lock = Lock()
    latest_frame = None
    camera_error = None

    def read_camera() -> None:
        nonlocal latest_frame, camera_error
        capture = None
        try:
            capture = cv2.VideoCapture(CAMERA_INDEX)
            if not capture.isOpened():
                raise RuntimeError(f"Could not open camera {CAMERA_INDEX!r}")
            if isinstance(CAMERA_INDEX, int):
                capture.set(cv2.CAP_PROP_FRAME_WIDTH, size[0])
                capture.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])
            while not stop.is_set():
                ok, frame = capture.read()
                if not ok or frame is None or frame.size == 0:
                    raise RuntimeError(f"Could not read a frame from camera {CAMERA_INDEX!r}")
                if (frame.shape[1], frame.shape[0]) != size:
                    actual_size = (frame.shape[1], frame.shape[0])
                    raise RuntimeError(f"Camera frame size {actual_size} differs from calibration size {size}")
                with latest_lock:
                    latest_frame = frame
        except Exception as error:
            with latest_lock:
                camera_error = str(error)
        finally:
            if capture is not None:
                capture.release()

    reader = Thread(target=read_camera, name="AprilTag camera capture")
    try:
        cv2.namedWindow(WINDOW_NAME)
        reader.start()
        while True:
            with latest_lock:
                frame, error = latest_frame, camera_error
            if error is not None:
                print(error, file=sys.stderr)
                break

            if frame is not None:
                display = preview.render(frame)
                if display is not None:
                    cv2.imshow(WINDOW_NAME, display)

            if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q"), 27):
                break
    finally:
        stop.set()
        try:
            cv2.destroyAllWindows()
        finally:
            if reader.ident is not None:
                reader.join()


if __name__ == "__main__":
    run_live_acquisition()
