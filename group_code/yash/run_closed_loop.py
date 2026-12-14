#!/usr/bin/env python3
"""
Sesame See(d) - Live Closed-Loop Vision-to-Gait Runner

Captures stationary frames from the Pi/USB camera, estimates AprilTag heading
and distance, runs the SEARCH/ALIGN/APPROACH/STOP/TARGET_LOST state machine,
and sends bounded gait commands to the ESP32 over Wi-Fi (/api/vision).

Prerequisites:
    pip install opencv-contrib-python numpy requests
    # Raspberry Pi CSI camera (Bookworm): sudo apt install python3-picamera2

Network Setup (live runs):
    Connect the Pi/laptop Wi-Fi to the ESP32 Access Point:
        SSID: Sesame-Controller | Pass: 12345678 | Default URL: http://192.168.4.1

How to Run (from repository root):
    1. Vision dry-run (no robot movement; verify tag detection & pose):
       python3 run_closed_loop.py --dry-run --tag-size-m 0.10 --tag-family tag36h11

    2. Live closed-loop run (prop robot off table first to verify turn direction):
       python3 run_closed_loop.py --tag-size-m 0.10 --calib calibration.npz --target-dist 0.40

    3. Recorded evaluation trial (saves CSV log, JSONL observations, and HUD MP4):
       python3 run_closed_loop.py --tag-size-m 0.10 --calib calibration.npz --trial-name trial_01 --record-video

Common Flags:
    --camera-backend picamera2   Use Raspberry Pi CSI camera instead of OpenCV V4L2/USB
    --flip-heading               Invert heading sign if robot turns away from the tag
    --headless                   Disable OpenCV preview window (use over SSH)
    --mode fallback              Use image-centering + apparent tag size instead of 3D PnP
    --enable-search              Optional simulated search (dry-run only)
    --esp-url http://<ip>        Override ESP32 IP if running in Station mode

Controls & Outputs:
    - Press 'q', ESC, or Ctrl+C at any time to send an immediate emergency STOP.
    - Trial logs and annotated videos are saved to logs/.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import signal
import statistics
import sys
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np

# Allow running from repo root (`python3 run_closed_loop.py`) or inside `software/`
SCRIPT_DIR = Path(__file__).resolve().parent
from vision_controller import (  # noqa: E402
    ControllerConfig,
    Esp32Client,
    MotionCommand,
    State,
    TargetObservation,
    VisionController,
)


# -----------------------------
# 1. Camera Backends
# -----------------------------

class CameraSource:
    """Unified wrapper for OpenCV VideoCapture (USB/V4L2/stream) and Picamera2."""

    def __init__(self, backend: str, source: str, width: int, height: int, fps: int):
        self.backend = backend
        self._cap = None
        self._picam2 = None

        if backend == "picamera2":
            from picamera2 import Picamera2  # type: ignore

            self._picam2 = Picamera2()
            cfg = self._picam2.create_preview_configuration(
                main={"size": (width, height), "format": "RGB888"}
            )
            self._picam2.configure(cfg)
            self._picam2.start()
            time.sleep(0.5)  # Let auto-exposure settle
        else:
            src: int | str = int(source) if source.isdigit() else source
            self._cap = cv2.VideoCapture(src)
            if not self._cap.isOpened():
                raise RuntimeError(f"Failed to open camera source: {source}")
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            self._cap.set(cv2.CAP_PROP_FPS, fps)
            self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        if self._picam2 is not None:
            rgb = self._picam2.capture_array()
            if rgb is None:
                return False, None
            return True, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        assert self._cap is not None
        return self._cap.read()

    def flush(self, count: int) -> None:
        """Drain buffered frames captured while Sesame was still moving."""
        for _ in range(max(0, count)):
            if self._cap is not None:
                self._cap.grab()
            elif self._picam2 is not None:
                self._picam2.capture_array()

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
        if self._picam2 is not None:
            self._picam2.stop()


# -----------------------------
# 2. Calibration Loader
# -----------------------------

def load_calibration(
    calib_path: Optional[Path], frame_w: int, frame_h: int, hfov_deg: float
) -> Tuple[np.ndarray, np.ndarray, bool]:
    """
    Loads (K, dist, is_calibrated) from .npz, .json, or OpenCV .yaml/.yml.
    Falls back to a pinhole approximation from horizontal FOV if omitted.
    """
    if calib_path is not None:
        suffix = calib_path.suffix.lower()
        if suffix == ".npz":
            data = np.load(calib_path)
            K = next(data[k] for k in ("K", "camera_matrix", "mtx") if k in data)
            dist = next(data[k] for k in ("dist", "dist_coeffs", "distortion_coefficients") if k in data)
            return np.asarray(K, dtype=np.float64), np.asarray(dist, dtype=np.float64), True

        if suffix == ".json":
            data = json.loads(calib_path.read_text(encoding="utf-8"))
            K = next(data[k] for k in ("K", "camera_matrix", "mtx") if k in data)
            dist = next(data[k] for k in ("dist", "dist_coeffs", "distortion_coefficients") if k in data)
            return np.asarray(K, dtype=np.float64), np.asarray(dist, dtype=np.float64), True

        if suffix in (".yaml", ".yml", ".xml"):
            fs = cv2.FileStorage(str(calib_path), cv2.FILE_STORAGE_READ)
            try:
                K = None
                for key in ("K", "camera_matrix", "mtx"):
                    node = fs.getNode(key)
                    if not node.empty():
                        K = node.mat()
                        break
                dist = None
                for key in ("dist", "dist_coeffs", "distortion_coefficients"):
                    node = fs.getNode(key)
                    if not node.empty():
                        dist = node.mat()
                        break
                if K is None or dist is None:
                    raise KeyError(f"Could not find camera_matrix/K and dist in {calib_path}")
                return np.asarray(K, dtype=np.float64), np.asarray(dist, dtype=np.float64), True
            finally:
                fs.release()

        raise ValueError(f"Unsupported calibration file format: {calib_path}")

    # Approximate pinhole intrinsics for quick bench testing before calibration
    fx = (frame_w / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)
    K = np.array(
        [[fx, 0.0, frame_w / 2.0], [0.0, fx, frame_h / 2.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    dist = np.zeros((5, 1), dtype=np.float64)
    print(
        f"[WARN] No --calib file provided; using approximate pinhole intrinsics "
        f"(hfov={hfov_deg:.1f} deg, fx={fx:.1f} px)."
    )
    return K, dist, False


# -----------------------------
# 3. AprilTag Pose / Fallback Estimator
# -----------------------------

APRILTAG_DICTS = {
    "tag16h5": cv2.aruco.DICT_APRILTAG_16h5,
    "tag25h9": cv2.aruco.DICT_APRILTAG_25h9,
    "tag36h10": cv2.aruco.DICT_APRILTAG_36h10,
    "tag36h11": cv2.aruco.DICT_APRILTAG_36h11,
}


class AprilTagPoseEstimator:
    def __init__(
        self,
        family: str,
        tag_size_m: float,
        K: np.ndarray,
        dist: np.ndarray,
        target_id: Optional[int] = None,
        mode: str = "pose",
        max_reproj_px: float = 3.0,
    ):
        if family not in APRILTAG_DICTS:
            raise ValueError(f"Unknown AprilTag family '{family}'. Choose from {list(APRILTAG_DICTS)}")

        self.tag_size_m = tag_size_m
        self.K = K
        self.dist = dist
        self.target_id = target_id
        self.mode = mode  # "pose" (PnP) or "fallback" (image-centering + apparent size)
        self.max_reproj_px = max_reproj_px

        dict_id = APRILTAG_DICTS[family]
        if hasattr(cv2.aruco, "ArucoDetector"):
            self._dict = cv2.aruco.getPredefinedDictionary(dict_id)
            self._params = cv2.aruco.DetectorParameters()
            self._detector = cv2.aruco.ArucoDetector(self._dict, self._params)
        else:
            self._dict = cv2.aruco.Dictionary_get(dict_id)
            self._params = cv2.aruco.DetectorParameters_create()
            self._detector = None

        self._params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        if self._detector is not None:
            self._detector = cv2.aruco.ArucoDetector(self._dict, self._params)

        # OpenCV SOLVEPNP_IPPE_SQUARE corner convention: TL, TR, BR, BL in object frame
        h = tag_size_m / 2.0
        self._obj_pts = np.array(
            [[-h, h, 0.0], [h, h, 0.0], [h, -h, 0.0], [-h, -h, 0.0]],
            dtype=np.float64,
        )

    def _detect_raw(self, gray: np.ndarray):
        if self._detector is not None:
            corners, ids, _ = self._detector.detectMarkers(gray)
        else:
            corners, ids, _ = cv2.aruco.detectMarkers(gray, self._dict, parameters=self._params)
        return corners, ids

    def _estimate_fallback(self, img_pts: np.ndarray) -> Tuple[float, float, float]:
        """Image-based centering + tag-width distance fallback."""
        cx = float(np.mean(img_pts[:, 0]))
        fx = float(self.K[0, 0])
        u0 = float(self.K[0, 2])
        heading_rad = math.atan2(cx - u0, fx)

        # Average top and bottom edge pixel lengths
        top_w = float(np.linalg.norm(img_pts[1] - img_pts[0]))
        bot_w = float(np.linalg.norm(img_pts[2] - img_pts[3]))
        px_width = max(1.0, 0.5 * (top_w + bot_w))
        distance_m = (fx * self.tag_size_m) / px_width
        return heading_rad, distance_m, 0.90

    def detect(
        self, frame_bgr: np.ndarray, timestamp_s: float
    ) -> Tuple[TargetObservation, dict]:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        corners, ids = self._detect_raw(gray)

        meta = {"tag_id": None, "corners": None, "reproj_px": None, "method": "none"}
        if ids is None or len(ids) == 0:
            return TargetObservation(timestamp_s, False, None, None, 0.0), meta

        # Choose requested tag ID, or pick the largest visible tag
        chosen_idx = None
        best_area = -1.0
        for idx, raw_id in enumerate(ids.flatten()):
            tid = int(raw_id)
            if self.target_id is not None and tid != self.target_id:
                continue
            pts = corners[idx].reshape(4, 2)
            area = float(cv2.contourArea(pts.astype(np.float32)))
            if area > best_area:
                best_area = area
                chosen_idx = idx

        if chosen_idx is None:
            return TargetObservation(timestamp_s, False, None, None, 0.0), meta

        img_pts = corners[chosen_idx].reshape(4, 2).astype(np.float64)
        if best_area < 100 or min(np.linalg.norm(img_pts[(i+1)%4]-img_pts[i]) for i in range(4)) < 10:
            return TargetObservation(timestamp_s, False, None, None, 0.0), meta
        meta["tag_id"] = int(ids.flatten()[chosen_idx])
        meta["corners"] = img_pts

        if self.mode == "fallback":
            heading, dist_m, conf = self._estimate_fallback(img_pts)
            meta["method"] = "fallback"
            return TargetObservation(timestamp_s, True, heading, dist_m, conf), meta

        # IPPE_SQUARE supplies planar pose candidates. Refine each candidate
        # and use the valid positive-depth solution with the lowest reprojection error.
        try:
            result = cv2.solvePnPGeneric(self._obj_pts, img_pts, self.K, self.dist,
                                        flags=cv2.SOLVEPNP_IPPE_SQUARE)
            candidates = list(zip(result[1], result[2]))
            # Independent iterative solve also handles numerical IPPE degeneracy
            # near a fronto-parallel square.
            ok, rv, tv = cv2.solvePnP(self._obj_pts, img_pts, self.K, self.dist,
                                     flags=cv2.SOLVEPNP_ITERATIVE)
            if ok:
                candidates.append((rv, tv))
            best = None
            for rv, tv in candidates:
                if not np.isfinite(rv).all() or not np.isfinite(tv).all():
                    continue
                rv, tv = cv2.solvePnPRefineLM(self._obj_pts, img_pts, self.K, self.dist, rv.copy(), tv.copy())
                R, _ = cv2.Rodrigues(rv)
                depth = (R @ self._obj_pts.T + tv.reshape(3, 1))[2]
                if not np.all(depth > 0.05):
                    continue
                pred, _ = cv2.projectPoints(self._obj_pts, rv, tv, self.K, self.dist)
                error = float(np.mean(np.linalg.norm(pred.reshape(4, 2) - img_pts, axis=1)))
                if math.isfinite(error) and (best is None or error < best[0]):
                    best = (error, rv, tv)
        except cv2.error:
            best = None
        if best is None:
            meta["method"] = "pnp_fail"
            return TargetObservation(timestamp_s, False, None, None, 0.0), meta
        reproj_px, rvec, tvec = best
        tx, ty, tz = map(float, tvec.ravel())
        meta["reproj_px"] = reproj_px
        if not np.all(np.isfinite([tx, ty, tz, reproj_px])) or tz <= 0.05 or reproj_px > self.max_reproj_px:
            meta["method"] = "pnp_rejected"
            return TargetObservation(timestamp_s, False, None, None, 0.0), meta

        # Camera +X right, +Z forward -> positive heading_error_rad means tag is to the RIGHT
        heading_rad = math.atan2(tx, tz)
        distance_m = math.hypot(tx, tz)
        confidence = float(max(0.0, min(1.0, math.exp(-reproj_px / 4.0))))
        meta["method"] = "pnp"
        meta["tvec_m"] = [tx, ty, tz]
        meta["rvec_rad"] = rvec.reshape(-1).tolist()

        return TargetObservation(timestamp_s, True, heading_rad, distance_m, confidence), meta


# -----------------------------
# 4. HUD Overlay Renderer
# -----------------------------

def draw_hud(
    frame_bgr: np.ndarray,
    obs: TargetObservation,
    cmd: MotionCommand,
    meta: dict,
    step_num: int,
    dry_run: bool,
) -> np.ndarray:
    vis = frame_bgr.copy()
    h, w = vis.shape[:2]

    # Center vertical crosshair
    cv2.line(vis, (w // 2, 0), (w // 2, h), (100, 100, 100), 1)

    # Detected AprilTag outline & center
    if meta.get("corners") is not None:
        pts = meta["corners"].astype(np.int32).reshape((-1, 1, 2))
        cv2.polylines(vis, [pts], True, (0, 255, 0), 2)
        c = np.mean(meta["corners"], axis=0).astype(int)
        cv2.circle(vis, (int(c[0]), int(c[1])), 5, (0, 255, 255), -1)
        cv2.line(vis, (w // 2, int(c[1])), (int(c[0]), int(c[1])), (0, 255, 255), 2)

    # Top dark telemetry banner
    cv2.rectangle(vis, (0, 0), (w, 92), (18, 18, 18), -1)
    mode_tag = "DRY-RUN" if dry_run else "LIVE-ESP32"
    err_str = f"{math.degrees(obs.heading_error_rad):+5.1f} deg" if obs.heading_error_rad is not None else "  N/A  "
    dist_str = f"{obs.distance_m:.2f} m" if obs.distance_m is not None else " N/A "
    reproj_str = f"{meta['reproj_px']:.2f}px" if meta.get("reproj_px") is not None else "-"

    line1 = f"[{mode_tag}] Step #{step_num} | t={obs.timestamp_s:5.1f}s | Tag:{meta.get('tag_id')} ({meta.get('method')})"
    line2 = f"Heading: {err_str} | Dist: {dist_str} | Conf: {obs.confidence:.2f} | Reproj: {reproj_str}"
    line3 = f"State: {cmd.state} -> Action: {cmd.action} (cycles={cmd.cycles}) | {cmd.reason}"

    color_state = (0, 255, 0) if cmd.state in ("APPROACH", "STOP") else (0, 200, 255)
    if cmd.state == "TARGET_LOST":
        color_state = (0, 80, 255)

    cv2.putText(vis, line1, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1, cv2.LINE_AA)
    cv2.putText(vis, line2, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(vis, line3, (10, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color_state, 2, cv2.LINE_AA)
    return vis


# -----------------------------
# 5. Main Stop-and-Look Loop
# -----------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Sesame See(d) Live Closed-Loop Runner")
    # Camera & vision
    p.add_argument("--camera-backend", choices=["opencv", "picamera2"], default="opencv")
    p.add_argument("--source", default="0", help="Camera index (0), device path, or stream URL")
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--fps", type=int, default=25)
    p.add_argument("--calib", type=Path, default=None, help="Calibration file (.npz, .yaml, .json)")
    p.add_argument("--hfov-deg", type=float, default=62.2, help="Fallback horizontal FOV if no --calib")
    p.add_argument("--tag-family", default="tag36h11", choices=list(APRILTAG_DICTS.keys()))
    p.add_argument("--tag-size-m", type=float, required=True, help="Measured physical black-border width of the navigation tag in meters")
    p.add_argument("--tag-id", type=int, default=None, help="Optional specific AprilTag ID to track")
    p.add_argument("--mode", choices=["pose", "fallback"], default="pose", help="PnP pose or image-size fallback")

    # Control & ESP32
    p.add_argument("--esp-url", default="http://192.168.4.1", help="ESP32 Wi-Fi AP URL")
    p.add_argument("--dry-run", action="store_true", help="Run vision + controller without sending to ESP32")
    p.add_argument("--target-dist", type=float, default=0.40, help="Target stopping distance in meters")
    p.add_argument("--align-enter-deg", type=float, default=8.0, help="Heading error threshold to enter ALIGN")
    p.add_argument("--align-exit-deg", type=float, default=5.0, help="Heading error threshold to exit ALIGN")
    p.add_argument("--flip-heading", action="store_true", help="Invert heading sign if robot turns away from tag")
    p.add_argument("--enable-search", action="store_true", help="Optional blind search, dry-run only")
    p.add_argument("--allow-approximate", action="store_true", help="Explicitly permit approximate pose in live tests (not recommended)")
    p.add_argument("--flush-frames", type=int, default=4, help="Buffered frames to discard after each move")
    p.add_argument("--samples-per-step", type=int, default=3, help="Stationary frames per control decision")
    p.add_argument("--settle-s", type=float, default=0.30, help="Chassis vibration settle delay after move")
    p.add_argument("--max-steps", type=int, default=60, help="Hard safety cap on total control steps")
    p.add_argument("--keep-running-at-goal", action="store_true", help="Do not exit immediately on STOP goal")

    # Output & display
    p.add_argument("--log-dir", type=Path, default=SCRIPT_DIR / "logs")
    p.add_argument("--trial-name", default=None, help="Optional filename prefix for trial logs/video")
    p.add_argument("--record-video", action="store_true", help="Save annotated MP4 video for demo/slides")
    p.add_argument("--headless", action="store_true", help="Disable OpenCV GUI window (for SSH on Pi)")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    if not (math.isfinite(args.tag_size_m) and args.tag_size_m > 0 and math.isfinite(args.target_dist) and args.target_dist > 0):
        raise ValueError("Tag size and target distance must be positive meters")
    if not (0 < args.align_exit_deg <= args.align_enter_deg < 90) or args.samples_per_step < 1 or args.flush_frames < 0 or args.max_steps < 1:
        raise ValueError("Invalid thresholds or sampling parameters")
    if not args.dry_run and not args.allow_approximate and (args.calib is None or args.mode != "pose"):
        raise ValueError("Live runs require --calib and pose mode. Use --dry-run for uncalibrated tests.")
    if args.enable_search and not args.dry_run:
        raise ValueError("Blind search is disabled for live tests; place the tag within the camera view.")

    # Prepare trial output paths
    args.log_dir.mkdir(parents=True, exist_ok=True)
    stamp = args.trial_name or datetime.now().strftime("trial_%Y%m%d_%H%M%S")
    csv_path = args.log_dir / f"{stamp}.csv"
    jsonl_path = args.log_dir / f"{stamp}_observations.jsonl"
    video_path = args.log_dir / f"{stamp}_overlay.mp4"

    # Graceful SIGINT/SIGTERM handling
    stop_requested = False

    def _handle_sig(_signum, _frame):
        nonlocal stop_requested
        stop_requested = True
        raise KeyboardInterrupt

    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)

    cam = CameraSource(args.camera_backend, args.source, args.width, args.height, args.fps)
    esp: Optional[Esp32Client] = None
    writer: Optional[cv2.VideoWriter] = None

    # Grab one initial frame to confirm true resolution before loading intrinsics
    ok, first_frame = cam.read()
    if not ok or first_frame is None:
        cam.close()
        raise RuntimeError("Could not read initial frame from camera.")
    fh, fw = first_frame.shape[:2]

    K, dist, is_cal = load_calibration(args.calib, fw, fh, args.hfov_deg)
    if K.shape != (3, 3) or not np.isfinite(K).all() or not np.isfinite(dist).all() or K[0,0] <= 0 or K[1,1] <= 0:
        cam.close()
        raise ValueError("Invalid camera calibration")
    if args.calib and args.calib.suffix.lower() == ".npz":
        with np.load(args.calib) as c:
            if "image_size" in c and tuple(map(int,c["image_size"].ravel())) != (fw,fh):
                cam.close()
                raise ValueError(f"Calibration resolution does not match camera {fw}x{fh}")
            if "image_size" not in c:
                print("[WARN] Calibration has no resolution metadata; confirm same camera mode and resolution.")
    estimator = AprilTagPoseEstimator(
        family=args.tag_family,
        tag_size_m=args.tag_size_m,
        K=K,
        dist=dist,
        target_id=args.tag_id,
        mode=args.mode,
    )

    cfg = ControllerConfig(
        positive_heading_is_right=not args.flip_heading,
        target_distance_m=args.target_dist,
        align_enter_rad=math.radians(args.align_enter_deg),
        align_exit_rad=math.radians(args.align_exit_deg),
        filter_window=max(1, args.samples_per_step),
        enable_search_turn=args.enable_search,
    )
    ctrl = VisionController(cfg)

    csv_rows = []
    trial_t0 = time.monotonic()

    try:
        if not args.dry_run:
            esp = Esp32Client(base_url=args.esp_url, settle_s=args.settle_s)
            print(f"Connected to ESP32 ({args.esp_url}) -> STAND")
            esp.send_and_wait(MotionCommand(action="STAND", seq=0, face="stand"))
        else:
            print("Running in --dry-run mode (ESP32 commands disabled).")

        if args.record_video:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(video_path), fourcc, 5.0, (fw, fh))

        with jsonl_path.open("w", encoding="utf-8") as jf:
            for step_num in range(1, args.max_steps + 1):
                if stop_requested:
                    break

                # 1. Flush any stale frames buffered during the previous gait step
                cam.flush(args.flush_frames)

                # 2. Sample stationary frames so the median filter sees clean poses
                latest_frame = None
                latest_obs: Optional[TargetObservation] = None
                latest_meta: dict = {}
                latest_cmd: Optional[MotionCommand] = None

                samples = []
                ctrl.clear_samples()
                for _ in range(args.samples_per_step):
                    ok, frame = cam.read()
                    if not ok or frame is None:
                        latest_frame = None
                        latest_obs = None
                        samples.clear()
                        break
                    ts = time.monotonic() - trial_t0
                    obs, meta = estimator.detect(frame, ts)
                    if ctrl._is_valid(obs):
                        if estimator.target_id is None:
                            estimator.target_id = int(meta["tag_id"])
                        samples.append(obs)

                    jf.write(json.dumps(asdict(obs)) + "\n")
                    latest_frame = frame
                    latest_obs = obs
                    latest_meta = meta
                if latest_obs is not None:
                    # Reject a batch if its final frame lost the tag or fewer than half+1 are valid.
                    if ctrl._is_valid(latest_obs) and len(samples) >= args.samples_per_step // 2 + 1:
                        latest_obs = TargetObservation(latest_obs.timestamp_s, True,
                            statistics.median(o.heading_error_rad for o in samples),
                            min(o.distance_m for o in samples) if any(o.distance_m <= args.target_dist for o in samples) else statistics.median(o.distance_m for o in samples),
                            statistics.median(o.confidence for o in samples))
                    else:
                        latest_obs = TargetObservation(latest_obs.timestamp_s, False, None, None, 0.0)
                    latest_cmd = ctrl.update(latest_obs)

                if latest_frame is None or latest_obs is None or latest_cmd is None:
                    print("[WARN] Camera frame capture failed; sending STOP.")
                    if esp:
                        esp.emergency_stop()
                    break

                # 3. Console status & annotated HUD
                err_deg = (
                    f"{math.degrees(latest_obs.heading_error_rad):+5.1f}deg"
                    if latest_obs.heading_error_rad is not None
                    else "  None  "
                )
                dist_txt = f"{latest_obs.distance_m:.2f}m" if latest_obs.distance_m is not None else " None "
                print(
                    f"Step {step_num:02d} | t={latest_obs.timestamp_s:5.1f}s | det={str(latest_obs.detected):5s} | "
                    f"err={err_deg} | dist={dist_txt} | conf={latest_obs.confidence:.2f} -> "
                    f"{latest_cmd.state:11s} | {latest_cmd.action:10s} (cycles={latest_cmd.cycles}) [{latest_cmd.reason}]"
                )

                hud = draw_hud(latest_frame, latest_obs, latest_cmd, latest_meta, step_num, args.dry_run)
                if writer is not None:
                    writer.write(hud)
                if not args.headless:
                    cv2.imshow("Sesame See(d) Closed-Loop", hud)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27):  # 'q' or ESC
                        print("Quit key pressed -> emergency STOP.")
                        break

                # 4. Dispatch discrete step to ESP32 and wait for busy==false + settle
                ack_ok = ""
                step_t0 = time.monotonic()
                if esp is not None:
                    try:
                        ack = esp.send_and_wait(latest_cmd)
                        ack_ok = str(ack.get("ack", False))
                    except Exception as exc:
                        print(f"[ERROR] ESP32 communication failed: {exc}")
                        esp.emergency_stop()
                        ack_ok = f"error:{exc}"
                        break
                else:
                    time.sleep(0.15)  # Pace dry-run display

                step_elapsed = time.monotonic() - step_t0

                # 5. Record trial row
                csv_rows.append({
                    "step": step_num,
                    "timestamp_s": round(latest_obs.timestamp_s, 3),
                    "detected": latest_obs.detected,
                    "tag_id": latest_meta.get("tag_id"),
                    "method": latest_meta.get("method"),
                    "calibrated": is_cal,
                    "heading_error_rad": latest_obs.heading_error_rad,
                    "heading_error_deg": (
                        math.degrees(latest_obs.heading_error_rad)
                        if latest_obs.heading_error_rad is not None
                        else None
                    ),
                    "distance_m": latest_obs.distance_m,
                    "confidence": latest_obs.confidence,
                    "reproj_px": latest_meta.get("reproj_px"),
                    "state": latest_cmd.state,
                    "action": latest_cmd.action,
                    "cycles": latest_cmd.cycles,
                    "seq": latest_cmd.seq,
                    "reason": latest_cmd.reason,
                    "esp_ack": ack_ok,
                    "step_elapsed_s": round(step_elapsed, 3),
                })

                # 6. Clean exit when target distance is reached
                if latest_cmd.state == State.STOP.value and not args.keep_running_at_goal:
                    print(f"Goal reached at step {step_num} ({latest_cmd.reason}). Trial complete.")
                    break

    except KeyboardInterrupt:
        print("Interrupted; stopping robot.")
    finally:
        if esp is not None:
            esp.emergency_stop()
        if writer is not None:
            writer.release()
        cam.close()
        if not args.headless:
            cv2.destroyAllWindows()

        if csv_rows:
            with csv_path.open("w", newline="", encoding="utf-8") as f:
                w_csv = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
                w_csv.writeheader()
                w_csv.writerows(csv_rows)
            print(f"Saved CSV log:   {csv_path}")
        print(f"Saved JSONL log: {jsonl_path}")
        if args.record_video:
            print(f"Saved HUD video: {video_path}")


if __name__ == "__main__":
    main()
