#!/usr/bin/env python3
#!/usr/bin/env python3
"""
Sesame See(d) - Integrated Closed-Loop Vision-to-Gait Runner

Wires software/vision/target_acquisition.py directly into
software/control/vision_controller.py and the ESP32 /api/vision HTTP server.

Expected layout:
    software/run_closed_loop.py
    software/vision/{target_acquisition.py, target_observation.py, camera_calibration.json}
    software/control/vision_controller.py

How to Run (from repository root):
    1. Vision dry-run (reads Pi MJPEG stream, no robot movement):
       python3 software/run_closed_loop.py --dry-run

    2. Live closed-loop run (prop robot off table first to verify turn direction):
       python3 software/run_closed_loop.py --target-dist 0.40

    3. Recorded evaluation trial (saves CSV, raw JSONL, and HUD MP4 to software/logs/):
       python3 software/run_closed_loop.py --target-dist 0.40 --trial-name trial_01 --record-video
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import signal
import statistics
import sys
import threading
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np

# Resolve imports whether modules live in software/vision + software/control or alongside this file
SCRIPT_DIR = Path(__file__).resolve().parent
for candidate in (SCRIPT_DIR / "vision", SCRIPT_DIR / "control", SCRIPT_DIR):
    if candidate.is_dir() and str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

import target_acquisition as ta  # noqa: E402
from target_observation import TargetObservation as VisionObservation  # noqa: E402
from vision_controller import (  # noqa: E402
    ControllerConfig,
    Esp32Client,
    MotionCommand,
    State,
    VisionController,
)


# -----------------------------
# 1. Fresh-Frame Camera Reader
# -----------------------------

class LiveCameraReader:
    """
    Continuously drains OpenCV VideoCapture (MJPEG stream or USB webcam) or
    Picamera2 on a background thread so stop-and-look capture never reads
    stale frames queued while Sesame was walking.
    """

    def __init__(
        self,
        backend: str,
        source: str,
        expected_size: Tuple[int, int],
    ):
        self.backend = backend
        self.source = source
        self.expected_size = expected_size

        self._stop = threading.Event()
        self._cond = threading.Condition()
        self._latest_frame: Optional[np.ndarray] = None
        self._latest_ts: float = 0.0
        self._latest_seq: int = 0
        self._error: Optional[str] = None
        self._thread = threading.Thread(target=self._loop, name="sesame-cam-reader", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def _loop(self) -> None:
        cap = None
        picam2 = None
        try:
            if self.backend == "picamera2":
                from picamera2 import Picamera2  # type: ignore

                picam2 = Picamera2()
                cfg = picam2.create_preview_configuration(
                    main={"size": self.expected_size, "format": "RGB888"}
                )
                picam2.configure(cfg)
                picam2.start()
                time.sleep(0.5)
            else:
                src: int | str = int(self.source) if self.source.isdigit() else self.source
                cap = cv2.VideoCapture(src)
                if not cap.isOpened():
                    raise RuntimeError(f"Could not open camera source: {self.source!r}")
                if isinstance(src, int):
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.expected_size[0])
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.expected_size[1])
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

            while not self._stop.is_set():
                if picam2 is not None:
                    rgb = picam2.capture_array()
                    if rgb is None or rgb.size == 0:
                        continue
                    frame = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                else:
                    assert cap is not None
                    ok, frame = cap.read()
                    if not ok or frame is None or frame.size == 0:
                        raise RuntimeError(f"Lost video stream from {self.source!r}")

                actual_size = (frame.shape[1], frame.shape[0])
                if actual_size != self.expected_size:
                    raise RuntimeError(
                        f"Camera frame size {actual_size} differs from calibration size {self.expected_size}"
                    )

                now = time.monotonic()
                with self._cond:
                    self._latest_frame = frame
                    self._latest_ts = now
                    self._latest_seq += 1
                    self._cond.notify_all()
        except Exception as exc:
            with self._cond:
                self._error = str(exc)
                self._cond.notify_all()
        finally:
            if cap is not None:
                cap.release()
            if picam2 is not None:
                picam2.stop()

    def read_fresh(
        self, after_ts: float, last_seq: int = 0, timeout_s: float = 3.0
    ) -> Tuple[np.ndarray, float, int]:
        """Block until a frame captured at or after `after_ts` with seq > last_seq arrives."""
        deadline = time.monotonic() + timeout_s
        with self._cond:
            while True:
                if self._error is not None:
                    raise RuntimeError(self._error)
                if (
                    self._latest_frame is not None
                    and self._latest_ts >= after_ts
                    and self._latest_seq > last_seq
                ):
                    return self._latest_frame.copy(), self._latest_ts, self._latest_seq
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f"Timed out waiting for a fresh frame from {self.source!r}")
                self._cond.wait(timeout=remaining)

    def close(self) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)


# -----------------------------
# 2. HUD Overlay Renderer
# -----------------------------

def draw_hud(
    frame_bgr: np.ndarray,
    obs: VisionObservation,
    cmd: MotionCommand,
    points: Optional[np.ndarray],
    step_num: int,
    dry_run: bool,
    valid_count: int,
    sample_count: int,
) -> np.ndarray:
    vis = frame_bgr.copy()
    h, w = vis.shape[:2]

    cv2.line(vis, (w // 2, 0), (w // 2, h), (100, 100, 100), 1)

    if points is not None:
        pts = np.rint(points).astype(np.int32).reshape((-1, 1, 2))
        cv2.polylines(vis, [pts], True, (0, 255, 0), 2)
        center = np.rint(points.mean(axis=0)).astype(int)
        cv2.circle(vis, (int(center[0]), int(center[1])), 5, (0, 255, 255), -1)
        cv2.line(vis, (w // 2, int(center[1])), (int(center[0]), int(center[1])), (0, 255, 255), 2)

    cv2.rectangle(vis, (0, 0), (w, 92), (18, 18, 18), -1)
    mode_tag = "DRY-RUN" if dry_run else "LIVE-ESP32"
    err_str = f"{math.degrees(obs.heading_error_rad):+5.1f} deg" if obs.heading_error_rad is not None else "  N/A  "
    dist_str = f"{obs.distance_m:.2f} m" if obs.distance_m is not None else " N/A "

    line1 = f"[{mode_tag}] Step #{step_num} | t={obs.timestamp_s:5.1f}s | ID:{ta.TARGET_ID} | Burst:{valid_count}/{sample_count}"
    line2 = f"Heading: {err_str} | Dist: {dist_str} | Conf: {obs.confidence:.2f}"
    line3 = f"State: {cmd.state} -> Action: {cmd.action} (cycles={cmd.cycles}) | {cmd.reason}"

    color_state = (0, 255, 0) if cmd.state in ("APPROACH", "STOP") else (0, 200, 255)
    if cmd.state == "TARGET_LOST":
        color_state = (0, 80, 255)

    cv2.putText(vis, line1, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1, cv2.LINE_AA)
    cv2.putText(vis, line2, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(vis, line3, (10, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color_state, 2, cv2.LINE_AA)
    return vis


# -----------------------------
# 3. CLI & Main Stop-and-Look Loop
# -----------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Sesame See(d) Integrated Closed-Loop Runner")
    # Camera & vision (defaults pulled directly from target_acquisition.py)
    p.add_argument("--camera-backend", choices=["opencv", "picamera2"], default="opencv")
    p.add_argument(
        "--source",
        default=str(ta.CAMERA_INDEX),
        help="Camera index (0) or stream URL (default from target_acquisition.py)",
    )
    p.add_argument(
        "--calib",
        type=Path,
        default=ta.CALIBRATION_PATH,
        help="Path to camera_calibration.json",
    )
    p.add_argument("--tag-size-m", type=float, default=ta.TAG_SIZE_M, help="Outer black tag side length in meters")
    p.add_argument("--tag-id", type=int, default=ta.TARGET_ID, help="AprilTag ID to track")

    # Control & ESP32
    p.add_argument("--esp-url", default="http://192.168.4.1", help="ESP32 Wi-Fi AP URL")
    p.add_argument("--dry-run", action="store_true", help="Run vision + controller without sending to ESP32")
    p.add_argument("--target-dist", type=float, default=0.40, help="Target stopping distance in meters")
    p.add_argument("--min-confidence", type=float, default=0.50, help="Minimum confidence threshold (0-1)")
    p.add_argument("--align-enter-deg", type=float, default=8.0, help="Heading error threshold to enter ALIGN")
    p.add_argument("--align-exit-deg", type=float, default=5.0, help="Heading error threshold to exit ALIGN")
    p.add_argument("--flip-heading", action="store_true", help="Invert heading sign if robot turns away from tag")
    p.add_argument("--enable-search", action="store_true", help="Turn toward last seen side on target loss")
    p.add_argument("--samples-per-step", type=int, default=3, help="Fresh stationary frames averaged per step")
    p.add_argument("--settle-s", type=float, default=0.35, help="Chassis vibration settle delay after move")
    p.add_argument("--max-steps", type=int, default=60, help="Hard safety cap on total control steps")
    p.add_argument("--keep-running-at-goal", action="store_true", help="Do not exit immediately on STOP goal")

    # Output & display
    p.add_argument("--log-dir", type=Path, default=SCRIPT_DIR / "logs")
    p.add_argument("--trial-name", default=None, help="Optional filename prefix for trial logs/video")
    p.add_argument("--record-video", action="store_true", help="Save annotated MP4 video for demo/slides")
    p.add_argument("--headless", action="store_true", help="Disable OpenCV preview window (use over SSH)")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    # Apply any CLI overrides to target_acquisition before initializing its cached pipeline
    ta.CALIBRATION_PATH = args.calib.resolve()
    ta.TAG_SIZE_M = args.tag_size_m
    ta.TARGET_ID = args.tag_id
    ta._pipeline.cache_clear()
    _, _, _, cal_size = ta._pipeline()
    fw, fh = cal_size
    print(
        f"Loaded calibration ({fw}x{fh}) from {ta.CALIBRATION_PATH} | "
        f"Tracking AprilTag ID {ta.TARGET_ID} ({ta.TAG_SIZE_M:.3f} m)"
    )

    args.log_dir.mkdir(parents=True, exist_ok=True)
    stamp = args.trial_name or datetime.now().strftime("trial_%Y%m%d_%H%M%S")
    csv_path = args.log_dir / f"{stamp}.csv"
    jsonl_path = args.log_dir / f"{stamp}_observations.jsonl"
    video_path = args.log_dir / f"{stamp}_overlay.mp4"

    stop_requested = False

    def _handle_sig(_signum, _frame):
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)

    cam = LiveCameraReader(args.camera_backend, args.source, cal_size)
    cam.start()

    esp: Optional[Esp32Client] = None
    writer: Optional[cv2.VideoWriter] = None

    cfg = ControllerConfig(
        positive_heading_is_right=not args.flip_heading,
        min_confidence=args.min_confidence,
        # Burst median is already computed per stationary step; filter_window=1 avoids mixing pre-move poses
        filter_window=1,
        target_distance_m=args.target_dist,
        align_enter_rad=math.radians(args.align_enter_deg),
        align_exit_rad=math.radians(args.align_exit_deg),
        enable_search_turn=args.enable_search,
    )
    ctrl = VisionController(cfg)

    try:
        # Verify stream is live before powering motors
        _, _, last_seq = cam.read_fresh(after_ts=time.monotonic(), timeout_s=5.0)
        print(f"Camera stream online ({args.source}).")

        if not args.dry_run:
            esp = Esp32Client(base_url=args.esp_url, settle_s=args.settle_s)
            print(f"Connected to ESP32 ({args.esp_url}) -> STAND")
            esp.send_and_wait(MotionCommand(action="STAND", seq=0, face="stand"))
        else:
            print("Running in --dry-run mode (ESP32 commands disabled).")

        if args.record_video:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(video_path), fourcc, 5.0, (fw, fh))

        csv_rows = []
        trial_t0 = time.monotonic()

        with jsonl_path.open("w", encoding="utf-8") as jf:
            for step_num in range(1, args.max_steps + 1):
                if stop_requested:
                    break

                # Capture N fresh frames strictly AFTER robot motion + settle finished
                burst_after_ts = time.monotonic()
                burst_valid: list[VisionObservation] = []
                burst_all: list[VisionObservation] = []
                latest_frame: Optional[np.ndarray] = None
                latest_points: Optional[np.ndarray] = None
                live = ta._LiveObservation()  # Reset previous each step so gait motion isn't penalized

                for _ in range(max(1, args.samples_per_step)):
                    frame, cap_ts, last_seq = cam.read_fresh(
                        after_ts=burst_after_ts, last_seq=last_seq, timeout_s=3.0
                    )
                    live.points = None
                    token = ta._live_observation.set(live)
                    try:
                        raw_obs = ta.acquire_target(frame)
                    finally:
                        ta._live_observation.reset(token)

                    rel_ts = cap_ts - trial_t0
                    if raw_obs is None:
                        obs = VisionObservation(rel_ts, False, None, None, 0.0)
                    else:
                        obs = VisionObservation(
                            rel_ts,
                            True,
                            raw_obs.heading_error_rad,
                            raw_obs.distance_m,
                            raw_obs.confidence,
                        )
                        live.previous = raw_obs
                        latest_points = live.points
                        if obs.confidence >= args.min_confidence:
                            burst_valid.append(obs)

                    burst_all.append(obs)
                    jf.write(json.dumps(asdict(obs)) + "\n")
                    latest_frame = frame

                assert latest_frame is not None and burst_all

                # Aggregate stationary burst into one clean observation for the controller
                latest_ts = burst_all[-1].timestamp_s
                if burst_valid:
                    agg_obs = VisionObservation(
                        timestamp_s=latest_ts,
                        detected=True,
                        heading_error_rad=statistics.median(o.heading_error_rad for o in burst_valid),
                        distance_m=statistics.median(o.distance_m for o in burst_valid),
                        confidence=statistics.median(o.confidence for o in burst_valid),
                    )
                else:
                    # Keep highest-confidence raw detection (if any) so logs show why it was gated
                    detected_raw = [o for o in burst_all if o.detected]
                    agg_obs = (
                        max(detected_raw, key=lambda o: o.confidence)
                        if detected_raw
                        else VisionObservation(latest_ts, False, None, None, 0.0)
                    )

                cmd = ctrl.update(agg_obs)

                err_deg = (
                    f"{math.degrees(agg_obs.heading_error_rad):+5.1f}deg"
                    if agg_obs.heading_error_rad is not None
                    else "  None  "
                )
                dist_txt = f"{agg_obs.distance_m:.2f}m" if agg_obs.distance_m is not None else " None "
                print(
                    f"Step {step_num:02d} | t={agg_obs.timestamp_s:5.1f}s | burst={len(burst_valid)}/{len(burst_all)} | "
                    f"err={err_deg} | dist={dist_txt} | conf={agg_obs.confidence:.2f} -> "
                    f"{cmd.state:11s} | {cmd.action:10s} (cycles={cmd.cycles}) [{cmd.reason}]"
                )

                hud = draw_hud(
                    latest_frame,
                    agg_obs,
                    cmd,
                    latest_points,
                    step_num,
                    args.dry_run,
                    len(burst_valid),
                    len(burst_all),
                )
                if writer is not None:
                    writer.write(hud)
                if not args.headless:
                    cv2.imshow("Sesame See(d) Closed-Loop", hud)
                    if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                        print("Quit key pressed -> emergency STOP.")
                        break

                ack_ok = ""
                step_t0 = time.monotonic()
                if esp is not None:
                    try:
                        ack = esp.send_and_wait(cmd)
                        ack_ok = str(ack.get("ack", False))
                    except Exception as exc:
                        print(f"[ERROR] ESP32 communication failed: {exc}")
                        esp.emergency_stop()
                        ack_ok = f"error:{exc}"
                        break
                    # Avoid tight polling loops when stationary in SEARCH / TARGET_LOST
                    if cmd.action == "STOP" and cmd.state != State.STOP.value:
                        time.sleep(0.25)
                else:
                    time.sleep(0.15)

                step_elapsed = time.monotonic() - step_t0

                csv_rows.append({
                    "step": step_num,
                    "timestamp_s": round(agg_obs.timestamp_s, 3),
                    "detected": agg_obs.detected,
                    "burst_valid": len(burst_valid),
                    "burst_total": len(burst_all),
                    "tag_id": ta.TARGET_ID,
                    "heading_error_rad": agg_obs.heading_error_rad,
                    "heading_error_deg": (
                        math.degrees(agg_obs.heading_error_rad)
                        if agg_obs.heading_error_rad is not None
                        else None
                    ),
                    "distance_m": agg_obs.distance_m,
                    "confidence": agg_obs.confidence,
                    "state": cmd.state,
                    "action": cmd.action,
                    "cycles": cmd.cycles,
                    "seq": cmd.seq,
                    "reason": cmd.reason,
                    "esp_ack": ack_ok,
                    "step_elapsed_s": round(step_elapsed, 3),
                })

                if cmd.state == State.STOP.value and not args.keep_running_at_goal:
                    print(f"Goal reached at step {step_num} ({cmd.reason}). Trial complete.")
                    break

    finally:
        if esp is not None:
            esp.emergency_stop()
        if writer is not None:
            writer.release()
        cam.close()
        if not args.headless:
            cv2.destroyAllWindows()

        if "csv_rows" in locals() and csv_rows:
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
