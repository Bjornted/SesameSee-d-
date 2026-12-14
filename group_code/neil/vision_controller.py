#!/usr/bin/env python3
"""
Sesame See(d) - Vision-to-Gait Controller & ESP32 Wi-Fi Bridge
Supports offline JSONL replay, raised-robot Wi-Fi replay, and live Pi stop-and-look control.
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import math
import statistics
import time
from dataclasses import dataclass, asdict
from enum import Enum
from pathlib import Path
from typing import Deque, Iterator, Optional

try:
    import requests
except ImportError:
    requests = None


# -----------------------------
# 1. Interface Data Structures
# -----------------------------

class State(str, Enum):
    SEARCH = "SEARCH"
    ALIGN = "ALIGN"
    APPROACH = "APPROACH"
    STOP = "STOP"
    TARGET_LOST = "TARGET_LOST"


@dataclass
class TargetObservation:
    timestamp_s: float
    detected: bool
    heading_error_rad: Optional[float]
    distance_m: Optional[float]
    confidence: float


@dataclass
class MotionCommand:
    action: str                # FORWARD, TURN_LEFT, TURN_RIGHT, STOP, STAND
    cycles: int = 0            # Discrete full gait cycles (0 for STOP/STAND)
    duration_ms: int = 0       # Optional fallback if you prefer timed steps
    seq: int = 0
    face: str = ""
    state: str = ""
    reason: str = ""


@dataclass
class ControllerConfig:
    # Sign convention: set False if heading_error_rad > 0 means target is to the LEFT
    positive_heading_is_right: bool = True

    # Validity & filtering thresholds (tuned from test JSONL)
    min_confidence: float = 0.75
    filter_window: int = 3
    lost_timeout_s: float = 0.50          # Ignores single-frame dropouts like t=11.12s
    search_after_lost_s: float = 1.50     # After stopping on loss, optionally begin slow search

    # Alignment hysteresis (radians)
    align_enter_rad: float = 0.14         # ~8.0 deg: enter ALIGN if error exceeds this
    align_exit_rad: float = 0.09          # ~5.2 deg: considered aligned once inside this
    large_turn_rad: float = 0.24          # ~13.8 deg: use 2 turn cycles instead of 1

    # Distance stopping hysteresis (meters)
    target_distance_m: float = 0.40       # Stop at 40 cm
    distance_hysteresis_m: float = 0.05   # Resume approach only if > 0.45 m
    large_step_excess_m: float = 0.40     # Use 2 forward cycles when > 0.80 m away

    # Step sizing (bounded by ESP32 VISION_MAX_CYCLES = 4)
    small_turn_cycles: int = 1
    large_turn_cycles: int = 2
    small_fwd_cycles: int = 1
    large_fwd_cycles: int = 2

    # Behavior on target loss: False = stop safely, True = slow search toward last seen side
    enable_search_turn: bool = False


# -----------------------------
# 2. Core State-Machine Controller
# -----------------------------

class VisionController:
    def __init__(self, cfg: Optional[ControllerConfig] = None):
        self.cfg = cfg or ControllerConfig()
        self.state: State = State.SEARCH
        self.seq: int = 0

        self._heading_buf: Deque[float] = collections.deque(maxlen=self.cfg.filter_window)
        self._dist_buf: Deque[float] = collections.deque(maxlen=self.cfg.filter_window)

        self._last_valid_ts: Optional[float] = None
        self._last_seen_heading: float = 0.0
        self._lost_since_ts: Optional[float] = None

    def _is_valid(self, obs: TargetObservation) -> bool:
        return (
            obs.detected
            and obs.heading_error_rad is not None
            and obs.distance_m is not None
            and math.isfinite(obs.heading_error_rad)
            and math.isfinite(obs.distance_m)
            and obs.confidence >= self.cfg.min_confidence
        )

    def _next_cmd(self, action: str, cycles: int, face: str, reason: str) -> MotionCommand:
        self.seq += 1
        return MotionCommand(
            action=action,
            cycles=cycles,
            seq=self.seq,
            face=face,
            state=self.state.value,
            reason=reason,
        )

    def _turn_action(self, heading_rad: float) -> str:
        target_is_right = (heading_rad > 0) if self.cfg.positive_heading_is_right else (heading_rad < 0)
        return "TURN_RIGHT" if target_is_right else "TURN_LEFT"

    def update(self, obs: TargetObservation) -> MotionCommand:
        ts = obs.timestamp_s

        # 1. Handle invalid / low-confidence / dropped frames
        if not self._is_valid(obs):
            if self._last_valid_ts is None:
                self.state = State.SEARCH
                return self._next_cmd("STOP", 0, "thinking", "no_initial_detection")

            if self._lost_since_ts is None:
                self._lost_since_ts = ts

            time_since_valid = ts - self._last_valid_ts
            if time_since_valid < self.cfg.lost_timeout_s:
                # Hold briefly across single-frame motion blur or dropout
                return self._next_cmd("STOP", 0, "thinking", f"dropout_hold({time_since_valid:.2f}s)")

            self._heading_buf.clear()
            self._dist_buf.clear()

            if self.cfg.enable_search_turn and (ts - self._lost_since_ts) >= self.cfg.search_after_lost_s:
                self.state = State.SEARCH
                search_dir = self._turn_action(self._last_seen_heading)
                return self._next_cmd(search_dir, 1, "confused", "reacquire_search_turn")

            self.state = State.TARGET_LOST
            return self._next_cmd("STOP", 0, "confused", f"target_lost({time_since_valid:.2f}s)")

        # 2. Valid observation: update rolling median filters
        self._last_valid_ts = ts
        self._lost_since_ts = None
        self._heading_buf.append(float(obs.heading_error_rad))
        self._dist_buf.append(float(obs.distance_m))

        heading = statistics.median(self._heading_buf)
        distance = statistics.median(self._dist_buf)
        self._last_seen_heading = heading

        # 3. Distance stopping check (with hysteresis)
        stop_thresh = (
            self.cfg.target_distance_m + self.cfg.distance_hysteresis_m
            if self.state == State.STOP
            else self.cfg.target_distance_m
        )
        if distance <= stop_thresh:
            self.state = State.STOP
            return self._next_cmd("STOP", 0, "happy", f"goal_reached(dist={distance:.2f}m)")

        # 4. Heading alignment check (with hysteresis)
        align_thresh = (
            self.cfg.align_exit_rad
            if self.state == State.ALIGN
            else self.cfg.align_enter_rad
        )
        if abs(heading) > align_thresh:
            self.state = State.ALIGN
            action = self._turn_action(heading)
            cycles = (
                self.cfg.large_turn_cycles
                if abs(heading) >= self.cfg.large_turn_rad
                else self.cfg.small_turn_cycles
            )
            return self._next_cmd(action, cycles, "walk", f"align(err={math.degrees(heading):+.1f}deg)")

        # 5. Aligned and outside target distance -> APPROACH
        self.state = State.APPROACH
        excess_m = distance - self.cfg.target_distance_m
        cycles = (
            self.cfg.large_fwd_cycles
            if excess_m >= self.cfg.large_step_excess_m
            else self.cfg.small_fwd_cycles
        )
        return self._next_cmd(
            "FORWARD",
            cycles,
            "walk",
            f"approach(dist={distance:.2f}m,err={math.degrees(heading):+.1f}deg)",
        )


# -----------------------------
# 3. ESP32 Wi-Fi Client (/api/vision)
# -----------------------------

class Esp32Client:
    def __init__(self, base_url: str = "http://192.168.4.1", settle_s: float = 0.25):
        if requests is None:
            raise RuntimeError("Install requests to talk to the ESP32: pip install requests")
        self.base_url = base_url.rstrip("/")
        self.settle_s = settle_s
        self.session = requests.Session()

    def send_and_wait(self, cmd: MotionCommand, poll_s: float = 0.05, max_wait_s: float = 5.0) -> dict:
        payload = {"action": cmd.action, "seq": cmd.seq}
        if cmd.cycles > 0:
            payload["cycles"] = cmd.cycles
        elif cmd.duration_ms > 0:
            payload["duration_ms"] = cmd.duration_ms
        if cmd.face:
            payload["face"] = cmd.face

        resp = self.session.post(f"{self.base_url}/api/vision", json=payload, timeout=1.0)
        resp.raise_for_status()
        ack = resp.json()

        # Block until ESP32 returns to neutral stand + vibration settles (stop-and-look)
        if cmd.action not in ("STOP", "HEARTBEAT"):
            deadline = time.monotonic() + max_wait_s
            while time.monotonic() < deadline:
                st = self.session.get(f"{self.base_url}/api/vision/status", timeout=0.5).json()
                if not st.get("busy", False):
                    break
                time.sleep(poll_s)
            if self.settle_s > 0:
                time.sleep(self.settle_s)
        return ack

    def emergency_stop(self) -> None:
        try:
            self.session.post(
                f"{self.base_url}/api/vision",
                json={"action": "STOP", "seq": 999999},
                timeout=0.5,
            )
        except Exception:
            pass


# -----------------------------
# 4. JSONL Loader & Replay Runner
# -----------------------------

def load_jsonl(path: Path) -> Iterator[TargetObservation]:
    with path.open("r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, start=1):
            raw = raw.strip()
            if not raw:
                continue
            d = json.loads(raw)
            yield TargetObservation(
                timestamp_s=float(d["timestamp_s"]),
                detected=bool(d["detected"]),
                heading_error_rad=d.get("heading_error_rad"),
                distance_m=d.get("distance_m"),
                confidence=float(d.get("confidence", 0.0)),
            )


def run_replay(
    jsonl_path: Path,
    out_csv: Optional[Path],
    send_esp: bool,
    esp_url: str,
    decision_period_s: float,
    positive_is_right: bool,
) -> None:
    cfg = ControllerConfig(positive_heading_is_right=positive_is_right)
    ctrl = VisionController(cfg)
    esp = Esp32Client(esp_url) if send_esp else None

    if esp:
        print(f"Connecting to ESP32 at {esp_url} -> STAND")
        esp.send_and_wait(MotionCommand(action="STAND", seq=0, face="stand"))

    log_rows = []
    last_sent_ts = -1e9
    last_state_action = None

    try:
        for obs in load_jsonl(jsonl_path):
            cmd = ctrl.update(obs)
            state_action = (cmd.state, cmd.action, cmd.cycles)

            # Log every frame for offline plotting, but only dispatch to ESP32 at discrete intervals
            # or immediately on STOP / state transition
            should_dispatch = (
                (obs.timestamp_s - last_sent_ts >= decision_period_s)
                or (cmd.action == "STOP" and last_state_action != state_action)
            )

            ack_ok = ""
            if should_dispatch:
                last_sent_ts = obs.timestamp_s
                if state_action != last_state_action or send_esp:
                    err_str = (
                        f"{math.degrees(obs.heading_error_rad):+6.1f} deg"
                        if obs.heading_error_rad is not None
                        else "   None  "
                    )
                    dist_str = f"{obs.distance_m:5.2f} m" if obs.distance_m is not None else " None  "
                    print(
                        f"t={obs.timestamp_s:5.2f}s | det={str(obs.detected):5s} | conf={obs.confidence:4.2f} | "
                        f"err={err_str} | dist={dist_str} -> {cmd.state:11s} | "
                        f"{cmd.action:10s} (cycles={cmd.cycles}) [{cmd.reason}]"
                    )
                if esp:
                    ack = esp.send_and_wait(cmd)
                    ack_ok = str(ack.get("ack", False))
                last_state_action = state_action

            log_rows.append({
                **asdict(obs),
                "state": cmd.state,
                "action": cmd.action,
                "cycles": cmd.cycles,
                "seq": cmd.seq,
                "reason": cmd.reason,
                "esp_ack": ack_ok,
            })
    except KeyboardInterrupt:
        print("\nInterrupted — sending emergency STOP.")
    finally:
        if esp:
            esp.emergency_stop()

    if out_csv and log_rows:
        with out_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(log_rows[0].keys()))
            writer.writeheader()
            writer.writerows(log_rows)
        print(f"Saved trial log ({len(log_rows)} rows) to {out_csv}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Sesame See(d) Vision Controller")
    parser.add_argument("--jsonl", type=Path, required=True, help="Path to vision observations JSONL file")
    parser.add_argument("--log-csv", type=Path, default=Path("trial_log.csv"), help="Output CSV trial log")
    parser.add_argument("--send-esp", action="store_true", help="Send commands live to ESP32 over Wi-Fi")
    parser.add_argument("--esp-url", default="http://192.168.4.1", help="ESP32 base URL")
    parser.add_argument("--period", type=float, default=0.5, help="Seconds between command dispatches in replay")
    parser.add_argument(
        "--flip-heading",
        action="store_true",
        help="Flip heading sign convention (use if positive heading_error_rad means target is LEFT)",
    )
    args = parser.parse_args()

    run_replay(
        jsonl_path=args.jsonl,
        out_csv=args.log_csv,
        send_esp=args.send_esp,
        esp_url=args.esp_url,
        decision_period_s=args.period,
        positive_is_right=not args.flip_heading,
    )


if __name__ == "__main__":
    main()
