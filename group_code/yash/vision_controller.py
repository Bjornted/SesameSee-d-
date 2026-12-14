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
    large_turn_rad: float = 0.24          # ~13.8 deg: threshold for optional larger step

    # Distance stopping hysteresis (meters)
    target_distance_m: float = 0.40       # Stop at 40 cm
    distance_hysteresis_m: float = 0.05   # Resume approach only if > 0.45 m
    large_step_excess_m: float = 0.40     # Threshold for optional larger step

    # Step sizing (bounded by ESP32 max 2; default one cycle)
    small_turn_cycles: int = 1
    large_turn_cycles: int = 1
    small_fwd_cycles: int = 1
    large_fwd_cycles: int = 1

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

    def clear_samples(self) -> None:
        """Do not combine samples from different robot poses."""
        self._heading_buf.clear()
        self._dist_buf.clear()

    def _is_valid(self, obs: TargetObservation) -> bool:
        return (
            obs.detected
            and obs.heading_error_rad is not None
            and obs.distance_m is not None
            and math.isfinite(obs.heading_error_rad)
            and math.isfinite(obs.distance_m)
            and obs.distance_m > 0
            and abs(obs.heading_error_rad) <= math.pi / 2
            and math.isfinite(obs.confidence)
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
    """Protocol 2: form POST, explicit ACK, seq/boot-matched completion + lease."""
    def __init__(self, base_url: str = "http://192.168.4.1", settle_s: float = 0.30):
        if requests is None:
            raise RuntimeError("Install requests: pip install requests")
        self.base_url = base_url.rstrip("/")
        self.settle_s = settle_s
        self.session = requests.Session()
        self.session.trust_env = False  # Local AP, never use a configured HTTP proxy.
        self.boot_id = None
        self.seq = 0

    def status(self, renew=False):
        params = {"seq": self.seq, "boot_id": self.boot_id} if renew else {}
        resp = self.session.get(f"{self.base_url}/api/vision/status", params=params, timeout=(0.5, 0.8))
        resp.raise_for_status()
        st = resp.json()
        if st.get("protocol") != 2:
            raise RuntimeError("Wrong ESP firmware: upload the supplied vision protocol 2 sketch")
        if self.boot_id is not None and st.get("boot_id") != self.boot_id:
            raise RuntimeError("ESP32 rebooted; reinitialize robot before continuing")
        return st

    def send_and_wait(self, cmd: MotionCommand, poll_s: float = 0.10, max_wait_s: float = 19.0) -> dict:
        if cmd.action == "STOP":
            return self.stop()
        if cmd.action not in ("FORWARD", "BACKWARD", "TURN_LEFT", "TURN_RIGHT", "STAND"):
            raise ValueError(f"Unknown action: {cmd.action}")
        if cmd.action != "STAND" and not 1 <= cmd.cycles <= 2:
            raise ValueError("Only one or two finite gait cycles allowed")
        try:
            st = self.status()
            if st.get("busy") or not st.get("pca9685_ready") or not st.get("outputs_active"):
                raise RuntimeError("Robot busy or not ready. Use serial INIT if needed, then REST and STAND.")
            if cmd.action != "STAND" and not st.get("standing"):
                raise RuntimeError("Robot must be standing before gait command")
            self.boot_id = st["boot_id"]
            self.seq = max(self.seq, int(st["last_seq"])) + 1
            payload = {"action": cmd.action, "seq": self.seq, "boot_id": self.boot_id,
                       "cycles": cmd.cycles if cmd.action != "STAND" else 0}
            resp = self.session.post(f"{self.base_url}/api/vision", data=payload, timeout=(0.5, 0.8))
            resp.raise_for_status()
            ack = resp.json()
            if not ack.get("ack") or ack.get("seq") != self.seq or ack.get("boot_id") != self.boot_id:
                raise RuntimeError(f"Invalid command ACK: {ack}")
            deadline = time.monotonic() + max_wait_s
            while time.monotonic() < deadline:
                st = self.status(renew=True)
                if st.get("last_seq") != self.seq or st.get("action") != cmd.action:
                    raise RuntimeError(f"Command replaced or mismatched: {st}")
                if not st.get("busy"):
                    if st.get("result") != "done" or not st.get("standing") or not st.get("pca9685_ready"):
                        raise RuntimeError(f"Motion failed: {st}")
                    time.sleep(self.settle_s)
                    return {**ack, "result": "done", "seq": self.seq}
                time.sleep(poll_s)
            raise TimeoutError("Motion did not report completion")
        except BaseException:
            self.emergency_stop()
            raise

    def stop(self) -> dict:
        resp = self.session.post(f"{self.base_url}/api/vision", data={"action": "STOP"}, timeout=(0.5, 0.8))
        resp.raise_for_status()
        ack = resp.json()
        if not ack.get("ack"):
            raise RuntimeError(f"STOP rejected: {ack}")
        return ack

    def emergency_stop(self) -> None:
        try:
            self.stop()
        except Exception:
            # A lost link independently expires the ESP lease.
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

    log_rows = []
    last_sent_ts = -1e9
    last_state_action = None

    try:
        if esp:
            print(f"Connecting to ESP32 at {esp_url} -> STAND")
            esp.send_and_wait(MotionCommand(action="STAND", seq=0, face="stand"))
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
