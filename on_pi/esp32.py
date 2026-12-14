"""HTTP client for the ESP32's protocol 2 vision endpoint."""

from collections.abc import Callable
from time import monotonic, sleep

import requests


HTTP_TIMEOUT = (0.5, 0.8)  # Connect and read timeouts, in seconds.
POLL_INTERVAL_S = 0.10
MOTION_TIMEOUT_S = 19.0
GAIT_ACTIONS = {"FORWARD", "TURN_LEFT", "TURN_RIGHT"}
POSE_ACTIONS = {"REST", "STAND"}


class Esp32Client:
    def __init__(self, base_url: str, settle_s: float = 0.30) -> None:
        self.command_url = f"{base_url.rstrip('/')}/api/vision"
        self.settle_s = settle_s
        self.session = requests.Session()
        self.session.trust_env = False  # Connect directly on the local network.
        self.boot_id = None
        self.seq = 0

    def _status(self, *, renew_lease: bool = False, allow_new_boot: bool = False) -> dict:
        params = {"seq": self.seq, "boot_id": self.boot_id} if renew_lease else {}
        response = self.session.get(
            f"{self.command_url}/status", params=params, timeout=HTTP_TIMEOUT
        )
        response.raise_for_status()
        status = response.json()
        if status.get("protocol") != 2:
            raise RuntimeError("The ESP32 must run vision protocol 2")
        if not allow_new_boot and self.boot_id is not None and status.get("boot_id") != self.boot_id:
            raise RuntimeError("ESP32 rebooted. Reinitialize the robot before continuing.")
        return status

    def post_action(self, payload: dict) -> dict:
        response = self.session.post(self.command_url, data=payload, timeout=HTTP_TIMEOUT)
        response.raise_for_status()
        ack = response.json()
        if not ack.get("ack"):
            raise RuntimeError(f"ESP32 rejected {payload['action']}: {ack}")
        return ack

    def send_and_wait(
        self,
        action: str,
        *,
        dispatch: Callable[[dict], dict] | None = None,
        cancelled: Callable[[], bool] | None = None,
    ) -> None:
        """Send STOP immediately or wait for a pose or gait to finish and settle."""
        post = self.post_action if dispatch is None else dispatch
        if action == "STOP":
            post({"action": action})
            return
        if action not in GAIT_ACTIONS and action not in POSE_ACTIONS:
            raise ValueError(f"Unknown action: {action}")

        is_rest = action == "REST"
        is_gait = action in GAIT_ACTIONS
        # Explicit initialization can recover after an ESP32 reboot. Polling
        # and other commands still require the same boot ID.
        status = self._status(allow_new_boot=is_rest)
        if is_rest and not status.get("rest_supported"):
            raise RuntimeError("Install ESP32 firmware with HTTP REST support to initialize from the dashboard.")
        if status.get("busy"):
            raise RuntimeError("Robot is busy. Wait for the current command to finish.")
        if not status.get("pca9685_ready"):
            raise RuntimeError("Servo driver is unavailable. Check it and use serial INIT.")
        if not is_rest and not status.get("outputs_active"):
            raise RuntimeError("Servo outputs are inactive. Initialize servos first.")
        if is_gait and not status.get("standing"):
            raise RuntimeError("Robot must be standing before a gait command")

        if self.boot_id != status["boot_id"]:
            self.seq = 0
        self.boot_id = status["boot_id"]
        self.seq = max(self.seq, int(status["last_seq"])) + 1
        ack = post({
            "action": action,
            "cycles": int(is_gait),
            "seq": self.seq,
            "boot_id": self.boot_id,
        })
        if ack.get("seq") != self.seq or ack.get("boot_id") != self.boot_id:
            raise RuntimeError(f"ESP32 acknowledged a different command: {ack}")

        deadline = monotonic() + MOTION_TIMEOUT_S
        while monotonic() < deadline:
            if cancelled is not None and cancelled():
                return
            status = self._status(renew_lease=True)
            if status.get("last_seq") != self.seq or status.get("action") != action:
                raise RuntimeError(f"ESP32 command was replaced or mismatched: {status}")
            if not status.get("busy"):
                if (
                    status.get("result") != "done"
                    or not status.get("pca9685_ready")
                    or not status.get("outputs_active")
                    or (not is_rest and not status.get("standing"))
                ):
                    raise RuntimeError(f"Motion failed: {status}")
                sleep(self.settle_s)
                return
            sleep(POLL_INTERVAL_S)
        raise TimeoutError("ESP32 did not report motion completion")
