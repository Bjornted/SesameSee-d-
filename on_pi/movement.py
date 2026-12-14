"""Coordinate live observations, dashboard controls, and ESP32 commands."""

from collections import deque
from datetime import datetime, timezone
from threading import Condition
from time import monotonic

from controls import control


class DispatchSkipped(Exception):
    """The movement setting changed or the observation expired before dispatch."""


class Movement:
    def __init__(self, esp, settings):
        self._esp = esp
        self._settings = settings
        self._condition = Condition()
        self._enabled = False
        self._closed = False
        self._camera_ready = False
        self._sample = None
        self._generation = 0
        self._init_generation = None
        self._enabled_at = 0.0
        self._stop_pending = False
        self._needs_stop = False
        self._error = None
        self._history = deque(maxlen=100)

    def snapshot(self):
        with self._condition:
            return {
                "enabled": self._enabled,
                "stopping": self._stop_pending,
                "initializing": self._init_generation is not None,
                "configured": self._esp is not None,
                "available": self._esp is not None and self._camera_ready and not self._closed,
                "error": self._error,
                "history": list(self._history),
            }

    def set_enabled(self, enabled):
        with self._condition:
            if not enabled:
                self._disable()
                return
            if self._enabled:
                return
            if self._esp is None:
                raise RuntimeError("Set ESP32_IP in main.py to enable movement.")
            if self._closed or not self._camera_ready:
                raise RuntimeError("Waiting for the detection camera.")
            if self._stop_pending:
                raise RuntimeError("Wait for the current STOP request to finish.")
            if self._init_generation is not None:
                raise RuntimeError("Wait for servo initialization to finish.")
            self._enabled = True
            self._generation += 1
            self._enabled_at = monotonic()
            self._error = None
            self._condition.notify_all()

    def request_initialization(self):
        with self._condition:
            if self._esp is None or self._closed:
                raise RuntimeError("ESP32 control is unavailable.")
            if self._enabled:
                raise RuntimeError("Disable movement before initializing the servos.")
            if self._stop_pending or self._init_generation is not None:
                raise RuntimeError("Wait for the current command to finish.")
            self._generation += 1
            self._init_generation = self._generation
            self._error = None
            self._condition.notify_all()

    def observe(self, timestamp, observation):
        with self._condition:
            self._camera_ready = True
            self._sample = (timestamp, observation)
            self._condition.notify_all()

    def camera_stopped(self, error=None):
        with self._condition:
            self._camera_ready = False
            if error:
                self._error = error
            self._disable()

    def close(self):
        with self._condition:
            self._closed = True
            self._disable()

    def _disable(self):
        self._enabled = False
        self._generation += 1
        self._stop_pending |= self._needs_stop
        self._condition.notify_all()

    def _post(self, payload):
        # Hold the condition lock through motion POSTs to serialize them with disabling.
        action = payload["action"]
        entry = {
            "time": datetime.now(timezone.utc).isoformat(),
            "action": action,
            "sequence": payload.get("seq"),
        }
        if action != "STOP":
            self._needs_stop = True
        try:
            ack = self._esp.post_action(payload)
        except Exception as error:
            self._history.appendleft({**entry, "result": "Failed", "detail": str(error)})
            raise
        self._history.appendleft({**entry, "result": "Acknowledged", "detail": ""})
        if action == "STOP":
            self._needs_stop = False
        return ack

    def _dispatch(self, payload, generation, timestamp=None):
        with self._condition:
            if (
                generation != self._generation
                or (
                    timestamp is not None
                    and (
                        not self._enabled
                        or (
                            payload["action"] != "STOP"
                            and monotonic() - timestamp > self._settings.max_observation_age_s
                        )
                    )
                )
            ):
                raise DispatchSkipped
            return self._post(payload)

    def _cancelled(self, generation):
        with self._condition:
            return self._generation != generation

    def _command_failed(self, error):
        with self._condition:
            self._error = str(error)
            self._disable()

    def _initialize(self, generation):
        try:
            for action in ("REST", "STAND"):
                if self._cancelled(generation):
                    break
                self._esp.send_and_wait(
                    action,
                    dispatch=lambda payload: self._dispatch(payload, generation),
                    cancelled=lambda: self._cancelled(generation),
                )
        except DispatchSkipped:
            pass
        except Exception as error:
            self._command_failed(error)
        finally:
            with self._condition:
                self._init_generation = None

    def run(self):
        after = 0.0
        last_generation = None
        previous_command = None
        while True:
            with self._condition:
                self._condition.wait_for(
                    lambda: self._closed or self._stop_pending or self._init_generation is not None or (
                        self._enabled and self._sample is not None
                        and self._sample[0] > max(after, self._enabled_at)
                    )
                )
                if self._stop_pending:
                    try:
                        self._post({"action": "STOP"})
                    except Exception as error:
                        self._error = f"STOP failed: {error}"
                    finally:
                        self._stop_pending = False
                    continue
                if self._closed:
                    return
                initialization = self._init_generation
                if initialization is None:
                    timestamp, observation = self._sample
                    generation = self._generation
                    needs_stop = self._needs_stop

            if initialization is not None:
                self._initialize(initialization)
                after = monotonic()
                continue

            after = timestamp
            if last_generation != generation:
                previous_command = None
                last_generation = generation
            try:
                action = control(
                    observation, previous_command=previous_command, settings=self._settings
                )
                if action == "STOP" and not needs_stop:
                    previous_command = action
                    continue
                self._esp.send_and_wait(
                    action,
                    dispatch=lambda payload: self._dispatch(payload, generation, timestamp),
                    cancelled=lambda: self._cancelled(generation),
                )
            except DispatchSkipped:
                continue
            except Exception as error:
                self._command_failed(error)
            else:
                # Discard frames captured while the preceding gait was running or settling.
                after = monotonic()
                previous_command = action
