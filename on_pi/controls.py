"""Translate a live AprilTag observation into one ESP32 vision action."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite, pi, radians
from time import monotonic
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from target_observation import TargetObservation


@dataclass(frozen=True)
class ControlSettings:
    turn_enter_deg: float = 12.0
    turn_exit_deg: float = 7.0
    positive_heading_is_right: bool = True
    stop_distance_m: float = 0.60
    resume_margin_m: float = 0.05
    min_confidence: float = 0.50
    max_observation_age_s: float = 0.40

    def __post_init__(self) -> None:
        if not 0 <= self.turn_exit_deg < self.turn_enter_deg < 90:
            raise ValueError("Turn thresholds must satisfy 0 <= exit < enter < 90 degrees")
        if not 0 < self.stop_distance_m < float("inf"):
            raise ValueError("Stop distance must be finite and positive")
        if not 0 <= self.resume_margin_m < float("inf"):
            raise ValueError("Resume margin must be finite and nonnegative")
        if not 0 <= self.min_confidence <= 1:
            raise ValueError("Minimum confidence must be between 0 and 1")
        if not 0 < self.max_observation_age_s < float("inf"):
            raise ValueError("Observation age limit must be finite and positive")


def control(
    observation: TargetObservation | None,
    *,
    previous_command: str | None = None,
    settings: ControlSettings = ControlSettings(),
) -> str:
    """Return STOP, FORWARD, TURN_LEFT, or TURN_RIGHT.

    Pass the last completed command to retain heading and distance hysteresis.
    Observation timestamps use the same monotonic clock as this function.
    """
    if observation is None or not observation.detected:
        return "STOP"

    heading = observation.heading_error_rad
    distance = observation.distance_m
    age = monotonic() - observation.timestamp_s
    if (
        not 0 <= age <= settings.max_observation_age_s
        or not settings.min_confidence <= observation.confidence <= 1
        or heading is None or not -pi / 2 < heading < pi / 2
        or distance is None or not isfinite(distance) or distance <= 0
    ):
        return "STOP"

    stop_distance = settings.stop_distance_m
    if previous_command in (None, "STOP"):
        stop_distance += settings.resume_margin_m
    if distance <= stop_distance:
        return "STOP"

    target_is_right = (heading > 0) == settings.positive_heading_is_right
    turn = "TURN_RIGHT" if target_is_right else "TURN_LEFT"
    # Continue a turn down to the smaller threshold only on the same side.
    # After crossing the centre, require the larger threshold before reversing.
    threshold = settings.turn_exit_deg if previous_command == turn else settings.turn_enter_deg
    if abs(heading) > radians(threshold):
        return turn
    return "FORWARD"
