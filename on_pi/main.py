"""Settings and entry point for the Pi camera and gait dashboard."""

from controls import ControlSettings


# DEFINE: ESP32 address on the local network, without http://
ESP32_IP = ""
# DEFINE: tune these in degrees using the angle of one turn cycle.
TURN_ENTER_DEG = 12.0
TURN_EXIT_DEG = 7.0
POSITIVE_HEADING_IS_RIGHT = True
# DEFINE: tune the stopping distance against the measured stride and camera offset.
STOP_DISTANCE_M = 0.60
RESUME_MARGIN_M = 0.05
MIN_CONFIDENCE = 0.50
MAX_OBSERVATION_AGE_S = 0.40
MOTION_SETTLE_S = 0.30


def control_settings() -> ControlSettings:
    return ControlSettings(
        turn_enter_deg=TURN_ENTER_DEG,
        turn_exit_deg=TURN_EXIT_DEG,
        positive_heading_is_right=POSITIVE_HEADING_IS_RIGHT,
        stop_distance_m=STOP_DISTANCE_M,
        resume_margin_m=RESUME_MARGIN_M,
        min_confidence=MIN_CONFIDENCE,
        max_observation_age_s=MAX_OBSERVATION_AGE_S,
    )


def main() -> None:
    from stream import serve

    serve(ESP32_IP, control_settings(), MOTION_SETTLE_S)


if __name__ == "__main__":
    main()
