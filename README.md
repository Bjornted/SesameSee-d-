# Sesame

| Directory | What lives there |
| --- | --- |
| [`on_pi/`](on_pi/) | Raspberry Pi deployment with the camera stream, AprilTag detector, gait dashboard, and ESP32 client. |
| [`firmware/`](firmware/) | ESP32 firmware. Open [`Sesame_FineTurn.ino`](firmware/Sesame_FineTurn/Sesame_FineTurn.ino) in Arduino IDE for the LOLIN S2 Mini. |
| [`vision/`](vision/) | Laptop-side camera capture, calibration, and AprilTag development. Start with [`SeeDev.ipynb`](vision/SeeDev.ipynb). |
| [`group_code/`](group_code/) | Yash’s and Neil’s reference implementations, bench tools, and [setup notes](group_code/yash/Sesame_Setup_README.md). |
| `camera_data/` | Local captures and calibration media. The capture script creates this folder, and Git ignores it. |

## Raspberry Pi

Copy the contents of `on_pi/` to `/home/pi/Desktop/Sesame`. Set the ESP32 address and movement thresholds in `main.py`. The Pi’s `camera-stream.service` runs `stream.py` and serves the dashboard at `http://raspberrypi.local:8000/`.

## Vision development

From the repository root, run `python vision/target_acquisition.py` to preview detections or `python vision/capture_stills.py` to save frames and video. The [ChArUco board](vision/assets/charuco_5x7.png) uses 36.25 mm squares and 26.5 mm markers. [Sample observations](vision/samples/target_observations.jsonl) are available for offline analysis.
