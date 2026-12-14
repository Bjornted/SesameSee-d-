from datetime import datetime
from math import isfinite
from pathlib import Path

import cv2

URL = "http://raspberrypi.local:8000/stream.mjpg"

CAMERA_DATA_DIR = Path(__file__).resolve().parents[1] / "camera_data"
SAVE_DIR = CAMERA_DATA_DIR / "other_images"
VIDEO_DIR = CAMERA_DATA_DIR / "videos"
FALLBACK_FPS = 30.0
SAVE_DIR.mkdir(parents=True, exist_ok=True)

cap = cv2.VideoCapture(URL)

if not cap.isOpened():
    raise RuntimeError("Could not connect to Pi camera")

count = 0
writer = None
video_path = None
video_size = None

print("SPACE: Capture image")
print("R: Start or stop recording")
print("Q: Quit")

try:
    while True:
        ret, frame = cap.read()

        if not ret:
            print("Failed to receive frame")
            break

        height, width = frame.shape[:2]
        if writer is not None and (width, height) != video_size:
            print("Camera resolution changed. Stopping recording.")
            writer.release()
            writer = None
            print(f"Saved {video_path}")

        # Keep the original frame free of text and overlays
        display = frame.copy()

        cv2.putText(
            display,
            f"Images captured: {count}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )
        if writer is not None:
            cv2.putText(
                display, "REC", (10, 60), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (0, 0, 255), 2
            )

        cv2.imshow("Calibration Capture", display)

        key = cv2.waitKey(1) & 0xFF

        if key == ord(" "):
            filename = SAVE_DIR / f"{count:03d}.png"

            while filename.exists():
                count += 1
                filename = SAVE_DIR / f"{count:03d}.png"

            if cv2.imwrite(str(filename), frame):
                print(f"Saved {filename}")
                count += 1

        elif key in (ord("r"), ord("R")):
            if writer is not None:
                writer.release()
                writer = None
                print(f"Saved {video_path}")
            else:
                VIDEO_DIR.mkdir(parents=True, exist_ok=True)
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                video_path = VIDEO_DIR / f"capture_{timestamp}.avi"
                fps = cap.get(cv2.CAP_PROP_FPS)
                if not isfinite(fps) or fps <= 0:
                    fps = FALLBACK_FPS
                video_size = (width, height)
                writer = cv2.VideoWriter(
                    str(video_path), cv2.VideoWriter_fourcc(*"MJPG"), fps, video_size
                )
                if writer.isOpened():
                    print(f"Recording {video_path} at {fps:g} FPS")
                else:
                    writer.release()
                    writer = None
                    print(f"Could not start recording to {video_path}")

        elif key in (ord("q"), ord("Q")):
            break

        if writer is not None:
            writer.write(frame)

finally:
    if writer is not None:
        writer.release()
        print(f"Saved {video_path}")
    cap.release()
    cv2.destroyAllWindows()
