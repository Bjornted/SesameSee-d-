# Sesame — Setup and testing guide

**Goal:** make Sesame detect an AprilTag, turn toward it, walk toward it, and stop at a chosen distance. Follow these steps in order. Do not start autonomous walking until the manual and Wi-Fi movement tests pass.

The ESP32-S2 controls the servos. The Raspberry Pi processes the camera and sends finite movement commands over Wi-Fi. No Bluetooth, router, internet connection during operation, OLED, or IMU is required for this version.

## 1. Set up the ESP32 and servos (no camera or tag needed)

### Wiring

| Connection | Where it goes |
|---|---|
| PCA9685 SDA | S2 Mini GPIO 33 |
| PCA9685 SCL | S2 Mini GPIO 35 |
| PCA9685 VCC (logic) | S2 Mini 3.3 V |
| PCA9685 GND | S2 Mini GND and servo supply GND |
| PCA9685 V+ (servo power) | Separate regulated 5 V supply sized for eight MG90S servos |
| PCA9685 address | 0x40 (default) |

Servo channels must match the following order:

| Channel | Joint |
|---:|---|
| 0 | R1 hip |
| 1 | R2 hip |
| 2 | L1 hip |
| 3 | L2 hip |
| 4 | R4 leg |
| 5 | R3 leg |
| 6 | L3 leg |
| 7 | L4 leg |

**Safety:** disconnect servo power before wiring or uploading. Check polarity before reconnecting; do not reuse a damaged regulator. Do not power eight servos through the ESP32 USB port. Support the robot securely with its feet off the ground for initial tests, keep fingers clear of joints, and keep a physical servo power disconnect within reach. STOP holds the last commanded pose; OFF disables PWM and may let the robot collapse. Neither is an electrical emergency stop.

### Upload the firmware

1. Extract the ZIP. Open `firmware/sesame-firmware-main/sesame-firmware-main.ino` in Arduino IDE.
2. Install the **esp32 by Espressif Systems** board package if needed. Select **LOLIN S2 Mini**, the appropriate USB port, and enable **USB CDC On Boot** if available.
3. In Library Manager install **Adafruit PWM Servo Driver Library** and its dependencies (including Adafruit BusIO). Wire, WiFi and WebServer are supplied with the ESP32 board package. No extra sketch headers are required.
4. Upload. Open Serial Monitor at **115200 baud**, **Newline**. Reconnect servo power only after securing the robot and checking wiring.
5. Look for `SESAME VISION v3` and `Wi-Fi AP: Sesame-Controller | IP: 192.168.4.1`. Boot should not automatically move the servos.

### Test the robot locally

Send these commands **one at a time**, waiting for each to finish:

| Command | Expected result |
|---|---|
| `STATUS` | PCA9685 ACK: YES, Ready: YES |
| `REST` | Eight servos move to 90°; REST COMPLETE |
| `STAND` | Robot moves to standing configuration; STAND commanded |
| `SPEED 600` | Sets a slower nominal gait phase time (600 ms) |
| `STEP` | One forward gait cycle, then standing |
| `STEP LEFT` | One left-turn cycle, then standing |
| `STEP RIGHT` | One right-turn cycle, then standing |
| `STEP BACK` | One backward cycle, then standing |

If a servo binds, buzzes heavily, or moves unexpectedly, stop and disconnect servo power. Check channel order, horn alignment and physical travel. REST assumes horns were installed at 90°. The sketch's `minUs`, `centerUs`, `maxUs`, `trimUs`, and `reverseServo` arrays allow channel-specific correction. Defaults (850/1616/2382 µs) are the earlier mounting calibration, not guaranteed safe limits for every servo. If the driver faults, resolve the cause, send `INIT`, then `REST` and `STAND`. After a STOP during motion, use STAND to recover if safe; after OFF, REST then STAND is needed.

**Pass:** all eight joints respond correctly; one cycle in each direction completes without binding or resetting. Before autonomous operation, verify actual forward/left/right directions on a flat open floor and measure roughly how far/ how many degrees one cycle produces.

## 2. Prepare the Raspberry Pi (still no AprilTag)

Copy the entire `software/` directory from this package onto the Pi. Keep all Python files together. The Pi needs Python, OpenCV with ArUco/ChArUco support, NumPy, and Requests.

While the Pi is still connected to an internet-enabled network, open a terminal inside `software/`. The following assumes Raspberry Pi OS Bookworm or a compatible system:

```bash
sudo apt update
sudo apt install -y python3-venv
# For a Pi CSI ribbon camera only:
sudo apt install -y python3-picamera2

python3 -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Verify imports:

```bash
python -c 'import cv2, numpy, requests; print(cv2.__version__); assert hasattr(cv2.aruco, "CharucoDetector"); print("Dependencies OK")'
```

For a CSI camera, also run `python -c 'from picamera2 import Picamera2; print("Picamera2 OK")'`. If imports fail because of NumPy/OpenCV binary incompatibility or unavailable wheels, resolve the dependency versions for your Pi OS before continuing; do not assume a successful pip install means the camera works. Keep only one OpenCV pip distribution in the environment.

Optional software-only check (uses synthetic observations, no robot required):

```bash
python test_integration.py
```

For every new terminal session, return to `software/` and run `source .venv/bin/activate` again. A local desktop is simplest for camera preview/calibration. For headless use, connect a monitor temporarily for interactive calibration, or provide existing images in Step 5.

## 3. Connect the Pi to the ESP32 Wi-Fi (no AprilTag)

The ESP32 creates its own 2.4 GHz access point automatically when powered on.

| Setting | Value |
|---|---|
| Network name | `Sesame-Controller` |
| Password | `12345678` |
| ESP32 IP address | `192.168.4.1` |
| API base URL | `http://192.168.4.1` |

Join using the Pi desktop Wi-Fi menu, or from the Pi terminal:

```bash
nmcli device wifi connect Sesame-Controller password 12345678
```

The Pi receives its own address automatically. No static IP or data wire is required. If accessing the Pi via SSH on its old Wi-Fi network, changing networks may disconnect SSH; use a local keyboard/display or a separate Ethernet connection. This ESP access point has no internet access. Use a private test network and change `AP_PASS` in the sketch if needed; there is no application-level authentication.

Verify connection from the Pi:

```bash
ping -c 4 192.168.4.1
curl --max-time 3 http://192.168.4.1/api/vision/status
python bench_test.py STATUS
```

You should receive a status dictionary with `protocol: 2`, `pca9685_ready: true`, `outputs_active: true`, `standing: true`, and `busy: false` after local REST/STAND. The boot ID and last sequence number vary. A ping failure alone does not prove HTTP is broken; use the status endpoint as the application-level test.

**Pass:** the status API responds with protocol 2 and the driver is ready. If outputs are inactive, initialize the robot via Serial Monitor first.

## 4. Test Pi-to-ESP32 motion (no AprilTag)

This is the key test before doing any computer vision. Support the robot, confirm REST/STAND were completed, and run each command separately on the Pi. Wait until the previous command returns.

```bash
python bench_test.py STAND --execute
python bench_test.py TURN_LEFT --execute
python bench_test.py TURN_RIGHT --execute
python bench_test.py FORWARD --execute
python bench_test.py BACKWARD --execute
python bench_test.py STATUS
```

Each motion command should return an acknowledgement with `ack: True` and `result: done`. Each gait runs exactly one cycle and returns to standing. Verify the physical direction, not just the acknowledgment. The Pi automatically supplies command sequence/boot IDs and polls until completion; do not try sending a raw movement POST without the completion/lease polling.

To test STOP, in a separate terminal with the same environment activated:

```bash
python bench_test.py STOP
```

You can also send STOP through Serial Monitor. If interrupted mid-motion, recover with `python bench_test.py STAND --execute` (assuming servo outputs are still active) or local REST/STAND as appropriate. Do not start competing movement commands while a gait is running.

**Pass:** Wi-Fi status and all four movement directions work without the camera. A controlled communication-loss test can be done while supported: disconnect Pi Wi-Fi during one finite gait; the ESP's two-second communication lease should cancel unfinished movement. Reconnect, verify status, and recover standing before proceeding. A short gait may finish before the lease expires. Do not rely on this software watchdog as a physical emergency stop.

## 5. Check and calibrate the camera (no navigation AprilTag needed yet)

Mount the camera rigidly, facing forward with minimal tilt relative to the chassis. Calibration must use the same camera mode, focus and resolution as navigation. Default resolution is 640 × 480.

Choose your camera backend once in the Pi terminal:

```bash
# CSI ribbon camera:
CAM=picamera2
# OR for a USB camera, use this instead:
# CAM=opencv
```

USB cameras default to device index `0`; if yours is different add `--source 1` (or the correct device path) consistently to calibration and live commands. The `--source` flag is not used by Picamera2.

Check the camera with no tag in view; this dry run makes no network or motor commands. The tag size here is only a dummy value for this no-tag camera test:

```bash
python run_closed_loop.py --dry-run --camera-backend "$CAM" --tag-size-m 0.10 --max-steps 100
```

Expect a camera window and `det=False` / `STOP`. Press Q or Ctrl+C to exit. A warning about approximate intrinsics is expected before calibration. For SSH without a display, use `--headless`.

### Calibrate the camera with your ChArUco board

The supplied calibration board geometry is already set in `calibrate_camera.py`:

| Parameter | Value |
|---|---|
| Square side | 36.25 mm (0.03625 m) |
| Embedded marker side | 26.5 mm (0.0265 m) |

**You must configure three other values:** horizontal number of squares, vertical number of squares, and the exact ArUco dictionary used to generate the printed board. Count squares, not internal corners or markers. These values were not supplied. The script assumes ChArUco, not a plain checkerboard; confirm your board type. An older print may also need `--legacy-pattern`.

Example ONLY for a 7 × 5 board with DICT_4X4_50 (replace all three values if yours differs):

```bash
python calibrate_camera.py --cols 7 --rows 5 --dictionary DICT_4X4_50 --capture --camera-backend "$CAM" --out calibration.npz
```

Move and tilt the board around the image, including near the edges, with varied distances. Press SPACE to save each sharp image with enough detected corners; capture 20–30 diverse views. Press Q to finish. The script needs at least 10 usable views. It prints the reprojection RMS and writes `calibration.npz` in the current directory. Aim for RMS below 1 pixel and retake poor views if needed. Do not mix images from different camera modes or board geometries in `calibration_images/`.

If you already have suitable images, place them in a separate folder and run the same command without `--capture`, adding `--images path/to/images`. If you already have valid intrinsics for this exact camera configuration, you can use that file instead of recalibrating. Supported formats are NPZ, JSON and OpenCV YAML/XML; NPZ with `K`, `dist` and `image_size` is recommended.

**Pass:** camera preview works, calibration file exists, and the reprojection error is reasonable. No camera calibration coefficients were supplied; the board dimensions alone cannot determine them.

## 6. Test AprilTag detection (motors still not moving)

Use a single navigation AprilTag. Its family must be one of `tag16h5`, `tag25h9`, `tag36h10`, or `tag36h11`. Measure the side of its black outer square (exclude the surrounding white margin). **The 26.5 mm calibration marker does not necessarily equal the navigation AprilTag size.** A larger tag is easier to detect from farther away.

Set these values in the same terminal. The following are examples for a 100 mm tag36h11; replace them with the measured size and actual family:

```bash
TAG_SIZE=0.10
TAG_FAMILY=tag36h11
```

Run a calibrated dry run:

```bash
python run_closed_loop.py --dry-run --camera-backend "$CAM" --calib calibration.npz --tag-size-m "$TAG_SIZE" --tag-family "$TAG_FAMILY" --target-dist 0.40 --keep-running-at-goal --max-steps 300
```

Hold the tag at several measured distances and positions. The program displays the pose-derived heading, range and intended action:

| Tag position | Expected action (no movement in dry run) |
|---|---|
| Left of center, outside turn threshold | TURN_LEFT |
| Right of center, outside turn threshold | TURN_RIGHT |
| Centered and farther than 40 cm | FORWARD |
| At or inside 40 cm | STOP |
| Hidden or invalid detection | STOP |

The heading uses `atan2(tx, tz)` and range uses `hypot(tx, tz)` in the camera frame. Positive heading is right by default. Compare distance with a ruler and confirm the sign by physically moving the tag. Range is not distance from the robot's nose; camera mounting offset and tilt affect it. The first valid detected tag ID is locked for the run; use `--tag-id NUMBER` if selecting a specific ID.

**Pass:** correct tag detection, reasonable distance estimate, correct turn direction, and STOP on tag loss. If any fail, do not enable motion yet. Press Q or Ctrl+C when done.

## 7. First autonomous trial

1. Confirm the Pi is still connected to Sesame Wi-Fi. Make sure the robot is standing and the servo supply is stable.
2. Put the tag within the camera's field of view. Live blind search is disabled: the robot will not wander to find a missing tag.
3. Start with the robot supported, a generous stop distance and a small number of decisions. The program sends STAND at startup, then moves only in bounded commands based on valid observations.

```bash
python run_closed_loop.py --camera-backend "$CAM" --calib calibration.npz --tag-size-m "$TAG_SIZE" --tag-family "$TAG_FAMILY" --target-dist 0.60 --max-steps 3
```

Test the tag to the left, right, centered and out of view. Verify direction and STOP. Once the supported test passes, place the robot on a flat open floor away from edges, people, pets and obstacles. Keep servo power disconnect accessible. Start with a larger stopping distance than the distance traveled in one forward cycle plus the robot's nose offset and a safety margin.

For a longer trial (adjust 0.40 if more clearance is needed):

```bash
python run_closed_loop.py --camera-backend "$CAM" --calib calibration.npz --tag-size-m "$TAG_SIZE" --tag-family "$TAG_FAMILY" --target-dist 0.40 --max-steps 20
```

The Pi takes three stationary frames, estimates the tag pose, turns one gait cycle if not aligned, or walks one cycle if aligned and outside the stop range. It waits for matching motion completion, waits 0.30 s for vibrations to settle, then measures again. It stops issuing movement when the tag is lost and exits when the target distance or maximum decision count is reached. It is not continuous obstacle avoidance: a tag lost during a gait may not be noticed until the gait finishes. Turning angle and forward stride depend on the actual robot. The distance threshold is not a guaranteed final clearance.

Exit using Ctrl+C, or Q/ESC when the camera window is responsive. During motion, use a separate terminal to send `python bench_test.py STOP` if needed. Disconnect servo power immediately if movement becomes unsafe.

## 8. Settings and troubleshooting

| Setting | Default / what to change |
|---|---|
| `SPEED 400` (Serial Monitor) | 400 ms per gait phase; try 600 for slower motion |
| `--target-dist 0.40` | Stop range in meters; increase for early tests |
| `--align-enter-deg 8` | Turn when heading exceeds 8° |
| `--align-exit-deg 5` | Finish alignment inside 5° |
| `--flip-heading` | Reverse left/right command sign only after checking gait directions and camera mounting |
| `--settle-s 0.30` | Increase if motion blur persists |
| `--samples-per-step 3` | Number of stationary samples per decision |
| `--max-steps 20` | Example trial limit (actual default 60) |
| `--headless` | Run without preview window over SSH |
| `--record-video --trial-name trial_01` | Save HUD video and named CSV/JSONL logs under `software/logs/` |

| Symptom | First check |
|---|---|
| Wi-Fi network missing | Correct vision sketch uploaded, ESP powered, AP startup message |
| HTTP unreachable / protocol mismatch | Pi joined Sesame AP, IP correct, matching firmware and Python package |
| `REST` fails / driver not ready | SDA 33, SCL 35, logic VCC, GND, address 0x40, then INIT |
| Driver ready but no servo motion | Separate 5 V servo rail, common ground, PCA9685 OE enabled, REST/STAND |
| ESP resets while walking | Servo supply current capacity, wiring and voltage sag |
| HTTP 409 / robot not standing | Wait for motion to finish or recover with STAND; REST if outputs inactive |
| Camera won't open | Correct backend/source, camera enabled and not used by another process |
| Calibration mismatch | Same image resolution, camera mode and focus as calibration |
| Tag not detected / wrong distance | Family, printed black-square size, lighting, camera calibration |
| Robot oscillates around target | One turn cycle may exceed alignment tolerance; measure turn angle and widen both heading thresholds or tune hip excursions |
| Robot overshoots | Measure forward stride, use larger stopping distance, tune gait excursion |

## 9. Files and implementation notes

| File | Purpose |
|---|---|
| `firmware/sesame-firmware-main/sesame-firmware-main.ino` | Standalone ESP32 firmware, Wi-Fi AP and motion controller |
| `software/bench_test.py` | Test HTTP commands without vision |
| `software/calibrate_camera.py` | Create camera calibration file |
| `software/run_closed_loop.py` | Live AprilTag pose and navigation loop |
| `software/vision_controller.py` | Navigation state machine and HTTP command client |
| `software/test_integration.py` | Host-side software tests |
| `software/requirements.txt` | Python dependencies |

The two original vision-controller copies were identical; this package uses one canonical copy. The standalone firmware preserves the established headless PCA9685 mapping and pulse range rather than the original OLED firmware's wider pulse range. Do not mix this protocol-2 sketch with older vision scripts. HTTP POST `/api/vision` uses form fields `action`, `cycles`, `seq`, `boot_id`. GET `/api/vision/status` reports busy/completion; polling with matching sequence and boot ID renews the two-second lease. A 20-second hard limit also applies. STOP is accepted without IDs. The provided Python scripts handle this automatically. Status confirms completion of commanded trajectories, not measured joint positions.

Host Python and C++ mock tests were performed in the earlier integration. Actual ESP32 compilation, physical Wi-Fi, camera calibration and autonomous movement still require the staged hardware checks above. BNO055 feedback and open-vocabulary object recognition are not implemented in this AprilTag-only package.
