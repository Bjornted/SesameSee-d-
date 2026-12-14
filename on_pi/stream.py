import io
import json
import logging
from contextlib import nullcontext
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Condition, Thread
from time import monotonic

from movement import Movement


DASHBOARD_PATH = Path(__file__).with_name("dashboard.html")
CAMERA_TIMEOUT_S = 2.0


class StreamingOutput(io.BufferedIOBase):
    def __init__(self):
        self._frame = None
        self._sequence = 0
        self._condition = Condition()
        self._finished = False

    def write(self, buf):
        with self._condition:
            self._frame = (monotonic(), bytes(buf))
            self._sequence += 1
            self._condition.notify_all()
        return len(buf)

    def wait_for_frame(self, previous_sequence=0, *, timeout=None):
        with self._condition:
            ready = self._condition.wait_for(
                lambda: self._finished or self._sequence != previous_sequence,
                timeout=timeout,
            )
            if not ready:
                raise TimeoutError("Camera stopped delivering frames.")
            return self._sequence, None if self._finished else self._frame

    def finish(self):
        with self._condition:
            self._finished = True
            self._condition.notify_all()


def stream_detection(raw_output, detection_output, preview, movement):
    error = None
    try:
        import cv2
        import numpy as np

        sequence, sample = raw_output.wait_for_frame(timeout=CAMERA_TIMEOUT_S)
        while sample is not None:
            timestamp, jpeg = sample
            frame = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
            if frame is not None:
                previous_measurement = preview.measurement
                display = preview.render(frame)
                if preview.measurement is not previous_measurement:
                    _, observation = preview.measurement
                    if observation is not None:
                        observation = replace(observation, timestamp_s=timestamp)
                    movement.observe(timestamp, observation)
                if display is not None:
                    ok, encoded = cv2.imencode(".jpg", display)
                    if ok:
                        detection_output.write(encoded)
            else:
                movement.observe(timestamp, None)
            sequence, sample = raw_output.wait_for_frame(sequence, timeout=CAMERA_TIMEOUT_S)
    except Exception as exc:
        error = f"Detection stream stopped: {exc}"
        logging.exception("Detection stream stopped")
    finally:
        movement.camera_stopped(error)
        detection_output.finish()


class StreamingHandler(BaseHTTPRequestHandler):
    def _send(self, status, content_type, body):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status, body):
        self._send(status, "application/json", json.dumps(body).encode("utf-8"))

    def do_POST(self):
        if self.path not in ("/api/movement", "/api/initialize"):
            self.send_error(404)
            return
        if self.headers.get_content_type() != "application/json":
            self._json(415, {"error": "Expected application/json."})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 256:
                raise ValueError
            self.connection.settimeout(3)
            payload = json.loads(self.rfile.read(length))
            if not isinstance(payload, dict):
                raise ValueError
            if self.path == "/api/movement" and type(payload.get("enabled")) is not bool:
                raise ValueError
            if self.path == "/api/initialize" and payload:
                raise ValueError
        except (ValueError, TimeoutError):
            self._json(400, {"error": "Invalid control request."})
            return

        try:
            if self.path == "/api/initialize":
                self.server.movement.request_initialization()
            else:
                self.server.movement.set_enabled(payload["enabled"])
        except RuntimeError as error:
            self._json(409, {"error": str(error)})
            return
        self._json(202 if self.path == "/api/initialize" else 200, self.server.movement.snapshot())

    def do_GET(self):
        if self.path == "/":
            self._send(200, "text/html; charset=utf-8", DASHBOARD_PATH.read_bytes())
            return
        if self.path == "/api/control":
            self._json(200, self.server.movement.snapshot())
            return
        output = self.server.streams.get(self.path)
        if output is None:
            self.send_error(404)
            return

        try:
            sequence, sample = output.wait_for_frame()
            if sample is None:
                self.send_error(503, "Stream unavailable")
                return

            self.send_response(200)
            self.send_header("Cache-Control", "no-cache")
            self.send_header(
                "Content-Type",
                "multipart/x-mixed-replace; boundary=FRAME"
            )
            self.end_headers()

            while sample is not None:
                _, frame = sample
                self.wfile.write(b"--FRAME\r\n")
                self.wfile.write(b"Content-Type: image/jpeg\r\n")
                self.wfile.write(
                    f"Content-Length: {len(frame)}\r\n\r\n".encode()
                )
                self.wfile.write(frame)
                self.wfile.write(b"\r\n")
                sequence, sample = output.wait_for_frame(sequence)
        except ConnectionError:
            pass


def serve(esp32_ip, settings, settle_s):
    from picamera2 import Picamera2
    from picamera2.encoders import JpegEncoder
    from picamera2.outputs import FileOutput
    from target_acquisition import LivePreview

    esp = None
    if esp32_ip.strip():
        from esp32 import Esp32Client

        esp = Esp32Client(base_url=f"http://{esp32_ip.strip()}", settle_s=settle_s)

    preview = LivePreview()
    movement = Movement(esp, settings)
    raw_output = StreamingOutput()
    detection_output = StreamingOutput()
    detector = Thread(
        target=stream_detection,
        args=(raw_output, detection_output, preview, movement),
        name="AprilTag detection stream",
    )
    worker = Thread(target=movement.run, name="ESP32 movement")
    session = esp.session if esp is not None else nullcontext()
    with session, Picamera2() as camera, ThreadingHTTPServer(
        ("0.0.0.0", 8000), StreamingHandler
    ) as server:
        camera.configure(camera.create_video_configuration(
            main={"size": preview.size},
            controls={"FrameRate": 30},
        ))
        server.streams = {"/stream.mjpg": raw_output, "/detection.mjpg": detection_output}
        server.movement = movement
        camera.start_recording(JpegEncoder(), FileOutput(raw_output))
        try:
            worker.start()
            detector.start()
            print("Camera and gait dashboard on port 8000", flush=True)
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            movement.close()
            raw_output.finish()
            detection_output.finish()
            try:
                camera.stop_recording()
            finally:
                if detector.ident is not None:
                    detector.join()
                if worker.ident is not None:
                    worker.join()


if __name__ == "__main__":
    from main import ESP32_IP, MOTION_SETTLE_S, control_settings

    serve(ESP32_IP, control_settings(), MOTION_SETTLE_S)
