import cv2
from dataclasses import dataclass
import numpy as np
import time
from threading import Thread, Event, Condition


CAMERA_RTSP = "rtsp://127.0.0.1:8554/pocket3"
TIMEOUT_MS = 3000
MAX_RETRY = 5
RETRY_INTERVAL = 1.0


@dataclass
class CameraFrame:
    image: np.ndarray
    sequence: int
    decoded_at: float


def _now():
    return time.monotonic()


class CameraStream:
    def __init__(self, camera_url: str = None):
        if camera_url is None:
            camera_url = CAMERA_RTSP
        self.camera_url = camera_url
        self.latest_frame = None
        self.sequence = 0
        self._stop_event = Event()
        self._thread = None
        self._condition = Condition()
        self._error = None

    def start(self):
        """Start a new camera stream thread"""
        with self._condition:
            if self.is_running():
                return
            self.latest_frame = None
            self._error = None
            self._stop_event.clear()
            self._thread = Thread(target=self._capture_loop)
            self._thread.start()

    def stop(self):
        """Stop the running camera stream thread"""
        with self._condition:
            thread = self._thread
            self._stop_event.set()
            self.latest_frame = None
            self._condition.notify_all()
        if thread is not None:
            thread.join()

    def get_frame(self, timeout: float = 1.0) -> CameraFrame:
        """Return a snapshot of a frame published after this request."""
        with self._condition:
            thread = self._thread
            sequence = self.sequence

            def stopped():
                return thread is None or self._thread is not thread or self._stop_event.is_set()

            if not self._condition.wait_for(
                lambda: (self.latest_frame is not None and self.sequence > sequence)
                or self._error is not None or stopped(),
                timeout=timeout,
            ):
                raise TimeoutError("Timed out waiting for a new camera frame")
            if stopped():
                raise RuntimeError("Camera stream is stopped")
            if self._error is not None:
                raise self._error
            frame = self.latest_frame
        return CameraFrame(frame.image.copy(), frame.sequence, frame.decoded_at)

    def preview_frame(self) -> CameraFrame:
        with self._condition:
            frame = self.latest_frame
        if frame is None:
            raise RuntimeError("Unable to read the latest frame")
        return CameraFrame(frame.image.copy(), frame.sequence, frame.decoded_at)

    def is_failed(self) -> bool:
        with self._condition:
            return self._error is not None

    def is_running(self) -> bool:
        with self._condition:
            return self._thread is not None and self._thread.is_alive()

    def _capture_loop(self):
        """Keep the latest frame and retry consecutive camera failures."""
        retries = 0
        while not self._stop_event.is_set():
            cap = None
            try:
                cap = cv2.VideoCapture()
                if not cap.open(
                    self.camera_url,
                    apiPreference=cv2.CAP_FFMPEG,
                    params=[
                        cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, TIMEOUT_MS,
                        cv2.CAP_PROP_READ_TIMEOUT_MSEC, TIMEOUT_MS,
                    ]
                ):
                    raise ConnectionError("Could not open camera stream")
                while not self._stop_event.is_set():
                    ret, frame = cap.read()
                    if not ret:
                        raise TimeoutError("Camera frame read failed")

                    retries = 0
                    with self._condition:
                        if self._stop_event.is_set():
                            break
                        self.latest_frame = CameraFrame(
                            frame, self.sequence, _now()
                        )
                        self.sequence += 1
                        self._condition.notify_all()
            except Exception as e:
                with self._condition:
                    self.latest_frame = None
                    if self._stop_event.is_set():
                        return
                    if retries >= MAX_RETRY or not isinstance(e, (OSError, cv2.error)):
                        self._error = e
                        self._condition.notify_all()
                        return
                retries += 1
            finally:
                if cap is not None:
                    cap.release()

            if self._stop_event.wait(RETRY_INTERVAL):
                return
