import unittest
from queue import Queue
from threading import Event, Thread
from unittest.mock import patch

import numpy as np

from table_vision.camera_stream import CameraStream


class CameraStreamTest(unittest.TestCase):
    def setUp(self):
        capture = patch("table_vision.camera_stream.cv2.VideoCapture")
        self.cap = capture.start().return_value
        self.addCleanup(capture.stop)
        self.stream = CameraStream()
        self.frames = Queue()
        self.reading = Event()

        def read():
            self.reading.set()
            return self.frames.get(timeout=2)

        self.cap.read.side_effect = read
        self.addCleanup(self.stream.stop)
        self.addCleanup(self.frames.put, (False, None))

    def publish(self, value):
        self.reading.clear()
        self.frames.put((True, np.full((2, 2, 3), value, dtype=np.uint8)))
        self.assertTrue(self.reading.wait(1))

    def test_cached_frame_does_not_satisfy_new_request(self):
        self.stream.start()
        self.assertTrue(self.reading.wait(1))
        self.publish(1)
        with self.assertRaises(TimeoutError):
            self.stream.get_frame(timeout=0)

    def test_snapshot_is_independent(self):
        self.stream.start()
        image = np.ones((2, 2, 3), dtype=np.uint8)
        with self.stream._condition:
            self.frames.put((True, image))
            frame = self.stream.get_frame()
        frame.image[:] = 0
        self.assertTrue(image.all())

    @patch("table_vision.camera_stream.MAX_RETRY", 0)
    def test_disconnect_invalidates_cached_frame(self):
        self.stream.start()
        self.assertTrue(self.reading.wait(1))
        self.publish(1)
        self.frames.put((False, None))
        self.stream._thread.join(timeout=1)
        self.assertTrue(self.stream.is_failed())
        with self.assertRaises(TimeoutError):
            self.stream.get_frame(timeout=0)
        self.cap.release.assert_called_once()

    @patch("table_vision.camera_stream.MAX_RETRY", 0)
    def test_open_exception_survives_fast_start_and_restart(self):
        self.cap.open.side_effect = OSError("open failed")
        self.stream.start()
        self.stream._thread.join(timeout=1)
        with self.assertRaisesRegex(OSError, "open failed"):
            self.stream.get_frame(timeout=0)
        self.cap.release.assert_called_once()
        self.cap.open.side_effect = None
        self.stream.start()
        self.assertTrue(self.reading.wait(1))
        self.assertFalse(self.stream.is_failed())

    def test_stop_wakes_waiter_before_blocked_read_returns(self):
        self.stream.start()
        self.assertTrue(self.reading.wait(1))
        stopper = Thread(target=self.stream.stop)
        try:
            with self.stream._condition:
                stopper.start()
                with self.assertRaises(RuntimeError):
                    self.stream.get_frame(timeout=1)
        finally:
            self.frames.put((False, None))
            stopper.join(timeout=1)
        self.assertFalse(self.stream.is_running())
        self.assertFalse(self.stream.is_failed())

    @patch("table_vision.camera_stream.RETRY_INTERVAL", 0)
    def test_reopen_after_disconnect(self):
        read = self.cap.read.side_effect

        self.cap.read.side_effect = lambda: (False, None) if self.cap.open.call_count == 1 else read()
        self.stream.start()
        self.assertTrue(self.reading.wait(1))
        self.assertEqual(self.cap.open.call_count, 2)
        self.assertEqual(self.cap.release.call_count, 1)
        self.publish(7)
        self.assertEqual(self.stream.latest_frame.image[0, 0, 0], 7)

    @patch("table_vision.camera_stream.RETRY_INTERVAL", 0)
    def test_retry_exhaustion(self):
        self.cap.open.return_value = False
        self.stream.start()
        self.stream._thread.join(1)
        self.assertEqual(self.cap.open.call_count, 6)
        self.assertEqual(self.cap.release.call_count, 6)
        with self.assertRaises(ConnectionError):
            self.stream.get_frame(timeout=0)

    @patch("table_vision.camera_stream.MAX_RETRY", 1)
    @patch("table_vision.camera_stream.RETRY_INTERVAL", 0)
    def test_success_resets_retry_budget(self):
        self.cap.open.side_effect = [False, True, False]
        self.cap.read.side_effect = [(True, np.zeros((2, 2, 3))), (False, None)]
        self.stream.start()
        self.stream._thread.join(1)
        self.assertEqual(self.cap.open.call_count, 3)
        self.assertTrue(self.stream.is_failed())
        self.assertIsNone(self.stream.latest_frame)

    @patch("table_vision.camera_stream.RETRY_INTERVAL", 2)
    def test_stop_interrupts_retry_wait(self):
        self.cap.open.return_value = False
        waiting = Event()
        wait = self.stream._stop_event.wait

        def signal_wait(timeout):
            waiting.set()
            return wait(timeout)

        with patch.object(self.stream._stop_event, "wait", signal_wait):
            self.stream.start()
            self.assertTrue(waiting.wait(1))
            stopper = Thread(target=self.stream.stop)
            stopper.start()
            stopper.join(1)
            self.assertFalse(stopper.is_alive())
            self.assertFalse(self.stream.is_failed())
