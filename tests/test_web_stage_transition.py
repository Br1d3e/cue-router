import asyncio
import inspect
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import cv2
import numpy as np

from nicegui import Client, core, ui
from table_vision.vision import Detection, ImageState, TableVision

with patch('nicegui.ui.run'):
    from web import app


class FakeVision(TableVision):
    def __init__(self):
        self.fits = []
        self.ball_offset_alpha = 0

    def predict_state(self, image):
        self.image_state = ImageState(image, [Detection(0, 16, 'cue', (4, 4, 6, 6), 1)], {16}, [])
        return self.image_state

    def calibrate_pocket_homography(self, image_state):
        self.fits.append(image_state.image)
        self.H = np.diag([0.1, 0.1, 1.0])
        return self.H, None


class StageTransitionTest(unittest.IsolatedAsyncioTestCase):
    async def test_camera_calibration_requires_confirmation_and_refits_on_drift(self):
        detector = FakeVision()
        image = np.zeros((20, 40, 3), dtype=np.uint8)
        with Client(ui.page('/')), patch.object(core, 'loop', asyncio.get_running_loop()), \
                patch.multiple(app, vision=detector, H=None, calibrated_size=None):
            app.page()
            elements = ui.context.client.elements
            upload = next(e for e in elements.values() if isinstance(e, ui.upload))
            post = inspect.getclosurevars(upload._upload_handlers[0]).nonlocals['post_capture']
            callbacks = inspect.getclosurevars(post).nonlocals
            state = callbacks['state']

            async def confirm():
                button = next(e for e in elements.values()
                              if isinstance(e, ui.button) and e.text == "Confirm layout")
                next(iter(button._event_listeners.values())).handler(None)
                await asyncio.sleep(0)
                await asyncio.sleep(0)
                self.assertEqual(state['stage'], app.Stage.SELECT)

            await post(image, from_camera=True)
            self.assertIsNone(app.H)
            await confirm()
            np.testing.assert_array_equal(app.H, np.diag([0.1, 0.1, 1.0]))
            await post(image, from_camera=True)
            self.assertEqual(len(detector.fits), 1)
            await state['recalibrate']()
            self.assertEqual(state['stage'], app.Stage.MANUAL_POCKETS)
            await state['finish_manual_label']()
            self.assertIs(detector.fits[-1], image)
            self.assertEqual(state['stage'], app.Stage.REVIEW)
            await confirm()
            app.H[0, 2] = 5
            await post(image, from_camera=True)
            self.assertEqual(len(detector.fits), 3)
            self.assertIsNone(app.H)
            await confirm()
            await post(image, from_camera=False)
            self.assertEqual(len(detector.fits), 4)
            self.assertIsNone(state['camera_H'])
            self.assertIsNotNone(app.H)
            await post(image[:, :30], from_camera=True)
            self.assertEqual(len(detector.fits), 5)
            self.assertIsNone(app.H)

            with patch.object(FakeVision, 'calibrate_pocket_homography',
                              lambda self, frame: self.set_homography(np.eye(3))):
                await post(image, from_camera=True)
                self.assertEqual(state['layout'].outside_table, ('cue',))
                await confirm()
                self.assertIsNone(app.H)

    def test_raw_bounds_include_unresolved_balls_before_clamping(self):
        detector = FakeVision()
        state = detector.predict_state(np.zeros((20, 40, 3), dtype=np.uint8))
        state.unresolved_balls = [Detection(1, 0, '8', (7, 7, 9, 9), 1)]
        layout = detector.transform_table_homography(state, H=np.eye(3))
        self.assertEqual(layout.outside_table, ('cue', '8'))
        self.assertLess(layout.balls_info['cue'][0], app.W)

    async def test_preview_resizes_only_the_jpeg(self):
        image = np.zeros((1080, 1920, 3), dtype=np.uint8)
        frame = SimpleNamespace(sequence=1, image=image)
        stream = app.mjpeg_generator(app.CameraPreviewOption(width=640, height=360), SimpleNamespace(preview_frame=lambda: frame))
        packet = await anext(stream)
        await stream.aclose()
        jpeg = packet.split(b'\r\n\r\n', 1)[1]
        decoded = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        self.assertEqual(decoded.shape, (360, 640, 3))
        self.assertEqual(image.shape, (1080, 1920, 3))

    async def test_review_next_enters_executor_selection(self):
        with Client(ui.page('/')), patch.object(core, 'loop', asyncio.get_running_loop()):
            app.page()
            elements = ui.context.client.elements
            upload = next(e for e in elements.values() if isinstance(e, ui.upload))
            on_upload = upload._upload_handlers[0]
            post_capture = inspect.getclosurevars(on_upload).nonlocals['post_capture']
            callbacks = inspect.getclosurevars(post_capture).nonlocals
            state = callbacks['state']
            controls = inspect.getclosurevars(callbacks['next_stage']).nonlocals['render_controls']
            image = np.full((20, 40, 3), (10, 20, 30), dtype=np.uint8)
            data = cv2.imencode('.png', image)[1].tobytes()

            camera = FakeVision()
            camera.H = np.eye(3)
            original = camera.H
            with patch.object(app, 'vision', camera):
                await on_upload(SimpleNamespace(file=SimpleNamespace(read=AsyncMock(return_value=data))))
            self.assertEqual(state['stage'], app.Stage.REVIEW)
            self.assertTrue(state['review_background'].startswith('data:image/jpeg'))
            self.assertEqual(state['captured_image'].getpixel((0, 0)), (30, 20, 10))
            self.assertIs(camera.H, original)
            button = next(e for e in controls.targets[0].container.descendants()
                          if isinstance(e, ui.button) and e.text == 'Confirm layout')
            listener = next(iter(button._event_listeners.values()))
            listener.handler(None)
            # Let NiceGUI's scheduled refresh run, just as it does after a click.
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            labels = [e.text for e in elements.values() if isinstance(e, ui.label)]
            has_captured_image = any(isinstance(e, ui.interactive_image)
                                     for e in controls.targets[0].container.descendants())
            self.assertEqual(
                (state['stage'], has_captured_image, state['selection'],
                 'Executor selection started. Pick a target ball first.' in labels),
                (app.Stage.SELECT, False, 'target_ball', True),
            )


if __name__ == '__main__':
    unittest.main()
