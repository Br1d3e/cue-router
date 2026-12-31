import asyncio
import inspect
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import cv2
import numpy as np

from nicegui import core, ui

with patch('nicegui.ui.run'):
    from web import app


class StageTransitionTest(unittest.IsolatedAsyncioTestCase):
    async def test_preview_resizes_only_the_jpeg(self):
        image = np.zeros((1080, 1920, 3), dtype=np.uint8)
        frame = SimpleNamespace(sequence=1, image=image)
        stream = app.mjpeg_generator(app.CameraPreviewOption(), SimpleNamespace(preview_frame=lambda: frame))
        packet = await anext(stream)
        await stream.aclose()
        jpeg = packet.split(b'\r\n\r\n', 1)[1]
        decoded = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        self.assertEqual(decoded.shape, (360, 640, 3))
        self.assertEqual(image.shape, (1080, 1920, 3))

    async def test_review_next_enters_executor_selection(self):
        with patch.object(core, 'loop', asyncio.get_running_loop()):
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

            class Detector:
                H = np.eye(3)

                def predict_layout(detector, image, preview):
                    self.assertIsNone(detector.H)
                    detector.image_state = SimpleNamespace(image=image)
                    detector.H = np.eye(3)
                    return app.TableLayout(None, {'cue': (0.5, 1.0)})

            camera = Detector()
            with patch.object(app, 'vision', camera):
                await on_upload(SimpleNamespace(file=SimpleNamespace(read=AsyncMock(return_value=data))))
            self.assertEqual(state['stage'], app.Stage.REVIEW)
            self.assertTrue(state['review_background'].startswith('data:image/jpeg'))
            self.assertEqual(state['captured_image'].getpixel((0, 0)), (30, 20, 10))
            self.assertIs(camera.H, Detector.H)
            button = next(e for e in controls.targets[0].container.descendants()
                          if isinstance(e, ui.button) and e.text == 'Next')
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
