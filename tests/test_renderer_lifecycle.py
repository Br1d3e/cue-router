import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from web import renderer


class RendererLifecycleTest(unittest.TestCase):
    def test_repeated_renders_release_showbase(self):
        active = False

        def create_stepper():
            nonlocal active
            if active:
                raise RuntimeError('Attempt to spawn multiple ShowBase instances!')
            active = True
            stepper = MagicMock()
            stepper.iterator.return_value = (iter(()), 0)

            def destroy():
                nonlocal active
                active = False

            stepper.destroy.side_effect = destroy
            return stepper

        with tempfile.TemporaryDirectory() as output, \
                patch.object(renderer, 'FrameStepper', side_effect=create_stepper), \
                patch.object(renderer, 'Global', MagicMock()):
            shot = SimpleNamespace(table=SimpleNamespace(w=1.27, l=2.54))
            renderer.render_frames(shot, output)
            renderer.render_frames(shot, output)
            self.assertFalse(active)

    def test_failed_render_releases_showbase(self):
        stepper = MagicMock()
        stepper.iterator.side_effect = RuntimeError('render failed')
        with tempfile.TemporaryDirectory() as output, \
                patch.object(renderer, 'FrameStepper', return_value=stepper):
            with self.assertRaisesRegex(RuntimeError, 'render failed'):
                renderer.render_frames(None, output)
        stepper.destroy.assert_called_once()
