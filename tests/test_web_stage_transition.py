import asyncio
import inspect
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from nicegui import core, ui

with patch('nicegui.ui.run'):
    from web import app


class StageTransitionTest(unittest.IsolatedAsyncioTestCase):
    async def test_review_next_enters_executor_selection(self):
        with patch.object(core, 'loop', asyncio.get_running_loop()):
            app.page()
            elements = ui.context.client.elements
            upload = next(e for e in elements.values() if isinstance(e, ui.upload))
            callbacks = inspect.getclosurevars(upload._upload_handlers[0]).nonlocals
            state = callbacks['state']
            controls = inspect.getclosurevars(callbacks['next_stage']).nonlocals['render_controls']
            state['stage'] = app.Stage.REVIEW
            state['layout'] = SimpleNamespace(balls_info={'cue': (0.5, 1.0)})
            await controls.refresh()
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
