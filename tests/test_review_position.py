import unittest
from copy import deepcopy
from unittest.mock import patch

with patch('nicegui.ui.run'):
    from web import app


class ReviewPositionTest(unittest.TestCase):
    def setUp(self):
        self.layout = app.TableLayout(None, {'cue': (.3, .5), '1': (.7, 1.7)},
                                      unresolved_balls_info={'9': (.8, .6)})

    def test_add_keeps_exact_identity(self):
        app.place_review_ball(self.layout, '15', (.6, 1.2))
        self.assertEqual(self.layout.balls_info['15'], (.6, 1.2))
        self.assertIn('15', self.layout.ball_ids)
        self.assertNotIn('15', self.layout.unused_ball_ids)

    def test_move_preserves_identity_and_count(self):
        app.place_review_ball(self.layout, '1', (.6, 1.2), ('balls_info', '1'))
        self.assertEqual(self.layout.balls_info, {'cue': (.3, .5), '1': (.6, 1.2)})

    def test_move_unresolved_does_not_confirm_identity(self):
        app.place_review_ball(self.layout, '9', (.6, 1.2), ('unresolved_balls_info', '9'))
        self.assertEqual(self.layout.unresolved_balls_info['9'], (.6, 1.2))
        self.assertNotIn('9', self.layout.balls_info)

    def test_invalid_placement_does_not_mutate(self):
        for identity, xy in [('1', (.6, 1.2)), ('9', (.6, 1.2)),
                             ('2', (.3, .5)), ('2', (.8, .6)),
                             ('2', (0, 1)), ('2', (app.W, 1)),
                             ('2', (.5, app.L)), ('2', (float('nan'), 1))]:
            with self.subTest(identity=identity, xy=xy):
                before = deepcopy(self.layout)
                with self.assertRaises(ValueError):
                    app.place_review_ball(self.layout, identity, xy)
                self.assertEqual(self.layout, before)

    def test_same_position_move_is_valid(self):
        app.place_review_ball(self.layout, 'cue', (.3, .5), ('balls_info', 'cue'))
        self.assertEqual(self.layout.balls_info['cue'], (.3, .5))

    def test_coordinate_roundtrip(self):
        for xy in [(.3, .5), (.8, 1.8), (app.W / 2, app.L / 2)]:
            app.np.testing.assert_allclose(app.to_table(*app.to_screen(*xy)), xy)


if __name__ == '__main__':
    unittest.main()
