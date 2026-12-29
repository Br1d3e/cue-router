import unittest

import numpy as np

from cue_router.core.geometry import HeatmapTarget
from cue_router.planner.planner_evaluation import PlannerEvaluation, evaluate_shot_ease
from cue_router.planner.planner_search import PlannerConfig, PlannerSearch


class PlannerEvaluationTest(unittest.TestCase):
    def test_evaluate_shot_ease_returns_bounded_quality(self):
        score = evaluate_shot_ease(
            cue_ball_pos=(0.4, 1.0),
            target_ball_pos=(0.8, 1.0),
            target_pocket_id="rc",
        )

        self.assertGreater(score, 0.0)
        self.assertLessEqual(score, 1.0)

    def test_blocked_line_of_sight_scores_zero(self):
        score = evaluate_shot_ease(
            cue_ball_pos=(0.3, 1.0),
            target_ball_pos=(0.8, 1.0),
            target_pocket_id="rc",
            obstacles=[(0.55, 1.0)],
        )

        self.assertEqual(score, 0.0)

    def test_cushion_position_is_penalized(self):
        center_score = evaluate_shot_ease(
            cue_ball_pos=(0.4, 1.0),
            target_ball_pos=(0.8, 1.0),
            target_pocket_id="rc",
        )
        rail_score = evaluate_shot_ease(
            cue_ball_pos=(0.04, 1.0),
            target_ball_pos=(0.8, 1.0),
            target_pocket_id="rc",
        )

        self.assertLess(rail_score, center_score)

    def test_heatmap_position_target_interpolates_cell_quality(self):
        heatmap = HeatmapTarget(
            scores=np.asarray(
                [
                    [0.0, 1.0],
                    [1.0, 0.0],
                ],
                dtype=float,
            ),
            table_width=1.0,
            table_length=1.0,
        )

        self.assertAlmostEqual(heatmap.position_quality((0.5, 0.5), position_k=1), 0.5)
        self.assertEqual(heatmap.position_quality((-0.1, 0.5), position_k=1), 0.0)

    def test_shot_ease_grid_matches_scalar_evaluator(self):
        cue_points = [(0.4, 1.0), (0.04, 1.0), (0.5, 0.9), (0.7, 1.3)]
        cue_X = np.asarray([[point[0] for point in cue_points]], dtype=float)
        cue_Y = np.asarray([[point[1] for point in cue_points]], dtype=float)
        target = (0.8, 1.0)
        pocket = "rc"
        obstacles = {"1": target, "3": (0.2, 1.6)}

        grid_scores = PlannerEvaluation.evaluate_shot_ease_grid(
            cue_X,
            cue_Y,
            target,
            pocket,
            obstacles=obstacles,
        )[0]

        for index, cue_point in enumerate(cue_points):
            scalar_score = PlannerEvaluation.evaluate_shot_ease(
                cue_point,
                target,
                pocket,
                obstacles=obstacles,
            )
            self.assertAlmostEqual(grid_scores[index], scalar_score)

    def test_position_grid_matches_scalar_evaluator(self):
        cue_points = [(0.4, 1.0), (0.5, 0.9), (0.7, 1.3), (0.3, 1.7)]
        cue_X = np.asarray([[point[0] for point in cue_points]], dtype=float)
        cue_Y = np.asarray([[point[1] for point in cue_points]], dtype=float)
        target = (0.8, 1.0)
        pocket = "rc"
        obstacles = {"1": target, "3": (0.2, 1.6)}

        grid_scores = PlannerEvaluation.evaluate_position_grid(
            cue_X,
            cue_Y,
            target,
            pocket,
            obstacles=obstacles,
        )[0]

        for index, cue_point in enumerate(cue_points):
            scalar_score = PlannerEvaluation.evaluate_position(
                cue_point,
                target,
                pocket,
                obstacles=obstacles,
            )
            self.assertAlmostEqual(grid_scores[index], scalar_score)

    def test_future_position_value_grid_matches_scalar_evaluator(self):
        searcher = PlannerSearch(PlannerConfig(grid_m=5, grid_n=5))
        cue_points = [(0.3, 1.0), (0.6, 1.2), (0.9, 1.0)]
        cue_X = np.asarray([[point[0] for point in cue_points]], dtype=float)
        cue_Y = np.asarray([[point[1] for point in cue_points]], dtype=float)
        balls = {
            "2": np.asarray((0.4, 1.0), dtype=float),
            "3": np.asarray((0.9, 1.6), dtype=float),
        }
        obstacles = {
            "balls": balls,
            "legal_targets": ["2", "3"],
        }
        target_ball_pos = np.asarray((0.7, 1.0), dtype=float)

        grid_scores = searcher._future_position_value_vectorized(
            cue_X,
            cue_Y,
            target_ball_pos,
            None,
            obstacles=obstacles,
        )[0]

        for index, cue_point in enumerate(cue_points):
            scalar_score = searcher._future_position_value(
                np.asarray(cue_point, dtype=float),
                target_ball_pos,
                None,
                obstacles=obstacles,
            )
            self.assertAlmostEqual(grid_scores[index], scalar_score)


if __name__ == "__main__":
    unittest.main()
