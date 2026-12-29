import unittest

import numpy as np

from cue_router.core.geometry import Geometry, HeatmapTarget
from cue_router.core.table import ChineseTableSpecs
from cue_router.planner.planner_evaluation import (
    PlannerEvaluation,
    ShotOption,
    evaluate_shot_ease,
)
from cue_router.planner.breakout_planner import BreakoutPlanner
from cue_router.planner.planner_search import PlannerSearch, PlannerConfig
from cue_router.planner.planner_search import PlannerContext
from cue_router.planner.position_value_map import ContinuationOption, PositionValueMap
from cue_router.planner.two_ply_search import TwoPlyConfig, TwoPlySearch
from cue_router.planner.problem_ball_profile import ProblemBallAnalyzer
from cue_router.ui.layout import PlannerLayout


class PlannerEvaluationChecks(unittest.TestCase):
    def test_shared_landings_rescore_all_continuations(self):
        from unittest.mock import patch
        from cue_router.planner.position_value_map import ContinuationOption, PositionValueMap

        planner = PlannerSearch()
        balls = {str(i): (0.2 * i, 1.0) for i in range(1, 5)}
        base = np.zeros((24, 60, 30))
        base[0, 50, 24] = 1
        base[1, 10, 5] = 0.9
        candidates = tuple(ContinuationOption(b, p) for b in balls for p in ChineseTableSpecs.POCKET_ID)
        position_map = PositionValueMap(base, candidates)
        grid = position_map.option_heatmap(1)
        landings = np.tile([grid.x_coords[5], grid.y_coords[10]], (10, 1))
        option = ShotOption("1", "rb", grid, 1, score_breakdown={"current_pot_quality": 1})
        with patch("cue_router.planner.planner_search.LandingSimulator.simulate", return_value=landings) as sim:
            result = planner._reevaluate_shot_option(option, balls, position_map, list(balls), None, (0.5, 0.5))
        sim.assert_called_once()
        self.assertNotIn("cue", balls)
        self.assertEqual(result.score_breakdown["intended_next_shots"][0].label(), candidates[1].label())
        self.assertAlmostEqual(result.target_region.scores[10, 5], 0.9)

    def test_landing_samples_start_from_the_same_layout(self):
        from cue_router.planner.landing_simulation import LandingSimulator

        class RepeatedAction(LandingSimulator):
            V_WINDOWS = (2.5, 2.5)
            A_WINDOWS = B_WINDOWS = (0.0,)

        landings = RepeatedAction.simulate(ShotOption("1", "rb", None, 0), {
            "cue": (0.6226075122482306, 1.3573298856831795),
            "1": (0.9010506260206856, 0.6190337506804582),
            "2": (0.43697876973326055, 0.6295808383233537),
            "3": (0.512917800762112, 1.9184349482852479),
        })
        self.assertEqual(landings.shape, (2, 2))
        np.testing.assert_allclose(landings[0], landings[1])

    def assert_direct_feasibility(self, cue, target, pocket, obstacles, feasible):
        scalar = PlannerEvaluation.evaluate_shot_ease(cue, target, pocket, obstacles)
        grid = PlannerEvaluation.evaluate_shot_ease_grid(
            np.asarray([[cue[0]]]), np.asarray([[cue[1]]]), target, pocket, obstacles,
        ).item()
        self.assertEqual(scalar > 0, feasible)
        self.assertEqual(grid > 0, feasible)

    def test_direct_pot_rejects_off_table_ghost_contact(self):
        self.assert_direct_feasibility((0.04, 1.4), (0.03, 1.0), "rb", None, False)

    def test_direct_pot_checks_ghost_path_not_object_center_path(self):
        cue, target, pocket = (0.4, 1.35), (0.8, 1.0), (1.24, 1.0)
        obstacle = (0.75, 0.944)
        self.assertTrue(PlannerEvaluation.has_line_of_sight(cue, target, [obstacle]))
        self.assert_direct_feasibility(cue, target, pocket, [obstacle], False)
        self.assert_direct_feasibility(cue, target, pocket, None, True)

    def test_direct_pot_rejects_initial_ball_overlaps(self):
        target, pocket = (0.8, 1.0), (1.24, 1.0)
        self.assert_direct_feasibility((0.79, 1.0), target, pocket, None, False)
        self.assert_direct_feasibility((0.4, 1.0), target, pocket, [(0.39, 1.0)], False)
        self.assert_direct_feasibility((0.4, 1.0), target, pocket, [(0.4, 1.0)], False)

    def test_direct_pot_rejects_wrong_side_of_contact(self):
        self.assert_direct_feasibility((0.76, 1.06), (0.8, 1.0), (1.24, 1.0), None, False)

    def test_direct_pot_keeps_clear_approach_with_target_in_obstacles(self):
        self.assert_direct_feasibility(
            (0.4, 1.0), (0.8, 1.0), (1.24, 1.0), {"1": (0.8, 1.0)}, True,
        )

    def test_direct_pot_does_not_require_clear_object_center_approach(self):
        cue, target, pocket = (0.4, 1.35), (0.8, 1.0), (1.24, 1.0)
        obstacles = [(0.75, 1.10)]
        self.assertFalse(PlannerEvaluation.has_line_of_sight(cue, target, obstacles))
        self.assert_direct_feasibility(cue, target, pocket, obstacles, True)

    def test_direct_pot_still_rejects_blocked_object_route(self):
        self.assert_direct_feasibility(
            (0.4, 1.0), (0.8, 1.0), (1.24, 1.0), [(1.0, 1.0)], False,
        )

    def test_direct_pot_grid_masks_each_cue_position(self):
        scores = PlannerEvaluation.evaluate_shot_ease_grid(
            np.asarray([[0.4, 0.79, 0.76]]), np.asarray([[1.0, 1.0, 1.06]]),
            (0.8, 1.0), (1.24, 1.0), {"1": (0.8, 1.0)},
        )
        np.testing.assert_array_equal(scores > 0, [[True, False, False]])

    def test_planner_does_not_emit_impossible_contact_option(self):
        planner = PlannerSearch()
        option = planner._build_shot_option(
            np.asarray((0.04, 1.4)), {"1": np.asarray((0.03, 1.0))}, ["1"], "1", "rb",
            value_map=planner._terminal_value_map(),
        )
        self.assertIsNone(option)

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

    def test_cut_angle_prunes_too_thin_candidate(self):
        self.assertFalse(PlannerEvaluation.is_direct_candidate(
            cue_ball_pos=(0.8, 1.0),
            target_ball_pos=(0.4, 1.0),
            target_pocket_id="rc",
            max_cut_angle_deg=85,
        ))

    def test_heatmap_position_target_interpolates_and_masks(self):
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
        self.assertEqual(heatmap.position_quality((0.0, 0.5), position_k=1), 0.0)

    def test_heatmap_uses_legal_ball_center_grid(self):
        heatmap = HeatmapTarget()

        self.assertAlmostEqual(heatmap.x_coords[0], ChineseTableSpecs.BALL_RADIUS)
        self.assertAlmostEqual(heatmap.y_coords[0], ChineseTableSpecs.BALL_RADIUS)
        self.assertAlmostEqual(
            heatmap.x_coords[-1],
            ChineseTableSpecs.TABLE_WIDTH - ChineseTableSpecs.BALL_RADIUS,
        )
        self.assertAlmostEqual(
            heatmap.y_coords[-1],
            ChineseTableSpecs.TABLE_LENGTH - ChineseTableSpecs.BALL_RADIUS,
        )

    def test_heatmap_threshold_and_top_fraction(self):
        heatmap = HeatmapTarget(
            scores=np.asarray(
                [
                    [0.1, 0.5],
                    [0.8, 1.0],
                ],
                dtype=float,
            ),
            table_width=1.0,
            table_length=1.0,
        )

        thresholded = heatmap.thresholded(0.4)
        self.assertEqual(thresholded.scores[0, 0], 0.0)
        self.assertEqual(thresholded.scores[0, 1], 0.5)
        self.assertAlmostEqual(heatmap.mean_top_fraction(0.5), 0.9)

    def test_side_pockets_only_available_for_mid_range_non_cushion_balls(self):
        rail_ball = (ChineseTableSpecs.BALL_RADIUS + 0.01, ChineseTableSpecs.TABLE_LENGTH / 2)
        open_mid_ball = (ChineseTableSpecs.TABLE_WIDTH / 2, ChineseTableSpecs.TABLE_LENGTH / 2)

        self.assertNotIn("lc", PlannerEvaluation.available_pocket_ids_for_target(rail_ball))
        self.assertNotIn("rc", PlannerEvaluation.available_pocket_ids_for_target(rail_ball))
        self.assertIn("lc", PlannerEvaluation.available_pocket_ids_for_target(open_mid_ball))
        self.assertIn("rc", PlannerEvaluation.available_pocket_ids_for_target(open_mid_ball))

    def test_bank_shot_ease_is_capped_and_rail_specific(self):
        cue_xy = (0.9, 1.0)
        target_xy = (0.6, 1.0)
        pocket_id = "rt"

        self.assertFalse(PlannerEvaluation.is_direct_candidate(cue_xy, target_xy, pocket_id, obstacles={}))
        bank_quality = PlannerEvaluation.evaluate_bank_shot_ease(
            cue_xy,
            target_xy,
            pocket_id,
            "left",
            obstacles={},
            cap=0.45,
        )
        bank_phi = Geometry.aim_phi_bank(pocket_id, target_xy, cue_xy, rail="left")

        self.assertGreater(bank_quality, 0.0)
        self.assertLessEqual(bank_quality, 0.45)
        self.assertIsNotNone(bank_phi)

    def test_bank_shot_option_carries_intended_rail_to_search_request(self):
        searcher = PlannerSearch(PlannerConfig(grid_m=5, grid_n=5))
        cue_xy = (0.9, 1.0)
        balls = {"1": PlannerEvaluation._xy((0.6, 1.0))}
        legal_targets = ["1"]
        value_map = searcher._terminal_value_map()

        options = searcher._build_bank_shot_options(
            cue_xy,
            balls,
            legal_targets,
            "1",
            "rt",
            value_map=value_map,
        )

        left_bank = next(option for option in options if option.bank_rail == "left")
        request = left_bank.to_search_request(object())

        self.assertEqual(left_bank.route_type, "bank")
        self.assertEqual(request.route_type, "bank")
        self.assertEqual(request.bank_rail, "left")
        self.assertEqual(left_bank.score_breakdown["bank_rail"], "left")

    def test_planner_search_returns_terminal_option(self):
        searcher = PlannerSearch(PlannerConfig(grid_m=5, grid_n=5))
        options = searcher.search(
            PlannerLayout(cue_ball_pos=(0.4, 1.0), balls_info={"1": (0.8, 1.0)}),
            legal_target_balls=["1"],
        )

        self.assertGreater(len(options), 0)
        self.assertIsInstance(options[0], ShotOption)
        self.assertEqual(options[0].route_type, "direct")
        self.assertIn("current_pot_quality", options[0].score_breakdown)
        self.assertAlmostEqual(
            options[0].score,
            options[0].score_breakdown["base_score"]
            * options[0].score_breakdown["table_simplification_factor"]
            * options[0].score_breakdown["continuity_factor"],
        )

    def test_planner_search_returns_empty_for_missing_legal_targets(self):
        searcher = PlannerSearch(PlannerConfig(grid_m=5, grid_n=5))

        self.assertEqual(
            searcher.search(
                PlannerLayout(cue_ball_pos=(0.4, 1.0), balls_info={"1": (0.8, 1.0)}),
                legal_target_balls=["2"],
            ),
            [],
        )

    def test_planner_search_can_emit_breakout_position_options(self):
        searcher = PlannerSearch(PlannerConfig(
            grid_m=10,
            grid_n=5,
            display_k=12,
            breakout_problem_priority_threshold=0.15,
            breakout_shot_min_geometry_quality=0.01,
        ))
        layout = PlannerLayout(
            cue_ball_pos=(0.5, 1.2),
            balls_info={
                "1": (0.04251769188894927, 0.7582553075666854),
                "2": (0.04251769188894927, 0.6886445291235719),
                "3": (0.75, 1.25),
                "4": (0.9, 1.7),
            },
        )

        options = searcher.search(layout, legal_target_balls=["1", "2", "3", "4"], display_k=12)

        self.assertTrue(any(option.option_family == "breakout_position" for option in options))

    def test_breakout_position_generation_is_not_capped_by_helper_top_k(self):
        balls = {
            "1": (0.04251769188894927, 0.7582553075666854),
            "2": (0.04251769188894927, 0.6886445291235719),
            "3": (0.75, 1.25),
            "4": (0.9, 1.7),
            "5": (0.85, 0.45),
        }
        legal_targets = list(balls)
        profiles = ProblemBallAnalyzer.analyze(balls, legal_targets)
        config = PlannerConfig(
            grid_m=10,
            grid_n=5,
            breakout_problem_priority_threshold=0.15,
            breakout_helper_top_k=1,
            breakout_position_threshold=0.0,
        )
        current_pot_quality = PlannerEvaluation.evaluate_shot_ease(
            (0.5, 1.2),
            balls["5"],
            "rb",
            obstacles=balls,
        )

        options = BreakoutPlanner.build_breakout_position_options(
            (0.5, 1.2),
            balls,
            legal_targets,
            profiles,
            "5",
            "rb",
            current_pot_quality,
            config,
        )
        helper_ids = {
            option.score_breakdown["helper_ball_id"]
            for option in options
        }

        self.assertGreaterEqual(len(helper_ids), 2)

    def test_breakout_geometry_penalizes_long_helper_shot_distance(self):
        balls = {
            "1": (0.8, 1.0),
            "2": (0.95, 1.2),
        }
        near_score = BreakoutPlanner.breakout_geometry_quality(
            (0.45, 1.0),
            balls["1"],
            "rc",
            balls["2"],
            balls,
        )
        far_score = BreakoutPlanner.breakout_geometry_quality(
            (0.05, 1.0),
            balls["1"],
            "rc",
            balls["2"],
            balls,
        )

        self.assertLess(far_score, near_score)

    def test_breakout_route_envelope_downweights_stun_for_straight_shots(self):
        cue_in = np.asarray([1.0, 0.0])
        pot_dir = np.asarray([1.0, 0.0])
        stun_dead_dir = np.asarray([0.0, 1.0])
        follow_dead_dir = np.asarray([1.0, 0.0])

        stun_quality = BreakoutPlanner._breakout_route_quality(
            cue_in,
            pot_dir,
            stun_dead_dir,
            alpha_deg=2.0,
        )
        follow_quality = BreakoutPlanner._breakout_route_quality(
            cue_in,
            pot_dir,
            follow_dead_dir,
            alpha_deg=2.0,
        )

        self.assertLess(stun_quality, follow_quality)
        self.assertAlmostEqual(stun_quality, BreakoutPlanner.DOWNSAMPLED_ROUTE_WEIGHT)

    def test_breakout_route_envelope_downweights_draw_follow_for_thin_shots(self):
        cue_in = np.asarray([1.0, 0.0])
        pot_dir = np.asarray([1.0, 0.0])
        follow_dead_dir = np.asarray([1.0, 0.0])
        stun_follow_dir = np.asarray([1.0, 1.0]) / np.sqrt(2.0)

        follow_quality = BreakoutPlanner._breakout_route_quality(
            cue_in,
            pot_dir,
            follow_dead_dir,
            alpha_deg=70.0,
        )
        stun_follow_quality = BreakoutPlanner._breakout_route_quality(
            cue_in,
            pot_dir,
            stun_follow_dir,
            alpha_deg=70.0,
        )

        self.assertAlmostEqual(follow_quality, BreakoutPlanner.DOWNSAMPLED_ROUTE_WEIGHT)
        self.assertGreater(stun_follow_quality, follow_quality)

    def test_breakout_route_envelope_grid_matches_scalar(self):
        cue_in = np.asarray([1.0, 0.0])
        pot_dir = np.asarray([1.0, 0.0])
        desired_dir = np.asarray([1.0, 1.0]) / np.sqrt(2.0)
        scalar_quality = BreakoutPlanner._breakout_route_quality(
            cue_in,
            pot_dir,
            desired_dir,
            alpha_deg=30.0,
        )
        grid_quality = BreakoutPlanner._breakout_route_quality_grid(
            np.asarray([[1.0]]),
            np.asarray([[0.0]]),
            pot_dir,
            desired_dir,
            np.asarray([[30.0]]),
        )

        self.assertAlmostEqual(grid_quality[0, 0], scalar_quality)

    def test_breakout_shot_distance_quality_penalizes_long_helper_pocket_distance(self):
        short_helper_pocket = BreakoutPlanner._breakout_shot_distance_quality(0.3, 0.8)
        long_helper_pocket = BreakoutPlanner._breakout_shot_distance_quality(0.3, 1.6)
        grid_score = BreakoutPlanner._breakout_shot_distance_quality_grid(
            np.asarray([0.3]),
            1.6,
        )

        self.assertAlmostEqual(short_helper_pocket, 1.0)
        self.assertLess(long_helper_pocket, short_helper_pocket)
        self.assertAlmostEqual(grid_score[0], long_helper_pocket)

    def test_breakout_position_score_uses_multiplicative_priority_factor(self):
        balls = {
            "1": (0.04251769188894927, 0.7582553075666854),
            "2": (0.04251769188894927, 0.6886445291235719),
            "3": (0.75, 1.25),
            "4": (0.9, 1.7),
            "5": (0.85, 0.45),
        }
        legal_targets = list(balls)
        profiles = ProblemBallAnalyzer.analyze(balls, legal_targets)
        config = PlannerConfig(
            grid_m=10,
            grid_n=5,
            breakout_problem_priority_threshold=0.15,
        )
        current_pot_quality = PlannerEvaluation.evaluate_shot_ease(
            (0.5, 1.2),
            balls["5"],
            "rb",
            obstacles=balls,
        )

        options = BreakoutPlanner.build_breakout_position_options(
            (0.5, 1.2),
            balls,
            legal_targets,
            profiles,
            "5",
            "rb",
            current_pot_quality,
            config,
        )
        option = options[0]
        breakdown = option.score_breakdown

        self.assertNotIn("problem_bonus", breakdown)
        self.assertAlmostEqual(
            breakdown["priority_factor"],
            1.0 + config.problem_priority_weight * breakdown["problem_priority"],
        )
        self.assertAlmostEqual(
            option.score,
            breakdown["base_score"]
            * breakdown["priority_factor"]
            * breakdown["table_simplification_factor"],
        )

    def test_position_value_map_prefers_context_matching_continuation(self):
        value_map = PositionValueMap(
            np.asarray(
                [
                    [[0.8, 0.0], [0.0, 0.0]],
                    [[0.7, 0.0], [0.0, 0.0]],
                ],
                dtype=float,
            ),
            candidates=(
                ContinuationOption("1", "lt", score=0.8),
                ContinuationOption("2", "rb", score=0.7),
            ),
            table_width=1.0,
            table_length=1.0,
        )

        _, _, selected = value_map.select_best_target_heatmap(
            top_k=1,
            preferred_options=(ContinuationOption("2", "rb"),),
            preferred_weight=0.25,
        )

        self.assertEqual(selected[0].target_ball_id, "2")
        self.assertEqual(selected[0].target_pocket_id, "rb")

    def test_planner_context_adds_exact_match_continuity_factor(self):
        searcher = PlannerSearch(PlannerConfig(continuity_bonus_weight=0.2))
        context = PlannerContext(
            intended_next_shots=(ContinuationOption("2", "rb"),),
            confidence=0.5,
        )

        matched = searcher._continuity_factor("2", "rb", "direct", None, context)
        mismatched = searcher._continuity_factor("2", "rt", "direct", None, context)

        self.assertAlmostEqual(matched, 1.1)
        self.assertEqual(mismatched, 1.0)

    def test_planner_context_uses_scalar_continuity_config_and_confidence(self):
        config = PlannerConfig()
        option = ShotOption(
            target_ball_id="1",
            target_pocket_id="rc",
            target_region=None,
            score=0.5,
            score_breakdown={
                "future_position_value": np.asarray([0.2, 0.8]),
                "intended_next_shots": (ContinuationOption("2", "rb"),),
            },
        )

        context = PlannerContext.from_option(option)

        self.assertIsInstance(config.continuity_bonus_weight, float)
        self.assertIsInstance(config.continuity_heatmap_bonus_weight, float)
        self.assertAlmostEqual(context.confidence, 0.5)

    def test_two_ply_combined_score_uses_weighted_geometric_mean(self):
        searcher = TwoPlySearch(two_ply_config=TwoPlyConfig(
            plan_weight=0.5,
            execution_weight=0.25,
            two_ply_weight=0.25,
        ))

        score = searcher._combined_score(0.81, 0.64, 0.16)

        self.assertAlmostEqual(score, (0.81 ** 0.5) * (0.64 ** 0.25) * (0.16 ** 0.25))

    def test_two_ply_best_result_accepts_scalar_policy(self):
        policy = object()

        score, best_policy = TwoPlySearch._best_result(0.7, policy)

        self.assertEqual(score, 0.7)
        self.assertIs(best_policy, policy)

    def test_two_ply_excludes_breakout_extra_value(self):
        searcher = TwoPlySearch(two_ply_config=TwoPlyConfig(breakout_two_ply_value=1.0))
        option = ShotOption(
            target_ball_id="1",
            target_pocket_id="rc",
            target_region=None,
            score=0.5,
            option_family="breakout_shot",
        )

        value, candidates, excluded = searcher._two_ply_value(object(), option, ["1"])

        self.assertEqual(value, 1.0)
        self.assertEqual(candidates, ())
        self.assertTrue(excluded)

    def test_table_simplification_factor_rewards_clearing_problem_balls(self):
        searcher = PlannerSearch(PlannerConfig())
        layout = PlannerLayout(
            cue_ball_pos=(0.5, 1.2),
            balls_info={
                "1": (0.04251769188894927, 0.7582553075666854),
                "2": (0.9, 1.4),
            },
        )
        legal_targets = ["1", "2"]
        balls = {
            ball_id: PlannerEvaluation._xy(pos)
            for ball_id, pos in layout.balls_info.items()
        }
        profiles = ProblemBallAnalyzer.analyze(balls, legal_targets)

        problem_factor = searcher._table_simplification_factor("1", legal_targets, profiles)
        easy_factor = searcher._table_simplification_factor("2", legal_targets, profiles)

        self.assertGreater(problem_factor, easy_factor)
        self.assertLessEqual(problem_factor, searcher.config.table_simplification_max)
        self.assertGreaterEqual(easy_factor, searcher.config.table_simplification_min)

    def test_breakout_position_robustness_counts_playable_area(self):
        scores = np.asarray(
            [
                [0.0, 0.2],
                [0.4, 0.1],
            ],
            dtype=float,
        )

        self.assertAlmostEqual(
            BreakoutPlanner._position_robustness(scores, playable_threshold=0.15),
            0.5,
        )

    def test_shot_option_converts_to_search_request_without_owning_shot(self):
        target_region = HeatmapTarget(scores=np.ones((2, 2), dtype=float))
        option = ShotOption(
            target_ball_id="1",
            target_pocket_id="rc",
            target_region=target_region,
            score=0.5,
        )
        shot = object()

        request = option.to_search_request(shot)

        self.assertIs(request.shot, shot)
        self.assertEqual(request.target_ball_id, "1")
        self.assertIs(request.position_target, target_region)


if __name__ == "__main__":
    unittest.main()
