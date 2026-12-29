import argparse
import queue
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pooltool as pt

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cue_router.core.geometry import Geometry, Rect
from cue_router.core.request import SearchRequest
from cue_router.core.table import ChineseTableSpecs
from cue_router.executor.action import ShotAction
from cue_router.executor.search_method.elite_search import EliteSearch
from cue_router.executor.search_method.pattern_search import PatternSearch
from cue_router.executor.search_method.stochastic_search import StochasticSearch
from cue_router.executor.shot_evaluation import ShotEvaluation
from cue_router.ui.layout import ExecutorLayout


SENTINEL = object()


def build_search_request():
    layout = ExecutorLayout(
        cue_ball_pos=(0.6226075122482306, 1.3573298856831795),
        target_ball_pos=(0.9010506260206856, 0.6190337506804582),
        target_ball_id="1",
        other_balls_info={
            "2": (0.43697876973326055, 0.6295808383233537),
            "3": (0.512917800762112, 1.9184349482852479),
        },
        target_pocket_id="rb",
        target_region=Rect(
            0.966442569406641,
            0.9924006532389773,
            1.1731654872074029,
            1.258187261839957,
        ),
    )
    cue = pt.Cue(cue_ball_id="cue")
    shot = pt.System(table=ChineseTableSpecs.chinese_table, balls=layout.get_balls(), cue=cue)
    shot.set_ballset(ChineseTableSpecs.ball_set)
    return SearchRequest(
        shot=shot,
        target_ball_id=layout.target_ball_id,
        target_pocket_id=layout.target_pocket_id,
        position_target=layout.target_region,
        route_type=layout.route_type,
    )


def get_aim_phi0(search_request):
    shot = search_request.shot
    target_ball = shot.balls[search_request.target_ball_id]
    cue_ball = shot.balls[shot.cue.cue_ball_id]
    target_ball_pos = target_ball.xyz[:2]
    cue_ball_pos = cue_ball.xyz[:2]
    if search_request.route_type == "bank":
        return Geometry.aim_phi_bank(search_request.target_pocket_id, target_ball_pos, cue_ball_pos)
    return Geometry.aim_phi(search_request.target_pocket_id, target_ball_pos, cue_ball_pos)


def stochastic_policies(search_request, size, seed):
    searcher = StochasticSearch(search_request, seed=seed)
    phi0 = get_aim_phi0(search_request)
    samples = searcher.LHS_5d_samples(size)
    return list(searcher.rough_unique_policies(samples, phi0))


def elite_policies(search_request, size, seed):
    searcher = EliteSearch(search_request, seed=seed)
    phi0 = searcher.get_aim_phi0()
    samples = searcher.rough_unique_samples(searcher.LHS_5d_samples(size))
    return list(searcher.samples_to_policies(samples, phi0))


def pattern_policies(search_request, size):
    phi0 = get_aim_phi0(search_request)
    base = np.asarray((phi0, 2.5, 0.0, 0.0), dtype=float)
    directions = np.asarray(PatternSearch.DIRECTIONS, dtype=float)
    repeated = np.resize(directions, (size, 4))
    actions = base + repeated * PatternSearch.STEP
    valid = (
        ShotAction.valid_V0_mask(actions[:, 1])
        & ShotAction.valid_spin_mask(actions[:, 2:])
    )
    return [
        ShotAction(phi, V0, a, b, route_type=search_request.route_type)
        for phi, V0, a, b in actions[valid]
    ]


def generate_policies(search_request, source, size, seed):
    if source == "stochastic":
        return stochastic_policies(search_request, size, seed)
    if source == "elite":
        return elite_policies(search_request, size, seed)
    if source == "pattern":
        return pattern_policies(search_request, size)
    raise ValueError(f"unknown source: {source!r}")


def evaluate_policy(search_request, policy, evaluator):
    shot = search_request.shot.copy()
    shot.cue.set_state(V0=policy.V0, a=policy.a, b=policy.b, phi=policy.phi, theta=0.0)
    score = evaluator.evaluate_shot_strict(
        shot,
        search_request.target_ball_id,
        search_request.target_pocket_id,
        search_request.position_target,
        route_type=search_request.route_type,
    )
    return score


def simulate_serial(search_request, policies):
    scores = []
    evaluator = ShotEvaluation()
    start = time.perf_counter()
    for policy in policies:
        scores.append(evaluate_policy(search_request, policy, evaluator))
    return np.asarray(scores, dtype=float), time.perf_counter() - start


def simulate_with_parallel_threads(search_request, source, size, seed, threads):
    work_queue = queue.Queue(maxsize=32)
    scores = []
    errors = []
    worker_count = max(1, threads)

    def producer():
        try:
            policies = generate_policies(search_request, source, size, seed)
            scores.extend([np.nan] * len(policies))
            for idx, policy in enumerate(policies):
                work_queue.put((idx, policy))
        except Exception as exc:
            errors.append(("producer", exc))
        finally:
            for _ in range(worker_count):
                work_queue.put(SENTINEL)

    def consumer(worker_idx):
        try:
            evaluator = ShotEvaluation()
            while True:
                item = work_queue.get()
                if item is SENTINEL:
                    break
                idx, policy = item
                scores[idx] = evaluate_policy(search_request, policy, evaluator)
        except Exception as exc:
            errors.append((f"consumer-{worker_idx}", exc))

    start = time.perf_counter()
    producer_thread = threading.Thread(target=producer, name="sample-generator")
    consumer_threads = [
        threading.Thread(target=consumer, args=(idx,), name=f"pt-simulator-{idx}")
        for idx in range(worker_count)
    ]
    producer_thread.start()
    for consumer_thread in consumer_threads:
        consumer_thread.start()
    producer_thread.join()
    for consumer_thread in consumer_threads:
        consumer_thread.join()
    elapsed = time.perf_counter() - start

    if errors:
        name, exc = errors[0]
        raise RuntimeError(f"{name} thread failed") from exc
    return np.asarray(scores, dtype=float), elapsed


def main():
    parser = argparse.ArgumentParser(
        description="Probe whether sample generation can run in one thread while pooltool simulation scores in another."
    )
    parser.add_argument("--source", choices=("stochastic", "elite", "pattern"), default="stochastic")
    parser.add_argument("--size", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()

    search_request = build_search_request()
    serial_policies = generate_policies(search_request, args.source, args.size, args.seed)
    serial_scores, serial_time = simulate_serial(search_request, serial_policies)
    threaded_scores, threaded_time = simulate_with_parallel_threads(
        search_request,
        args.source,
        args.size,
        args.seed,
        args.threads,
    )

    same_len = len(serial_scores) == len(threaded_scores)
    same_scores = same_len and np.allclose(serial_scores, threaded_scores, equal_nan=True)
    print(f"source: {args.source}")
    print(f"requested samples: {args.size}")
    print(f"simulator threads: {max(1, args.threads)}")
    print(f"simulated policies: {len(serial_scores)}")
    print(f"serial time: {serial_time:.4f}s")
    print(f"parallel pipeline time: {threaded_time:.4f}s")
    print(f"same score count: {same_len}")
    print(f"same scores: {same_scores}")
    print(f"serial positive scores: {np.count_nonzero(serial_scores > 0)}")
    print(f"threaded positive scores: {np.count_nonzero(threaded_scores > 0)}")


if __name__ == "__main__":
    main()
