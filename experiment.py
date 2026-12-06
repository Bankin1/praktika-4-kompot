"""Обучение и проверка агента, переливающего компот."""

import argparse
import json
from dataclasses import asdict, dataclass
from math import exp
from pathlib import Path
from random import Random
from statistics import mean, pstdev

from compote import (
    CAPACITY,
    GLASSES,
    UNIT_ML,
    Compote,
    State,
    balanced,
    minimum_lifts,
    state_key,
)

METHODS = ("sarsa", "q-learning")
LABELS = {"sarsa": "SARSA", "q-learning": "Q-обучение"}
DEFAULT_RESULTS = Path(__file__).resolve().parent / "results" / "experiment.json"


@dataclass(frozen=True)
class Settings:
    episodes: int = 60000
    runs: int = 16
    checkpoint: int = 200
    step_limit: int = 20
    alpha: float = 0.2
    gamma: float = 0.95
    epsilon_start: float = 0.35
    epsilon_min: float = 0.02
    epsilon_decay: int = 2500


def epsilon_greedy(values: list[float], epsilon: float, rng: Random) -> int:
    if rng.random() < epsilon:
        return rng.randrange(len(values))
    best_value = max(values)
    tied = [action for action, value in enumerate(values) if value == best_value]
    return rng.choice(tied)


def greedy_policy(q: dict[State, list[float]]) -> dict[State, int]:
    return {
        state: max(range(len(values)), key=values.__getitem__)
        for state, values in q.items() if values
    }


def evaluate(env: Compote, policy: dict[State, int], limit: int) -> dict:
    """Проверяет жадную стратегию на всех допустимых стартах без обучения."""
    total_reward = successes = optimal = 0
    for initial in env.starts:
        state = initial
        for lifts in range(1, limit + 1):
            state, reward = env.step(state, policy[state])
            total_reward += reward
            if not env.moves[state]:
                successes += 1
                optimal += lifts == minimum_lifts(initial)
                break

    count = len(env.starts)
    return {
        "greedy_reward": total_reward / count,
        "success": successes / count,
        "optimal": optimal / count,
    }


def train_episode(env, q, state, method, epsilon, rng, settings):
    """Обновляет Q по одному наблюдаемому переходу за поднятие."""
    action = epsilon_greedy(q[state], epsilon, rng)
    score = 0
    for _ in range(settings.step_limit):
        successor, reward = env.step(state, action)
        score += reward
        next_values = q[successor]

        if not next_values:
            future = 0.0
        elif method == "sarsa":
            next_action = epsilon_greedy(next_values, epsilon, rng)
            future = next_values[next_action]
        else:
            future = max(next_values)

        old_value = q[state][action]
        q[state][action] += settings.alpha * (
            reward + settings.gamma * future - old_value
        )

        if not next_values:
            break
        if method == "q-learning":
            next_action = epsilon_greedy(next_values, epsilon, rng)
        state, action = successor, next_action
    return score


def train_run(env, settings, starts, seed, method):
    q = {state: [0.0] * len(moves) for state, moves in env.moves.items()}
    rng = Random(10_000 + seed)
    policy = greedy_policy(q)
    history = [{"episode": 0, **evaluate(env, policy, settings.step_limit)}]
    rewards = []

    for episode, initial in enumerate(starts, start=1):
        epsilon = max(
            settings.epsilon_min,
            settings.epsilon_start * exp(-(episode - 1) / settings.epsilon_decay),
        )
        score = train_episode(env, q, initial, method, epsilon, rng, settings)
        rewards.append(score)
        if episode % settings.checkpoint == 0 or episode == settings.episodes:
            policy = greedy_policy(q)
            history.append({
                "episode": episode,
                "training_reward": mean(rewards),
                **evaluate(env, policy, settings.step_limit),
            })
            rewards.clear()

    return history, {state_key(state): action for state, action in policy.items()}


def aggregate(histories: list[list[dict]]) -> list[dict]:
    series = []
    for checkpoints in zip(*histories, strict=True):
        stats = {"episode": checkpoints[0]["episode"]}
        for key in ("training_reward", "greedy_reward", "success", "optimal"):
            if key in checkpoints[0]:
                values = [point[key] for point in checkpoints]
                stats[key] = mean(values)
                stats[f"{key}_std"] = pstdev(values)
        series.append(stats)
    return series


def run_experiment(settings: Settings, output: Path) -> None:
    env = Compote()
    all_histories = {method: [] for method in METHODS}
    demo_policies = {}
    for seed in range(settings.runs):
        start_rng = Random(seed)
        starts = start_rng.choices(env.starts, k=settings.episodes)
        for method in METHODS:
            history, policy = train_run(env, settings, starts, seed, method)
            all_histories[method].append(history)
            if seed == 0:
                demo_policies[method] = policy
        print(f"Завершена пара запусков {seed + 1}/{settings.runs}.", flush=True)

    curves = {method: aggregate(runs) for method, runs in all_histories.items()}
    results = {
        "settings": asdict(settings),
        "states": len(env.moves),
        "starts": len(env.starts),
        "actions": sum(map(len, env.moves.values())),
        "optimal_reward": -mean(minimum_lifts(state) for state in env.starts),
        "curves": curves,
        "final_runs": {
            method: [history[-1] for history in runs]
            for method, runs in all_histories.items()
        },
        "demo_policies": demo_policies,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    for method, curve in curves.items():
        print(f"{LABELS[method]}: оптимальных решений {curve[-1]['optimal']:.1%}")
    print(f"Результаты сохранены в {output}.")


def demonstrate(volumes: list[int], method: str, results: Path) -> int:
    maximum_ml = CAPACITY * UNIT_ML
    if any(value % UNIT_ML or not 0 <= value <= maximum_ml for value in volumes):
        raise ValueError(f"Объёмы должны быть кратны {UNIT_ML} мл и лежать в 0–200 мл.")
    current = [value // UNIT_ML for value in volumes]
    if sum(current) % GLASSES:
        raise ValueError(
            f"В этой модели целевой объём должен быть кратен {UNIT_ML} мл."
        )

    print(f"Начало — {volumes} мл. Цель — по {sum(volumes) // GLASSES} мл.")
    optimal = minimum_lifts(tuple(current))
    if balanced(tuple(current)):
        print("Объёмы уже равны. Поднятий: 0.")
        return 0

    env = Compote()
    results_data = json.loads(results.read_text(encoding="utf-8"))
    policy = results_data["demo_policies"][method]
    for lifts in range(1, results_data["settings"]["step_limit"] + 1):
        order = sorted(range(GLASSES), key=current.__getitem__)
        state = tuple(current[index] for index in order)
        move = env.moves[state][policy[state_key(state)]]
        source = order[move.source]
        destinations = []
        for index, quantity in enumerate(move.portions):
            if quantity:
                glass = order[index]
                current[source] -= quantity
                current[glass] += quantity
                destinations.append(f"{quantity * UNIT_ML} мл в стакан {glass + 1}")
        after = [value * UNIT_ML for value in current]
        transfers = ", ".join(destinations)
        print(f"{lifts}. Поднять стакан {source + 1}, перелить {transfers}")
        print(f"   Получится {after} мл.")
        if balanced(tuple(current)):
            print(f"Поднятий: {lifts}. Точный минимум: {optimal}.")
            return 0

    print(f"Цель не достигнута за лимит поднятий. Точный минимум: {optimal}.")
    return 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="Сравнить оба метода.")
    train.add_argument("--episodes", type=int, default=Settings.episodes)
    train.add_argument("--runs", type=int, default=Settings.runs)
    train.add_argument("--output", type=Path, default=DEFAULT_RESULTS)

    demo = commands.add_parser("demo", help="Показать действия обученного агента.")
    demo.add_argument("volumes", type=int, nargs=GLASSES, metavar="МЛ")
    demo.add_argument("--method", choices=METHODS, default="q-learning")
    demo.add_argument("--results", type=Path, default=DEFAULT_RESULTS)

    args = parser.parse_args()
    try:
        if args.command == "train":
            if min(args.episodes, args.runs) < 1:
                parser.error(
                    "Число эпизодов и повторов должно быть положительным."
                )
            run_experiment(Settings(episodes=args.episodes, runs=args.runs), args.output)
        else:
            raise SystemExit(demonstrate(args.volumes, args.method, args.results))
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
