"""A compact Q-learning optimizer for positive continuous decision grids."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover - exercised only in minimal environments.
    tqdm = None


@dataclass(frozen=True)
class QLearningConfig:
    episodes: int = 12_000
    steps_per_episode: int = 80
    gamma: float = 0.9
    epsilon_start: float = 1.0
    epsilon_end: float = 0.01
    epsilon_decay: float = 0.999
    alpha_start: float = 0.999
    alpha_end: float = 0.001
    alpha_decay: float = 0.9995
    min_episodes: int = 3_000
    profit_tolerance: float = 1e-4
    delta_q_tolerance: float = 5e-3
    stable_episodes: int = 50
    seed: int = 42


@dataclass(frozen=True)
class QLearningResult:
    best_index: tuple[int, ...]
    best_values: tuple[float, ...]
    best_profit: float
    benchmark_index: tuple[int, ...]
    benchmark_values: tuple[float, ...]
    benchmark_profit: float
    episodes_run: int
    converged: bool
    termination_reason: str
    history: dict[str, list[float]]


def action_vectors(dimensions: int) -> np.ndarray:
    """Use local move actions: -1, 0, +1 for each decision dimension."""

    return np.array(list(product((-1, 0, 1), repeat=dimensions)), dtype=int)


def train_q_learning(
    reward_grid: np.ndarray,
    decision_grids: tuple[np.ndarray, ...],
    config: QLearningConfig,
    show_progress: bool = True,
) -> QLearningResult:
    """Train a Q-table on a precomputed reward surface."""

    if any(np.any(grid <= 0) for grid in decision_grids):
        raise ValueError("All decision grids must be strictly positive.")

    rng = np.random.default_rng(config.seed)
    actions = action_vectors(reward_grid.ndim)
    q_table = np.zeros(reward_grid.shape + (len(actions),), dtype=float)
    shape_array = np.array(reward_grid.shape, dtype=int)

    epsilon = config.epsilon_start
    alpha = config.alpha_start
    stable_count = 0
    previous_best_profit = -np.inf
    converged = False
    termination_reason = "maximum episodes reached"

    history = {
        "profit": [],
        "benchmark_profit": [],
        "delta_q": [],
        "epsilon": [],
        "alpha": [],
    }
    for axis in range(reward_grid.ndim):
        history[f"x{axis}"] = []

    episode_iterable = range(config.episodes)
    if show_progress and tqdm is not None:
        episode_iterable = tqdm(episode_iterable, desc="training", leave=False)

    episodes_run = 0
    for episode in episode_iterable:
        state = np.array(
            [rng.integers(0, size) for size in reward_grid.shape],
            dtype=int,
        )
        delta_sum = 0.0

        for _ in range(config.steps_per_episode):
            if rng.random() < epsilon:
                action_index = int(rng.integers(0, len(actions)))
            else:
                action_index = int(np.argmax(q_table[tuple(state)]))

            next_state = np.clip(state + actions[action_index], 0, shape_array - 1)
            next_state_tuple = tuple(int(i) for i in next_state)
            state_tuple = tuple(int(i) for i in state)

            reward = float(reward_grid[next_state_tuple])
            old_q = q_table[state_tuple + (action_index,)]
            td_target = reward + config.gamma * float(np.max(q_table[next_state_tuple]))
            new_q = old_q + alpha * (td_target - old_q)
            q_table[state_tuple + (action_index,)] = new_q
            delta_sum += abs(new_q - old_q)
            state = next_state

        epsilon = max(config.epsilon_end, epsilon * config.epsilon_decay)
        alpha = max(config.alpha_end, alpha * config.alpha_decay)

        best_flat = int(np.argmax(np.max(q_table, axis=-1)))
        best_index = np.unravel_index(best_flat, reward_grid.shape)
        best_profit = float(reward_grid[best_index])
        best_values = tuple(float(grid[i]) for grid, i in zip(decision_grids, best_index))
        avg_delta_q = delta_sum / max(1, config.steps_per_episode)

        benchmark_flat = int(np.argmax(reward_grid))
        benchmark_index = np.unravel_index(benchmark_flat, reward_grid.shape)
        benchmark_profit = float(reward_grid[benchmark_index])

        history["profit"].append(best_profit)
        history["benchmark_profit"].append(benchmark_profit)
        history["delta_q"].append(avg_delta_q)
        history["epsilon"].append(epsilon)
        history["alpha"].append(alpha)
        for axis, value in enumerate(best_values):
            history[f"x{axis}"].append(value)

        if show_progress and tqdm is not None:
            episode_iterable.set_description(
                f"profit={best_profit:.4f}, delta_q={avg_delta_q:.2e}, alpha={alpha:.3f}"
            )

        if episode >= config.min_episodes:
            profit_stable = abs(best_profit - previous_best_profit) < config.profit_tolerance
            q_stable = avg_delta_q < config.delta_q_tolerance
            stable_count = stable_count + 1 if profit_stable and q_stable else 0
            if stable_count >= config.stable_episodes:
                converged = True
                termination_reason = (
                    "profit and Q-value updates stayed below tolerance for "
                    f"{config.stable_episodes} consecutive episodes"
                )
                episodes_run = episode + 1
                break

        previous_best_profit = best_profit
        episodes_run = episode + 1

    best_flat = int(np.argmax(np.max(q_table, axis=-1)))
    best_index = tuple(int(i) for i in np.unravel_index(best_flat, reward_grid.shape))
    benchmark_flat = int(np.argmax(reward_grid))
    benchmark_index = tuple(int(i) for i in np.unravel_index(benchmark_flat, reward_grid.shape))

    return QLearningResult(
        best_index=best_index,
        best_values=tuple(float(grid[i]) for grid, i in zip(decision_grids, best_index)),
        best_profit=float(reward_grid[best_index]),
        benchmark_index=benchmark_index,
        benchmark_values=tuple(float(grid[i]) for grid, i in zip(decision_grids, benchmark_index)),
        benchmark_profit=float(reward_grid[benchmark_index]),
        episodes_run=episodes_run,
        converged=converged,
        termination_reason=termination_reason,
        history=history,
    )
