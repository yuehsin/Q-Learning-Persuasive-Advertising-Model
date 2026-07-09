"""Experiment builders and output helpers for all assignment cases."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from persuasive_ads.economics import (
    CaseOutcome,
    EconomicParams,
    analytical_case_i,
    analytical_case_ii_1,
    analytical_case_ii_2,
    build_reward_grid,
    case_i_outcome,
    case_ii_1_outcome,
    case_ii_2_outcome,
    case_ii_3_outcome,
    make_positive_grid,
)
from persuasive_ads.q_learning import QLearningConfig, QLearningResult, train_q_learning


CASE_NAMES = ("case_i", "case_ii_1", "case_ii_2", "case_ii_3")


@dataclass(frozen=True)
class ExperimentResult:
    case: str
    learned_outcome: CaseOutcome
    benchmark_outcome: CaseOutcome
    analytical_outcome: CaseOutcome | None
    q_learning: QLearningResult
    decision_labels: tuple[str, ...]
    config: QLearningConfig

    def summary_dict(self) -> dict[str, object]:
        return {
            "case": self.case,
            "decision_labels": self.decision_labels,
            "q_learning": {
                "best_values": self.q_learning.best_values,
                "best_profit": self.q_learning.best_profit,
                "benchmark_values": self.q_learning.benchmark_values,
                "benchmark_profit": self.q_learning.benchmark_profit,
                "episodes_run": self.q_learning.episodes_run,
                "converged": self.q_learning.converged,
                "termination_reason": self.q_learning.termination_reason,
            },
            "learned_outcome": self.learned_outcome.as_dict(),
            "benchmark_outcome": self.benchmark_outcome.as_dict(),
            "analytical_outcome": (
                self.analytical_outcome.as_dict() if self.analytical_outcome else None
            ),
            "config": asdict(self.config),
        }


def default_grids(case: str) -> tuple[np.ndarray, ...]:
    if case == "case_i":
        return (
            make_positive_grid(0.05, 8.0, 96),
            make_positive_grid(0.5, 18.0, 140),
        )
    if case == "case_ii_1":
        return (make_positive_grid(2.05, 10.0, 140),)
    if case == "case_ii_2":
        return (
            make_positive_grid(0.01, 2.0, 96),
            make_positive_grid(2.05, 12.0, 140),
        )
    if case == "case_ii_3":
        return (
            make_positive_grid(0.01, 2.0, 72),
            make_positive_grid(2.05, 12.0, 120),
        )
    raise ValueError(f"Unknown case: {case}")


def coarse_grids(case: str) -> tuple[np.ndarray, ...]:
    if case == "case_i":
        return (
            make_positive_grid(0.05, 8.0, 28),
            make_positive_grid(0.5, 18.0, 36),
        )
    if case == "case_ii_1":
        return (make_positive_grid(2.05, 10.0, 40),)
    if case == "case_ii_2":
        return (
            make_positive_grid(0.01, 2.0, 30),
            make_positive_grid(2.05, 12.0, 40),
        )
    if case == "case_ii_3":
        return (
            make_positive_grid(0.01, 2.0, 24),
            make_positive_grid(2.05, 12.0, 32),
        )
    raise ValueError(f"Unknown case: {case}")


def _positive_profit(value: float) -> float:
    return value if value > 0 else -1_000_000.0 + value


def _case_definition(
    case: str,
    params: EconomicParams,
    grids: tuple[np.ndarray, ...],
) -> tuple[
    np.ndarray,
    tuple[str, ...],
    Callable[[tuple[float, ...]], CaseOutcome],
    CaseOutcome | None,
]:
    min_advertising = 0.01
    if case == "case_i":
        reward_grid = build_reward_grid(
            grids,
            lambda advertising, price: _positive_profit(
                case_i_outcome(advertising, price, params).total_profit
            ),
        )
        return reward_grid, ("advertising", "price"), lambda values: case_i_outcome(
            values[0], values[1], params
        ), analytical_case_i(params, min_advertising)

    if case == "case_ii_1":
        reward_grid = build_reward_grid(
            grids,
            lambda wholesale_price: _positive_profit(
                case_ii_1_outcome(wholesale_price, params, min_advertising).supplier_profit
            ),
        )
        return reward_grid, ("wholesale_price",), lambda values: case_ii_1_outcome(
            values[0], params, min_advertising
        ), analytical_case_ii_1(params, min_advertising)

    if case == "case_ii_2":
        reward_grid = build_reward_grid(
            grids,
            lambda supplier_advertising, wholesale_price: _positive_profit(
                case_ii_2_outcome(supplier_advertising, wholesale_price, params).supplier_profit
            ),
        )
        return reward_grid, ("supplier_advertising", "wholesale_price"), lambda values: case_ii_2_outcome(
            values[0], values[1], params
        ), analytical_case_ii_2(params, min_advertising)

    if case == "case_ii_3":
        retailer_ad_grid = make_positive_grid(0.01, 2.0, 96)
        reward_grid = build_reward_grid(
            grids,
            lambda supplier_advertising, wholesale_price: _positive_profit(
                case_ii_3_outcome(
                    supplier_advertising,
                    wholesale_price,
                    retailer_ad_grid,
                    params,
                ).supplier_profit
            ),
        )
        return reward_grid, ("supplier_advertising", "wholesale_price"), lambda values: case_ii_3_outcome(
            values[0], values[1], retailer_ad_grid, params
        ), None

    raise ValueError(f"Unknown case: {case}")


def run_experiment(
    case: str,
    config: QLearningConfig | None = None,
    params: EconomicParams | None = None,
    grid_mode: str = "default",
    show_progress: bool = True,
) -> ExperimentResult:
    if case not in CASE_NAMES:
        raise ValueError(f"case must be one of {CASE_NAMES}")

    params = params or EconomicParams()
    config = config or QLearningConfig()
    grids = coarse_grids(case) if grid_mode == "coarse" else default_grids(case)
    reward_grid, labels, outcome_builder, analytical = _case_definition(case, params, grids)
    q_result = train_q_learning(reward_grid, grids, config, show_progress=show_progress)
    learned = outcome_builder(q_result.best_values)
    benchmark = outcome_builder(q_result.benchmark_values)
    return ExperimentResult(
        case=case,
        learned_outcome=learned,
        benchmark_outcome=benchmark,
        analytical_outcome=analytical,
        q_learning=q_result,
        decision_labels=labels,
        config=config,
    )


def save_result(result: ExperimentResult, output_dir: Path, make_plot: bool = True) -> None:
    case_dir = output_dir / result.case
    case_dir.mkdir(parents=True, exist_ok=True)

    with (case_dir / "summary.json").open("w", encoding="utf-8") as file:
        json.dump(result.summary_dict(), file, indent=2)

    history = result.q_learning.history
    keys = list(history.keys())
    with (case_dir / "history.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["episode", *keys])
        for episode in range(len(history["profit"])):
            writer.writerow([episode + 1, *[history[key][episode] for key in keys]])

    if make_plot:
        save_plot(result, case_dir / "convergence.png")


def save_plot(result: ExperimentResult, path: Path) -> None:
    import matplotlib.pyplot as plt

    history = result.q_learning.history
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle(f"{result.case}: Q-learning convergence", fontsize=14)

    axes[0, 0].plot(history["profit"], label="learned policy")
    axes[0, 0].plot(history["benchmark_profit"], linestyle="--", label="grid benchmark")
    axes[0, 0].set_title("Profit")
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    axes[0, 1].plot(history["delta_q"], color="darkorange")
    axes[0, 1].axhline(
        result.config.delta_q_tolerance,
        color="crimson",
        linestyle="--",
        linewidth=1,
    )
    axes[0, 1].set_yscale("log")
    axes[0, 1].set_title("Average Q update")
    axes[0, 1].grid(True, alpha=0.3)

    for axis, label in enumerate(result.decision_labels):
        axes[1, 0].plot(history[f"x{axis}"], label=label)
    axes[1, 0].set_title("Learned decisions")
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)

    axes[1, 1].plot(history["epsilon"], label="epsilon")
    axes[1, 1].plot(history["alpha"], label="alpha")
    axes[1, 1].set_title("Exploration and learning rate decay")
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
