"""Command line interface for persuasive advertising experiments."""

from __future__ import annotations

import argparse
from pathlib import Path

from persuasive_ads.experiments import CASE_NAMES, run_experiment, save_result
from persuasive_ads.q_learning import QLearningConfig


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run Q-learning experiments for multiplicative-demand advertising cases."
    )
    parser.add_argument(
        "--case",
        choices=("all", *CASE_NAMES),
        default="all",
        help="Which assignment case to run.",
    )
    parser.add_argument("--episodes", type=int, default=12_000)
    parser.add_argument("--steps", type=int, default=80)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--grid",
        choices=("default", "coarse"),
        default="default",
        help="Use coarse grids for quick smoke runs, default grids for final reports.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--no-plots", action="store_true", help="Skip PNG plot generation.")
    parser.add_argument("--quiet", action="store_true", help="Hide progress bars.")
    return parser


def print_summary(result) -> None:
    learned = result.learned_outcome
    benchmark = result.benchmark_outcome
    print(f"\n{result.case}")
    print(f"  learned objective profit:  {result.q_learning.best_profit:.6f}")
    print(f"  grid benchmark profit:    {result.q_learning.benchmark_profit:.6f}")
    print(f"  episodes run:             {result.q_learning.episodes_run}")
    print(f"  termination:              {result.q_learning.termination_reason}")
    print(f"  learned outcome:          {learned.as_dict()}")
    print(f"  grid benchmark outcome:   {benchmark.as_dict()}")
    if result.analytical_outcome:
        print(f"  analytical benchmark:     {result.analytical_outcome.as_dict()}")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cases = CASE_NAMES if args.case == "all" else (args.case,)
    config = QLearningConfig(
        episodes=args.episodes,
        steps_per_episode=args.steps,
        seed=args.seed,
        min_episodes=min(3_000, max(0, args.episodes // 3)),
    )

    for case in cases:
        result = run_experiment(
            case,
            config=config,
            grid_mode=args.grid,
            show_progress=not args.quiet,
        )
        save_result(result, args.output_dir, make_plot=not args.no_plots)
        print_summary(result)

    print(f"\nSaved experiment artifacts to: {args.output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
