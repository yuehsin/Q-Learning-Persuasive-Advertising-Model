import unittest

from persuasive_ads.experiments import CASE_NAMES, run_experiment
from persuasive_ads.q_learning import QLearningConfig


class ExperimentSmokeTests(unittest.TestCase):
    def test_all_cases_run_with_short_coarse_configuration(self):
        config = QLearningConfig(
            episodes=80,
            steps_per_episode=12,
            min_episodes=20,
            stable_episodes=5,
            seed=7,
        )

        for case in CASE_NAMES:
            with self.subTest(case=case):
                result = run_experiment(
                    case,
                    config=config,
                    grid_mode="coarse",
                    show_progress=False,
                )
                self.assertGreater(result.learned_outcome.total_profit, -1_000_000)
                if result.case != "case_i":
                    self.assertGreaterEqual(result.benchmark_outcome.supplier_profit, 0)
                self.assertTrue(all(value > 0 for value in result.q_learning.best_values))


if __name__ == "__main__":
    unittest.main()
