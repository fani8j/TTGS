import sys
import unittest
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "impls"))

import eval_utils


class FakeEnv:
    task_infos = [{"task_name": "task1"}]
    unwrapped = None

    def __init__(self):
        self.unwrapped = self


class FakeAgent:
    def get_subsampled_observations(self, train_data):
        return [0]

    def build_graph(self, subsampled_obs, additional_trajectories):
        return None


class EvalUtilsTest(unittest.TestCase):
    def test_format_ttgs_eval_metrics_prefixes_task_and_overall_metrics(self):
        formatted = eval_utils.format_ttgs_eval_metrics_for_csv(
            {"ttgs_evaluation/task1_success": 0.5},
            {"overall_success": 0.75, "path_reliability.path_length": 4.0},
        )

        self.assertEqual(formatted["ttgs_evaluation/task1_success"], 0.5)
        self.assertEqual(formatted["ttgs_evaluation/overall_success"], 0.75)
        self.assertEqual(formatted["ttgs_evaluation/path_reliability.path_length"], 4.0)

    def test_filter_task_metrics_keeps_path_reliability_metrics(self):
        filtered = eval_utils._filter_task_metrics(
            {
                "success": 1.0,
                "path_reliability.path_length": 4.0,
                "path_reliability.max_edge_cost": 2.5,
                "adaptive_horizon.estimated_horizon_mean": 6.0,
                "adaptive_horizon.estimated_horizon_std": 3.0,
                "adaptive_horizon.hiql_direct_rate": 0.5,
                "adaptive_horizon.ttgs_activation_rate": 0.5,
                "adaptive_horizon.hiql_direct_success_rate": 1.0,
                "adaptive_horizon.ttgs_routed_success_rate": 0.0,
                "debug.unrelated": 9.0,
            }
        )

        self.assertEqual(filtered["path_reliability.path_length"], 4.0)
        self.assertEqual(filtered["path_reliability.max_edge_cost"], 2.5)
        self.assertEqual(filtered["adaptive_horizon.estimated_horizon_mean"], 6.0)
        self.assertEqual(filtered["adaptive_horizon.estimated_horizon_std"], 3.0)
        self.assertEqual(filtered["adaptive_horizon.hiql_direct_rate"], 0.5)
        self.assertEqual(filtered["adaptive_horizon.ttgs_activation_rate"], 0.5)
        self.assertEqual(filtered["adaptive_horizon.hiql_direct_success_rate"], 1.0)
        self.assertEqual(filtered["adaptive_horizon.ttgs_routed_success_rate"], 0.0)
        self.assertNotIn("debug.unrelated", filtered)

    def test_taskwise_ttgs_evaluation_passes_adaptive_horizon_options(self):
        captured = {}
        original_evaluate = eval_utils.ttgs_eval_mod.evaluate

        def fake_evaluate(**kwargs):
            captured.update(kwargs)
            return {"success": 1.0}, []

        eval_utils.ttgs_eval_mod.evaluate = fake_evaluate
        try:
            params = eval_utils.EvalParams(
                agent=FakeAgent(),
                env=FakeEnv(),
                train_data={"observations": [0], "terminals": [True]},
                mode="ttgs",
                num_eval_episodes=1,
                adaptive_horizon_ttgs=True,
                direct_horizon_threshold=7.0,
                horizon_metric="value_distance",
            )

            eval_utils.run_taskwise_evaluation(params)
        finally:
            eval_utils.ttgs_eval_mod.evaluate = original_evaluate

        self.assertIs(captured["adaptive_horizon_ttgs"], True)
        self.assertEqual(captured["direct_horizon_threshold"], 7.0)
        self.assertEqual(captured["horizon_metric"], "value_distance")


if __name__ == "__main__":
    unittest.main()
