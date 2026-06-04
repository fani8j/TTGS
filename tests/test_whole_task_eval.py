import sys
import unittest
from pathlib import Path

import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "impls"))

import whole_task_eval


class OneStepEnv:
    def __init__(self, successes=None):
        self.actions = []
        self.successes = successes or [1.0]
        self.reset_count = 0

    def reset(self, options=None):
        self.reset_count += 1
        return np.array([0.0], dtype=np.float32), {"goal": np.array([1.0], dtype=np.float32)}

    def step(self, action):
        self.actions.append(np.asarray(action))
        success = self.successes[min(self.reset_count - 1, len(self.successes) - 1)]
        info = {"success": success, "episode": {"return": success}}
        return np.array([1.0], dtype=np.float32), 1.0, True, False, info


class BaseAgent:
    def __init__(self):
        self.direct_calls = 0

    def sample_actions(self, observations, goals=None, seed=None, temperature=0):
        self.direct_calls += 1
        return np.array([0.25], dtype=np.float32)


class FakeTTGS:
    def __init__(self, estimated_horizon):
        self.agent = BaseAgent()
        self.estimated_horizon = estimated_horizon
        self.precompute_calls = 0
        self.ttgs_action_calls = 0

    def get_distances(self, obs, goal):
        return self.estimated_horizon

    def dijkstra_precompute_init(self, obs, goal):
        self.precompute_calls += 1
        self.last_path_reliability_metrics = {
            "path_reliability_filter_enabled": True,
            "path_would_be_rejected": False,
            "fallback_used": False,
            "path_length": 2,
            "max_edge_cost": 1.5,
            "total_path_cost": 1.5,
            "goal_coverage_distance": 0.25,
        }

    def get_action_dijkstra_precompute(self, obs, goal, prev_info=None, key=None):
        self.ttgs_action_calls += 1
        return np.array([0.75], dtype=np.float32), {"timings": {}}


class SequentialHorizonTTGS(FakeTTGS):
    def __init__(self, estimated_horizons):
        super().__init__(estimated_horizon=0.0)
        self.estimated_horizons = list(estimated_horizons)
        self.distance_calls = 0

    def get_distances(self, obs, goal):
        value = self.estimated_horizons[self.distance_calls]
        self.distance_calls += 1
        return value


class WholeTaskEvalTest(unittest.TestCase):
    def test_episode_horizon_gate_uses_direct_policy_for_short_horizon(self):
        env = OneStepEnv()
        agent = FakeTTGS(estimated_horizon=3.0)

        stats, _ = whole_task_eval.evaluate(
            agent,
            env,
            seed=0,
            num_eval_episodes=1,
            adaptive_horizon_ttgs=True,
            direct_horizon_threshold=5.0,
        )

        self.assertEqual(agent.precompute_calls, 0)
        self.assertEqual(agent.ttgs_action_calls, 0)
        self.assertEqual(agent.agent.direct_calls, 1)
        self.assertEqual(stats["adaptive_horizon.ttgs_activation_rate"], 0.0)
        self.assertEqual(stats["adaptive_horizon.hiql_direct_rate"], 1.0)
        np.testing.assert_allclose(env.actions[0], np.array([0.25], dtype=np.float32))

    def test_episode_horizon_gate_uses_ttgs_for_long_horizon(self):
        env = OneStepEnv()
        agent = FakeTTGS(estimated_horizon=8.0)

        stats, _ = whole_task_eval.evaluate(
            agent,
            env,
            seed=0,
            num_eval_episodes=1,
            adaptive_horizon_ttgs=True,
            direct_horizon_threshold=5.0,
        )

        self.assertEqual(agent.precompute_calls, 1)
        self.assertEqual(agent.ttgs_action_calls, 1)
        self.assertEqual(agent.agent.direct_calls, 0)
        self.assertEqual(stats["adaptive_horizon.ttgs_activation_rate"], 1.0)
        self.assertEqual(stats["adaptive_horizon.hiql_direct_rate"], 0.0)
        self.assertEqual(stats["path_reliability.path_length"], 2.0)
        self.assertEqual(stats["path_reliability.max_edge_cost"], 1.5)
        np.testing.assert_allclose(env.actions[0], np.array([0.75], dtype=np.float32))

    def test_episode_horizon_gate_rejects_unsupported_metric(self):
        env = OneStepEnv()
        agent = FakeTTGS(estimated_horizon=3.0)

        with self.assertRaisesRegex(ValueError, "Unsupported horizon_metric"):
            whole_task_eval.evaluate(
                agent,
                env,
                seed=0,
                num_eval_episodes=1,
                adaptive_horizon_ttgs=True,
                direct_horizon_threshold=5.0,
                horizon_metric="raw_l2",
            )

    def test_episode_horizon_gate_reports_mean_std_and_method_success_rates(self):
        env = OneStepEnv(successes=[1.0, 0.0])
        agent = SequentialHorizonTTGS(estimated_horizons=[3.0, 9.0])

        stats, _ = whole_task_eval.evaluate(
            agent,
            env,
            seed=0,
            num_eval_episodes=2,
            adaptive_horizon_ttgs=True,
            direct_horizon_threshold=5.0,
        )

        self.assertEqual(stats["adaptive_horizon.estimated_horizon_mean"], 6.0)
        self.assertEqual(stats["adaptive_horizon.estimated_horizon_std"], 3.0)
        self.assertEqual(stats["adaptive_horizon.hiql_direct_rate"], 0.5)
        self.assertEqual(stats["adaptive_horizon.ttgs_activation_rate"], 0.5)
        self.assertEqual(stats["adaptive_horizon.hiql_direct_success_rate"], 1.0)
        self.assertEqual(stats["adaptive_horizon.ttgs_routed_success_rate"], 0.0)


if __name__ == "__main__":
    unittest.main()
