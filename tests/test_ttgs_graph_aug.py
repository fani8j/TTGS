import sys
import unittest
from pathlib import Path

import networkx as nx
import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "impls"))

from ttgs import TTGS


class DummyAgent:
    config = {"discount": 0.99}

    def sample_values(self, query, goal):
        return -1.0


class GraphAugmentationTest(unittest.TestCase):
    def test_normalized_obs_neighbors_use_dataset_mean_and_std(self):
        train_dataset = {
            "observations": np.array(
                [
                    [0.0, 0.0],
                    [0.0, 100.0],
                    [10.0, 0.0],
                ],
                dtype=np.float32,
            ),
            "terminals": np.array([False, False, True]),
        }
        ttgs = TTGS(
            DummyAgent(),
            train_dataset=train_dataset,
            graph_aug_start_goal=True,
            nn_metric="normalized_obs",
        )

        idxs, distances = ttgs.find_nearest_dataset_indices(
            np.array([0.0, 80.0], dtype=np.float32),
            k=1,
        )

        self.assertEqual(idxs.tolist(), [1])
        self.assertLess(float(distances[0]), 1.0)

    def test_episode_graph_overlay_does_not_mutate_global_graph(self):
        train_dataset = {
            "observations": np.array(
                [
                    [0.0, 0.0],
                    [1.0, 0.0],
                    [2.0, 0.0],
                    [3.0, 0.0],
                ],
                dtype=np.float32,
            ),
            "terminals": np.array([False, False, False, True]),
        }
        ttgs = TTGS(
            DummyAgent(),
            train_dataset=train_dataset,
            graph_aug_start_goal=True,
            start_neighbor_k=1,
            goal_neighbor_k=1,
            nn_metric="normalized_obs",
        )
        ttgs.subsampled_obs = np.array([[1.0, 0.0], [2.0, 0.0]], dtype=np.float32)
        ttgs.graph = nx.DiGraph()
        ttgs.graph.add_weighted_edges_from([(0, 1, 1.0), (1, 0, 1.0)])

        original_nodes = set(ttgs.graph.nodes)
        original_edges = set(ttgs.graph.edges)

        episode_graph, episode_obs, metrics = ttgs.build_episode_augmented_graph(
            np.array([0.0, 0.0], dtype=np.float32),
            np.array([3.0, 0.0], dtype=np.float32),
        )

        self.assertEqual(set(ttgs.graph.nodes), original_nodes)
        self.assertEqual(set(ttgs.graph.edges), original_edges)
        self.assertGreater(episode_graph.number_of_nodes(), ttgs.graph.number_of_nodes())
        self.assertGreater(episode_obs.shape[0], ttgs.subsampled_obs.shape[0])
        self.assertEqual(metrics["num_start_aug_nodes"], 1)
        self.assertEqual(metrics["num_goal_aug_nodes"], 1)

    def test_reliability_metrics_are_logging_only_when_fallback_none(self):
        train_dataset = {
            "observations": np.array(
                [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]],
                dtype=np.float32,
            ),
            "terminals": np.array([False, False, True]),
        }
        ttgs = TTGS(
            DummyAgent(),
            train_dataset=train_dataset,
            path_reliability_filter=True,
            path_fallback_mode="none",
            max_path_length_threshold=2,
            max_edge_cost_threshold=1.5,
            total_path_cost_threshold=2.0,
            goal_coverage_threshold=0.25,
        )

        metrics = ttgs.compute_path_reliability_metrics(
            path_indices=[0, 1, 2],
            search_graph=nx.DiGraph([(0, 1, {"weight": 1.0}), (1, 2, {"weight": 2.0})]),
            goal_coverage_distance=0.5,
        )

        self.assertTrue(metrics["path_reliability_filter_enabled"])
        self.assertTrue(metrics["path_would_be_rejected"])
        self.assertEqual(metrics["fallback_mode"], "none")
        self.assertFalse(metrics["fallback_used"])
        self.assertEqual(metrics["path_length"], 3)
        self.assertEqual(metrics["max_edge_cost"], 2.0)
        self.assertEqual(metrics["total_path_cost"], 3.0)
        self.assertEqual(metrics["goal_coverage_distance"], 0.5)
        self.assertIn("path_length", metrics["path_rejection_reason"])


if __name__ == "__main__":
    unittest.main()
