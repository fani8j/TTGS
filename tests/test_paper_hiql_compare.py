import sys
import unittest
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.paper_hiql_compare import PAPER_HIQL_TASKS, build_command, iter_jobs


class PaperHiqlCompareTest(unittest.TestCase):
    def test_state_based_paper_matrix_has_seven_hiql_tasks(self):
        envs = [task.env_name for task in PAPER_HIQL_TASKS]

        self.assertEqual(
            envs,
            [
                "pointmaze-giant-navigate-v0",
                "pointmaze-giant-stitch-v0",
                "antmaze-giant-navigate-v0",
                "antmaze-giant-stitch-v0",
                "antmaze-large-explore-v0",
                "humanoidmaze-giant-navigate-v0",
                "humanoidmaze-giant-stitch-v0",
            ],
        )

    def test_iter_jobs_emits_original_and_modified_for_each_seed(self):
        jobs = list(iter_jobs(seeds=[0]))

        self.assertEqual(len(jobs), 14)
        self.assertEqual({job.variant for job in jobs}, {"original", "modified"})
        self.assertEqual({job.seed for job in jobs}, {0})

    def test_modified_command_enables_adaptive_gate_and_original_does_not(self):
        task = PAPER_HIQL_TASKS[-1]

        original = build_command(task, seed=0, variant="original")
        modified = build_command(task, seed=0, variant="modified")

        self.assertIn("--adaptive_horizon_ttgs=False", original)
        self.assertIn("--adaptive_horizon_ttgs=True", modified)
        self.assertIn("--direct_horizon_threshold=48", modified)
        self.assertIn("--agent=agents/hiql.py", modified)
        self.assertIn("--agent.actor_p_randomgoal=0.5", modified)


if __name__ == "__main__":
    unittest.main()
