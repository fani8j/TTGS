from __future__ import annotations

import argparse
from dataclasses import dataclass
from shlex import quote
from typing import Iterable, Sequence


UV_PYTHON = "/home/farhan/TTGS/ttgs/bin/python"


@dataclass(frozen=True)
class PaperTask:
    env_name: str
    tau: int
    threshold: int
    modified_tau: int | None = None
    modified_threshold: int | None = None
    modified_direct_horizon_threshold: int | None = None


@dataclass(frozen=True)
class PaperJob:
    task: PaperTask
    seed: int
    variant: str


PAPER_HIQL_TASKS = [
    PaperTask("pointmaze-giant-navigate-v0", tau=24, threshold=48),
    PaperTask("pointmaze-giant-stitch-v0", tau=24, threshold=48),
    PaperTask("antmaze-giant-navigate-v0", tau=24, threshold=48),
    PaperTask("antmaze-giant-stitch-v0", tau=12, threshold=24),
    PaperTask("antmaze-large-explore-v0", tau=24, threshold=48),
    PaperTask("humanoidmaze-giant-navigate-v0", tau=36, threshold=72),
    PaperTask(
        "humanoidmaze-giant-stitch-v0",
        tau=24,
        threshold=48,
        modified_tau=48,
        modified_threshold=96,
        modified_direct_horizon_threshold=48,
    ),
]


HIQL_OVERRIDES = [
    "--agent=agents/hiql.py",
    "--agent.actor_p_randomgoal=0.5",
    "--agent.actor_p_trajgoal=0.5",
    "--agent.discount=0.995",
    "--agent.high_alpha=3.0",
    "--agent.low_alpha=3.0",
    "--agent.subgoal_steps=100",
]


def iter_jobs(seeds: Iterable[int], variants: Sequence[str] = ("original", "modified")):
    for seed in seeds:
        for task in PAPER_HIQL_TASKS:
            for variant in variants:
                yield PaperJob(task=task, seed=int(seed), variant=variant)


def build_command(task: PaperTask, seed: int, variant: str) -> str:
    if variant not in {"original", "modified"}:
        raise ValueError(f"Unknown variant: {variant}")

    tau = task.tau
    threshold = task.threshold
    adaptive = "False"
    direct_threshold = task.threshold

    if variant == "modified":
        tau = task.modified_tau if task.modified_tau is not None else task.tau
        threshold = task.modified_threshold if task.modified_threshold is not None else task.threshold
        direct_threshold = (
            task.modified_direct_horizon_threshold
            if task.modified_direct_horizon_threshold is not None
            else task.threshold
        )
        adaptive = "True"

    args = [
        "uv",
        "run",
        "--python",
        UV_PYTHON,
        "python",
        "main.py",
        "--subsample_ablt=random_points",
        "--random_size=4000",
        f"--tau={tau}",
        f"--threshold={threshold}",
        f"--env_name={task.env_name}",
        "--eval_episodes=50",
        f"--seed={seed}",
        f"--run_group=PaperHiqlCompare_{variant}",
        f"--adaptive_horizon_ttgs={adaptive}",
        f"--direct_horizon_threshold={direct_threshold}",
        "--path_reliability_filter=True",
        "--path_fallback_mode=none",
        *HIQL_OVERRIDES,
    ]
    return " ".join(quote(arg) for arg in args)


def main() -> None:
    parser = argparse.ArgumentParser(description="Emit paper-style HIQL original-vs-modified TTGS commands.")
    parser.add_argument("--seeds", default="0", help="Comma-separated seeds, e.g. 0,1,2")
    parser.add_argument("--variants", default="original,modified", help="Comma-separated variants")
    args = parser.parse_args()

    seeds = [int(seed.strip()) for seed in args.seeds.split(",") if seed.strip()]
    variants = [variant.strip() for variant in args.variants.split(",") if variant.strip()]
    for job in iter_jobs(seeds=seeds, variants=variants):
        print(f"# {job.task.env_name} seed={job.seed} variant={job.variant}")
        print(build_command(job.task, seed=job.seed, variant=job.variant))


if __name__ == "__main__":
    main()
