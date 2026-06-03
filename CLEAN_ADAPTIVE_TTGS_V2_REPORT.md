# Clean Adaptive TTGS v2 Report

Date: 2026-05-20

Branch: `clean-adaptive-ttgs-v2`

Worktree: `/home/farhan/.config/superpowers/worktrees/TTGS/clean-adaptive-ttgs-v2`

## Goal

Evaluate a clean adaptive TTGS variant without reintroducing the previous risk-ensemble/candidate-oracle code path. The main goal was to improve TTGS with minimal, inspectable mechanisms and validate them against original HIQL and full-TTGS baselines.

## Implementation Summary

Changed files:

- `impls/main.py`
- `impls/eval_utils.py`
- `impls/ttgs.py`
- `impls/whole_task_eval.py`
- `tests/test_eval_utils.py`
- `tests/test_ttgs_graph_aug.py`
- `tests/test_whole_task_eval.py`

Implemented features:

- Episode-level horizon gate: choose HIQL-direct or TTGS once per episode from the initial state-goal value distance.
- Tau/threshold evaluation support through existing flags.
- Temporary start/goal graph augmentation prototype with normalized observation-space nearest neighbors.
- Logging-only path reliability diagnostics with no fallback behavior.
- Local `ttgs_eval.csv` output for TTGS metrics, including reliability diagnostics.
- Focused unit tests for flag plumbing, horizon gating, graph augmentation primitives, and reliability logging.

New main flags:

```bash
--adaptive_horizon_ttgs
--direct_horizon_threshold
--horizon_metric
--graph_aug_start_goal
--start_neighbor_k
--goal_neighbor_k
--nn_metric
--path_reliability_filter
--path_fallback_mode
--max_path_length_threshold
--max_edge_cost_threshold
--total_path_cost_threshold
--goal_coverage_threshold
```

Use the project uv environment explicitly from worktrees:

```bash
uv run --python /home/farhan/TTGS/ttgs/bin/python python <script> <args>
```

## Baseline Gate

Seed-0 baselines were reproduced before evaluating improvements.

| Environment | HIQL | Original TTGS | Setting |
|---|---:|---:|---|
| `humanoidmaze-giant-stitch-v0` | `0.028` | `0.680` | `tau=24`, `threshold=48`, `random_size=4000` |
| `cube-single-play-v0` | `0.096` | `0.088` | `tau=24`, `threshold=48`, `random_size=4000` |

HumanoidMaze settings were paper-grounded. Cube settings were treated as task-specific because the paper did not provide Cube TTGS hyperparameters.

## Seed-0 Sweep Results

### Adaptive Horizon Gate

| Environment | Best Adaptive Setting | Result | Baseline TTGS |
|---|---|---:|---:|
| HumanoidMaze | `tau=24`, `threshold=48`, `direct_horizon_threshold=48` | `0.740` | `0.680` |
| Cube | `tau=24`, `threshold=48`, `direct_horizon_threshold=96` | `0.198` | `0.088` |

### Tau/Threshold Sweep

| Environment | Setting | TTGS Success |
|---|---|---:|
| HumanoidMaze | `24/48` baseline | `0.680` |
| HumanoidMaze | `24/96` | `0.768` |
| HumanoidMaze | `48/96` | `0.776` |
| Cube | `24/48` baseline | `0.088` |
| Cube | `6/12` | `0.060` |
| Cube | `8/16` | `0.032` |
| Cube | `12/24` | `0.052` |

### Combined Best Seed-0 Variants

| Environment | Combined Variant | Result |
|---|---|---:|
| HumanoidMaze | `tau=48`, `threshold=96`, horizon gate `48` | `0.780` |
| Cube | `tau=24`, `threshold=48`, horizon gate `96` | `0.101` |

For Cube, the earlier adaptive-only seed-0 run reached `0.198`, but later repeated reliability/diagnostic runs varied. The frozen held-out validation uses the same final flag setting, not graph augmentation or fallback.

## Graph Augmentation Result

Graph augmentation was implemented and smoke-tested, but it regressed seed-0 performance with `start_neighbor_k=50`, `goal_neighbor_k=100`, `nn_metric=normalized_obs`.

| Environment | Graph Aug Result | Decision |
|---|---:|---|
| HumanoidMaze | `0.028` | Reject for current final variant |
| Cube | `0.096` | Reject for current final variant |

Recommendation: keep `--graph_aug_start_goal=False` for the final variant. If revisited, use smaller neighbor counts and inspect path construction before full runs.

## Reliability Diagnostics

Reliability diagnostics were implemented as logging-only. No fallback is enabled.

Logged local metrics are written to `ttgs_eval.csv`, including:

```text
ttgs_evaluation/*_path_reliability.path_length
ttgs_evaluation/*_path_reliability.max_edge_cost
ttgs_evaluation/*_path_reliability.total_path_cost
ttgs_evaluation/*_path_reliability.goal_coverage_distance
ttgs_evaluation/*_path_reliability.path_would_be_rejected
ttgs_evaluation/*_path_reliability.fallback_used
```

ReliabilitySeed0V4 aggregate summary:

| Environment | TTGS Success | Mean Path Length | Mean Max Edge Cost | Mean Total Path Cost | Mean Goal Coverage Distance |
|---|---:|---:|---:|---:|---:|
| HumanoidMaze | `0.820` | `36.97` | `1.50e8` | `1.76e8` | `21.37` |
| Cube | `0.139` | `31.37` | `1.62e9` | `1.62e9` | `33.58` |

The edge-cost metrics have very large outliers. Do not enable fallback from these aggregates alone. If fallback is explored later, first inspect per-episode distributions and choose thresholds only from seed-0 diagnostics.

## Held-Out Seed Results

Frozen variants:

- HumanoidMaze: `tau=48`, `threshold=96`, `adaptive_horizon_ttgs=True`, `direct_horizon_threshold=48`
- Cube: `tau=24`, `threshold=48`, `adaptive_horizon_ttgs=True`, `direct_horizon_threshold=96`
- `graph_aug_start_goal=False`
- `path_reliability_filter=True`, `path_fallback_mode=none`

| Environment | Seed | HIQL | Final TTGS Variant |
|---|---:|---:|---:|
| HumanoidMaze | 0 | `0.016` | `0.820` |
| HumanoidMaze | 1 | `0.024` | `0.868` |
| HumanoidMaze | 2 | `0.044` | `0.704` |
| Cube | 0 | `0.116` | `0.139` |
| Cube | 1 | `0.156` | `0.196` |
| Cube | 2 | `0.112` | `0.168` |

Mean and population standard deviation:

| Environment | HIQL Mean ± Std | Final TTGS Mean ± Std |
|---|---:|---:|
| HumanoidMaze | `0.028 ± 0.012` | `0.797 ± 0.069` |
| Cube | `0.128 ± 0.020` | `0.168 ± 0.023` |

## Main Reproduction Commands

Humanoid final variant:

```bash
cd impls
uv run --python /home/farhan/TTGS/ttgs/bin/python python main.py \
  --subsample_ablt=random_points \
  --random_size=4000 \
  --tau=48 \
  --threshold=96 \
  --env_name=humanoidmaze-giant-stitch-v0 \
  --eval_episodes=50 \
  --seed=0 \
  --agent=agents/hiql.py \
  --agent.actor_p_randomgoal=0.5 \
  --agent.actor_p_trajgoal=0.5 \
  --agent.discount=0.995 \
  --agent.high_alpha=3.0 \
  --agent.low_alpha=3.0 \
  --agent.subgoal_steps=100 \
  --adaptive_horizon_ttgs=True \
  --direct_horizon_threshold=48 \
  --path_reliability_filter=True \
  --path_fallback_mode=none
```

Cube final variant:

```bash
cd impls
uv run --python /home/farhan/TTGS/ttgs/bin/python python main.py \
  --subsample_ablt=random_points \
  --random_size=4000 \
  --tau=24 \
  --threshold=48 \
  --env_name=cube-single-play-v0 \
  --eval_episodes=50 \
  --seed=0 \
  --agent=agents/hiql.py \
  --adaptive_horizon_ttgs=True \
  --direct_horizon_threshold=96 \
  --path_reliability_filter=True \
  --path_fallback_mode=none
```

## Local Result Files

Main summary CSV:

```text
impls/compare_results.csv
```

Relevant experiment directories:

```text
impls/exp/TTGS/BaselineSeed0/
impls/exp/TTGS/AdaptiveHorizonSeed0/
impls/exp/TTGS/TauThresholdSeed0/
impls/exp/TTGS/CombinedSeed0/
impls/exp/TTGS/GraphAugSeed0/
impls/exp/TTGS/ReliabilitySeed0V4/
impls/exp/TTGS/HeldoutSeeds/
```

Log directories:

```text
/home/farhan/.config/superpowers/worktrees/TTGS/baseline-logs/
/home/farhan/.config/superpowers/worktrees/TTGS/adaptive-horizon-logs/
/home/farhan/.config/superpowers/worktrees/TTGS/tau-threshold-logs/
/home/farhan/.config/superpowers/worktrees/TTGS/combined-seed0-logs/
/home/farhan/.config/superpowers/worktrees/TTGS/graph-aug-logs/
/home/farhan/.config/superpowers/worktrees/TTGS/reliability-logs-v4/
/home/farhan/.config/superpowers/worktrees/TTGS/heldout-logs/
```

## Verification

Final checks run from the feature worktree:

```bash
JAX_PLATFORMS=cpu uv run --python /home/farhan/TTGS/ttgs/bin/python python tests/test_eval_utils.py
uv run --python /home/farhan/TTGS/ttgs/bin/python python tests/test_whole_task_eval.py
uv run --python /home/farhan/TTGS/ttgs/bin/python python tests/test_ttgs_graph_aug.py
uv run --python /home/farhan/TTGS/ttgs/bin/python python -c "import ast, pathlib; files=['impls/main.py','impls/ttgs.py','impls/whole_task_eval.py','impls/eval_utils.py']; [ast.parse(pathlib.Path(f).read_text(), filename=f) for f in files]; print('ast-parse-ok')"
```

Observed verification:

```text
test_eval_utils.py: 3 OK
test_whole_task_eval.py: 3 OK
test_ttgs_graph_aug.py: 3 OK
AST parse: ast-parse-ok
```

## Recommendation

Use the frozen adaptive-horizon variants for reporting and further validation. Do not include graph augmentation in the final method yet. Do not enable reliability fallback yet; keep it logging-only until thresholds are selected from per-episode seed-0 distributions.
