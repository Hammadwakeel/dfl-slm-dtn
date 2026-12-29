# Agentic end-to-end supervisor runs: GTSRB, 3 seeds

Generated 2026-12-29 20:16 UTC by `scripts/paper_campaign.py`.

Each seed is one independent run of the autonomous supervisor on the real
8-Jetson cluster. The on-device SLM (Qwen3.5 4B on the master Jetson) chooses
every improvement step from the allowed tools; fixed rules only start the
baseline, compress a model that met the target and stop the run. Accuracy is
the coordinator's global evaluation of every worker's model on the official
test split (mean over the 8 workers); decisions use the global validation split.

## Goal

| Setting | Value |
|---|---|
| dataset | gtsrb |
| target_accuracy | 0.995 |
| max_experiments | 7 |
| time_budget_minutes | 720 |
| dataset_split | dirichlet_a07 |
| rounds | 15 |
| local_epochs | 5 |
| measure_each_step | True |
| decision_policy | hyperband |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 86.03% ± 0.80 |
| Best model test accuracy | 87.81% ± 2.06 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 89.69% ± 2.42 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 87.17% | ablation_training | mesh | 33,643 | 90.46% ± 3.16% | n/a | 0 / 0 / 0 | 0.53 h |
| 17 | completed | 85.50% | ablation_training | bidirectional_ring | 33,643 | 87.54% ± 1.96% | n/a | 0 / 0 / 0 | 0.40 h |
| 42 | completed | 85.43% | Baseline | directed_ring | 33,643 | 85.43% ± 1.48% | n/a | 0 / 0 / 0 | 0.43 h |

### Seed 2026 (run `4fb0a5c9-7c4e-44c7-a06e-ded773a9daad`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 33,643 | 91.91% | 87.17% ± 2.06% | 94.57% |
| ablation_training | completed | star | baseline-lr1x-bs32 | 33,643 | 42.66% | 39.65% ± 3.78% | 53.95% |
| ablation_training | completed | mesh | baseline-lr0.3x-bs32 | 33,643 | 40.19% | 36.43% ± 0.00% | 38.62% |
| ablation_training | completed | star | baseline-lr1x-bs32 | 33,643 | 40.15% | 37.14% ± 7.46% | 51.89% |
| ablation_training | completed | bidirectional_ring | baseline-lr3x-bs32 | 33,643 | 33.30% | 30.84% ± 9.40% | 40.97% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 33,643 | 51.49% | 48.39% ± 10.36% | 50.83% |
| ablation_training | completed | mesh | baseline-lr3x-bs32 | 33,643 | 39.66% | 37.31% ± 0.00% | 39.31% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 33,643 | 86.49% | 79.12% ± 2.57% | 85.14% |
| ablation_training | completed | star | baseline-lr1x-bs32 | 33,643 | 76.93% | 71.21% ± 4.07% | 82.68% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 33,643 | 95.81% | 90.46% ± 3.16% | 96.24% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 91.91% | 87.73% | 87.17% | 83.94% | – | – | – |
| ablation_training | ablation_training | 42.66% | 35.45% | 39.65% | 32.27% | -49.25 | -49.25 | – |
| ablation_training | ablation_training | 40.19% | 40.19% | 36.43% | 36.43% | -2.46 | -51.72 | – |
| ablation_training | ablation_training | 40.15% | 23.82% | 37.14% | 21.09% | -0.04 | -51.76 | – |
| ablation_training | ablation_training | 33.30% | 22.47% | 30.84% | 20.01% | -6.85 | -58.62 | – |
| ablation_training | ablation_training | 51.49% | 23.69% | 48.39% | 21.53% | +18.19 | -40.42 | – |
| ablation_training | ablation_training | 39.66% | 39.66% | 37.31% | 37.31% | -11.83 | -52.25 | – |
| ablation_training | ablation_training | 86.49% | 80.44% | 79.12% | 73.26% | +46.83 | -5.42 | – |
| ablation_training | ablation_training | 76.93% | 71.36% | 71.21% | 66.30% | -9.56 | -14.98 | – |
| ablation_training | ablation_training | 95.81% | 87.50% | 90.46% | 82.37% | +18.88 | +3.90 | – |

Agent decisions:

1. ablation_training chosen by policy_hyperband: Hyperband trial 1/9 (rung 0, 2 rounds): topology=star, aggregation=uniform, sync_mode=sync, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 2/9 (rung 0, 2 rounds): topology=mesh, aggregation=uniform, sync_mode=semi_sync, lr_factor=0.3, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 3/9 (rung 0, 2 rounds): topology=star, aggregation=trimmed_mean, sync_mode=async, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 4/9 (rung 0, 2 rounds): topology=bidirectional_ring, aggregation=fedavg, sync_mode=sync, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 5/9 (rung 0, 2 rounds): topology=mesh, aggregation=fedavg, sync_mode=async, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 6/9 (rung 0, 2 rounds): topology=mesh, aggregation=metropolis, sync_mode=sync, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 7/9 (rung 1, 5 rounds): topology=mesh, aggregation=fedavg, sync_mode=async, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 8/9 (rung 1, 5 rounds): topology=star, aggregation=uniform, sync_mode=sync, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 9/9 (rung 2, 15 rounds): topology=mesh, aggregation=fedavg, sync_mode=async, lr_factor=1.0, batch_size=32.
1. finish_workflow chosen by policy_hyperband: 9 of 9 configurations trained (hyperband).

Model left on every worker: ablation_training (worker4), global val 97.42%, test 92.06%, installed.

### Seed 17 (run `8da28aaf-e536-45bf-b027-eb8430db71cf`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 33,643 | 90.45% | 85.50% ± 2.90% | 93.12% |
| ablation_training | completed | bidirectional_ring | baseline-lr3x-bs32 | 33,643 | 41.70% | 39.31% ± 5.76% | 52.95% |
| ablation_training | completed | directed_ring | baseline-lr3x-bs32 | 33,643 | 39.73% | 37.68% ± 8.02% | 48.51% |
| ablation_training | completed | star | baseline-lr0.3x-bs32 | 33,643 | 34.05% | 31.91% ± 1.75% | 41.71% |
| ablation_training | completed | bidirectional_ring | baseline-lr0.3x-bs32 | 33,643 | 30.89% | 27.68% ± 4.82% | 46.84% |
| ablation_training | completed | mesh | baseline-lr0.3x-bs32 | 33,643 | 37.12% | 34.40% ± 1.84% | 37.74% |
| ablation_training | completed | directed_ring | baseline-lr3x-bs32 | 33,643 | 38.01% | 36.69% ± 4.76% | 48.16% |
| ablation_training | completed | bidirectional_ring | baseline-lr3x-bs32 | 33,643 | 76.21% | 71.92% ± 4.11% | 84.93% |
| ablation_training | completed | directed_ring | baseline-lr3x-bs32 | 33,643 | 71.80% | 67.12% ± 5.35% | 78.76% |
| ablation_training | completed | bidirectional_ring | baseline-lr3x-bs32 | 33,643 | 92.98% | 87.54% ± 1.96% | 95.67% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 90.45% | 85.13% | 85.50% | 80.00% | – | – | – |
| ablation_training | ablation_training | 41.70% | 35.22% | 39.31% | 31.06% | -48.74 | -48.74 | – |
| ablation_training | ablation_training | 39.73% | 29.38% | 37.68% | 27.71% | -1.98 | -50.72 | – |
| ablation_training | ablation_training | 34.05% | 31.34% | 31.91% | 30.13% | -5.67 | -56.40 | – |
| ablation_training | ablation_training | 30.89% | 24.87% | 27.68% | 21.46% | -3.17 | -59.56 | – |
| ablation_training | ablation_training | 37.12% | 36.22% | 34.40% | 32.97% | +6.24 | -53.33 | – |
| ablation_training | ablation_training | 38.01% | 28.23% | 36.69% | 26.75% | +0.89 | -52.44 | – |
| ablation_training | ablation_training | 76.21% | 68.60% | 71.92% | 65.57% | +38.19 | -14.24 | – |
| ablation_training | ablation_training | 71.80% | 60.75% | 67.12% | 58.35% | -4.41 | -18.65 | – |
| ablation_training | ablation_training | 92.98% | 89.11% | 87.54% | 85.14% | +21.18 | +2.53 | – |

Agent decisions:

1. ablation_training chosen by policy_hyperband: Hyperband trial 1/9 (rung 0, 2 rounds): topology=bidirectional_ring, aggregation=fedavg, sync_mode=semi_sync, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 2/9 (rung 0, 2 rounds): topology=directed_ring, aggregation=trimmed_mean, sync_mode=semi_sync, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 3/9 (rung 0, 2 rounds): topology=star, aggregation=trimmed_mean, sync_mode=semi_sync, lr_factor=0.3, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 4/9 (rung 0, 2 rounds): topology=bidirectional_ring, aggregation=trimmed_mean, sync_mode=sync, lr_factor=0.3, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 5/9 (rung 0, 2 rounds): topology=mesh, aggregation=trimmed_mean, sync_mode=async, lr_factor=0.3, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 6/9 (rung 0, 2 rounds): topology=directed_ring, aggregation=trimmed_mean, sync_mode=async, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 7/9 (rung 1, 5 rounds): topology=bidirectional_ring, aggregation=fedavg, sync_mode=semi_sync, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 8/9 (rung 1, 5 rounds): topology=directed_ring, aggregation=trimmed_mean, sync_mode=semi_sync, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 9/9 (rung 2, 15 rounds): topology=bidirectional_ring, aggregation=fedavg, sync_mode=semi_sync, lr_factor=3.0, batch_size=32.
1. finish_workflow chosen by policy_hyperband: 9 of 9 configurations trained (hyperband).

Model left on every worker: ablation_training (worker4), global val 95.92%, test 90.65%, installed.

### Seed 42 (run `469acc64-7e1d-444e-be64-3d452909d226`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 33,643 | 90.61% | 85.43% ± 1.48% | 94.16% |
| ablation_training | completed | chain | baseline-lr1x-bs32 | 33,643 | 48.85% | 45.64% ± 5.11% | 61.84% |
| ablation_training | completed | directed_ring | baseline-lr3x-bs32 | 33,643 | 41.28% | 38.81% ± 6.59% | 51.40% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs32 | 33,643 | 43.28% | 40.69% ± 7.21% | 54.36% |
| ablation_training | completed | chain | baseline-lr1x-bs32 | 33,643 | 50.41% | 45.85% ± 5.90% | 64.05% |
| ablation_training | completed | chain | baseline-lr1x-bs32 | 33,643 | 48.44% | 44.58% ± 7.12% | 61.36% |
| ablation_training | completed | bidirectional_ring | baseline-lr1x-bs32 | 33,643 | 48.36% | 44.86% ± 6.36% | 58.76% |
| ablation_training | completed | chain | baseline-lr1x-bs32 | 33,643 | 74.12% | 69.12% ± 2.69% | 88.01% |
| ablation_training | completed | chain | baseline-lr1x-bs32 | 33,643 | 74.53% | 69.71% ± 5.14% | 83.60% |
| ablation_training | completed | chain | baseline-lr1x-bs32 | 33,643 | 89.17% | 84.53% ± 2.63% | 93.95% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 90.61% | 87.66% | 85.43% | 82.61% | – | – | – |
| ablation_training | ablation_training | 48.85% | 41.34% | 45.64% | 36.95% | -41.76 | -41.76 | – |
| ablation_training | ablation_training | 41.28% | 30.20% | 38.81% | 28.67% | -7.57 | -49.33 | – |
| ablation_training | ablation_training | 43.28% | 27.65% | 40.69% | 28.42% | +2.00 | -47.33 | – |
| ablation_training | ablation_training | 50.41% | 41.49% | 45.85% | 35.59% | +7.13 | -40.20 | – |
| ablation_training | ablation_training | 48.44% | 33.38% | 44.58% | 33.13% | -1.97 | -42.17 | – |
| ablation_training | ablation_training | 48.36% | 40.73% | 44.86% | 36.03% | -0.09 | -42.25 | – |
| ablation_training | ablation_training | 74.12% | 70.70% | 69.12% | 65.86% | +25.76 | -16.49 | – |
| ablation_training | ablation_training | 74.53% | 67.43% | 69.71% | 62.30% | +0.41 | -16.08 | – |
| ablation_training | ablation_training | 89.17% | 85.34% | 84.53% | 79.94% | +14.64 | -1.44 | – |

Agent decisions:

1. ablation_training chosen by policy_hyperband: Hyperband trial 1/9 (rung 0, 2 rounds): topology=chain, aggregation=metropolis, sync_mode=sync, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 2/9 (rung 0, 2 rounds): topology=directed_ring, aggregation=uniform, sync_mode=sync, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 3/9 (rung 0, 2 rounds): topology=directed_ring, aggregation=metropolis, sync_mode=async, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 4/9 (rung 0, 2 rounds): topology=chain, aggregation=trimmed_mean, sync_mode=sync, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 5/9 (rung 0, 2 rounds): topology=chain, aggregation=metropolis, sync_mode=async, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 6/9 (rung 0, 2 rounds): topology=bidirectional_ring, aggregation=fedavg, sync_mode=semi_sync, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 7/9 (rung 1, 5 rounds): topology=chain, aggregation=trimmed_mean, sync_mode=sync, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 8/9 (rung 1, 5 rounds): topology=chain, aggregation=metropolis, sync_mode=sync, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 9/9 (rung 2, 15 rounds): topology=chain, aggregation=metropolis, sync_mode=sync, lr_factor=1.0, batch_size=32.
1. finish_workflow chosen by policy_hyperband: 9 of 9 configurations trained (hyperband).

Model left on every worker: Baseline (worker3), global val 92.83%, test 86.36%, installed.
