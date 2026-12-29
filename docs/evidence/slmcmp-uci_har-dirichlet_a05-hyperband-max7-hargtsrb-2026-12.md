# Agentic end-to-end supervisor runs: UCI_HAR, 3 seeds

Generated 2026-12-27 20:53 UTC by `scripts/paper_campaign.py`.

Each seed is one independent run of the autonomous supervisor on the real
8-Jetson cluster. The on-device SLM (Qwen3.5 4B on the master Jetson) chooses
every improvement step from the allowed tools; fixed rules only start the
baseline, compress a model that met the target and stop the run. Accuracy is
the coordinator's global evaluation of every worker's model on the official
test split (mean over the 8 workers); decisions use the global validation split.

## Goal

| Setting | Value |
|---|---|
| dataset | uci_har |
| target_accuracy | 0.995 |
| max_experiments | 7 |
| time_budget_minutes | 480 |
| dataset_split | dirichlet_a05 |
| rounds | 10 |
| local_epochs | 5 |
| measure_each_step | True |
| decision_policy | hyperband |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 86.44% ± 1.01 |
| Best model test accuracy | 87.66% ± 0.77 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 91.03% ± 0.54 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 85.05% | ablation_training | star | 28,294 | 88.70% ± 2.39% | n/a | 0 / 0 / 0 | 0.22 h |
| 17 | completed | 86.87% | Baseline | directed_ring | 28,294 | 86.87% ± 3.96% | n/a | 0 / 0 / 0 | 0.22 h |
| 42 | completed | 87.41% | Baseline | directed_ring | 28,294 | 87.41% ± 3.43% | n/a | 0 / 0 / 0 | 0.24 h |

### Seed 2026 (run `2d16358c-c576-4b01-b3d0-96c2c71626dc`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,294 | 89.15% | 85.05% ± 7.07% | 92.27% |
| ablation_training | completed | chain | baseline-lr1x-bs64 | 28,294 | 52.80% | 47.88% ± 3.75% | 54.92% |
| ablation_training | completed | star | baseline-lr3x-bs64 | 28,294 | 58.54% | 54.54% ± 6.00% | 60.03% |
| ablation_training | completed | bidirectional_ring | baseline-lr3x-bs32 | 28,294 | 68.70% | 65.08% ± 5.53% | 75.22% |
| ablation_training | completed | star | baseline-lr1x-bs32 | 28,294 | 68.51% | 64.63% ± 5.42% | 70.19% |
| ablation_training | completed | directed_ring | baseline-lr0.3x-bs64 | 28,294 | 56.81% | 53.56% ± 6.59% | 56.76% |
| ablation_training | completed | chain | baseline-lr3x-bs64 | 28,294 | 49.27% | 45.01% ± 4.10% | 52.59% |
| ablation_training | completed | bidirectional_ring | baseline-lr3x-bs32 | 28,294 | 77.82% | 72.18% ± 5.25% | 78.66% |
| ablation_training | completed | star | baseline-lr1x-bs32 | 28,294 | 85.82% | 82.47% ± 4.78% | 88.87% |
| ablation_training | completed | star | baseline-lr1x-bs32 | 28,294 | 93.29% | 88.70% ± 2.39% | 97.77% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 89.15% | 73.37% | 85.05% | 69.46% | – | – | – |
| ablation_training | ablation_training | 52.80% | 47.15% | 47.88% | 41.87% | -36.35 | -36.35 | – |
| ablation_training | ablation_training | 58.54% | 44.97% | 54.54% | 41.94% | +5.74 | -30.60 | – |
| ablation_training | ablation_training | 68.70% | 54.48% | 65.08% | 54.26% | +10.16 | -20.45 | – |
| ablation_training | ablation_training | 68.51% | 59.92% | 64.63% | 56.77% | -0.19 | -20.64 | – |
| ablation_training | ablation_training | 56.81% | 46.33% | 53.56% | 43.91% | -11.70 | -32.34 | – |
| ablation_training | ablation_training | 49.27% | 41.58% | 45.01% | 40.14% | -7.54 | -39.88 | – |
| ablation_training | ablation_training | 77.82% | 70.65% | 72.18% | 66.88% | +28.55 | -11.33 | – |
| ablation_training | ablation_training | 85.82% | 76.22% | 82.47% | 72.51% | +8.00 | -3.33 | – |
| ablation_training | ablation_training | 93.29% | 88.86% | 88.70% | 83.81% | +7.47 | +4.14 | – |

Agent decisions:

1. ablation_training chosen by policy_hyperband: Hyperband trial 1/9 (rung 0, 2 rounds): topology=chain, aggregation=metropolis, sync_mode=sync, lr_factor=1.0, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 2/9 (rung 0, 2 rounds): topology=star, aggregation=uniform, sync_mode=sync, lr_factor=3.0, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 3/9 (rung 0, 2 rounds): topology=bidirectional_ring, aggregation=fedavg, sync_mode=sync, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 4/9 (rung 0, 2 rounds): topology=star, aggregation=uniform, sync_mode=semi_sync, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 5/9 (rung 0, 2 rounds): topology=directed_ring, aggregation=fedavg, sync_mode=semi_sync, lr_factor=0.3, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 6/9 (rung 0, 2 rounds): topology=chain, aggregation=metropolis, sync_mode=semi_sync, lr_factor=3.0, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 7/9 (rung 1, 4 rounds): topology=bidirectional_ring, aggregation=fedavg, sync_mode=sync, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 8/9 (rung 1, 4 rounds): topology=star, aggregation=uniform, sync_mode=semi_sync, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 9/9 (rung 2, 10 rounds): topology=star, aggregation=uniform, sync_mode=semi_sync, lr_factor=1.0, batch_size=32.
1. finish_workflow chosen by policy_hyperband: 9 of 9 configurations trained (hyperband).

Model left on every worker: ablation_training (worker1), global val 95.52%, test 90.77%, installed.

### Seed 17 (run `c51778b4-e99b-45ec-9acf-0ff2175399be`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,294 | 91.70% | 86.87% ± 3.96% | 94.12% |
| ablation_training | completed | bidirectional_ring | baseline-lr1x-bs32 | 28,294 | 57.93% | 50.81% ± 5.50% | 66.92% |
| ablation_training | completed | bidirectional_ring | baseline-lr1x-bs32 | 28,294 | 58.90% | 51.93% ± 8.68% | 64.38% |
| ablation_training | completed | bidirectional_ring | baseline-lr3x-bs32 | 28,294 | 56.10% | 51.73% ± 12.05% | 61.13% |
| ablation_training | completed | directed_ring | baseline-lr0.3x-bs32 | 28,294 | 60.87% | 53.83% ± 6.48% | 64.92% |
| ablation_training | completed | chain | baseline-lr1x-bs64 | 28,294 | 49.13% | 43.89% ± 7.80% | 53.31% |
| ablation_training | completed | star | baseline-lr1x-bs64 | 28,294 | 52.11% | 46.15% ± 8.62% | 55.38% |
| ablation_training | completed | directed_ring | baseline-lr0.3x-bs32 | 28,294 | 84.39% | 80.17% ± 6.44% | 87.65% |
| ablation_training | completed | bidirectional_ring | baseline-lr1x-bs32 | 28,294 | 85.05% | 81.26% ± 7.91% | 90.94% |
| ablation_training | completed | bidirectional_ring | baseline-lr1x-bs32 | 28,294 | 91.07% | 85.30% ± 7.32% | 94.28% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 91.70% | 81.25% | 86.87% | 79.88% | – | – | – |
| ablation_training | ablation_training | 57.93% | 50.14% | 50.81% | 42.99% | -33.76 | -33.76 | – |
| ablation_training | ablation_training | 58.90% | 46.47% | 51.93% | 40.07% | +0.97 | -32.80 | – |
| ablation_training | ablation_training | 56.10% | 42.12% | 51.73% | 38.24% | -2.80 | -35.60 | – |
| ablation_training | ablation_training | 60.87% | 51.22% | 53.83% | 44.52% | +4.77 | -30.83 | – |
| ablation_training | ablation_training | 49.13% | 36.14% | 43.89% | 32.88% | -11.74 | -42.56 | – |
| ablation_training | ablation_training | 52.11% | 36.55% | 46.15% | 33.22% | +2.97 | -39.59 | – |
| ablation_training | ablation_training | 84.39% | 67.12% | 80.17% | 68.31% | +32.29 | -7.30 | – |
| ablation_training | ablation_training | 85.05% | 68.21% | 81.26% | 71.87% | +0.66 | -6.64 | – |
| ablation_training | ablation_training | 91.07% | 75.68% | 85.30% | 71.70% | +6.01 | -0.63 | – |

Agent decisions:

1. ablation_training chosen by policy_hyperband: Hyperband trial 1/9 (rung 0, 2 rounds): topology=bidirectional_ring, aggregation=trimmed_mean, sync_mode=semi_sync, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 2/9 (rung 0, 2 rounds): topology=bidirectional_ring, aggregation=fedavg, sync_mode=async, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 3/9 (rung 0, 2 rounds): topology=bidirectional_ring, aggregation=uniform, sync_mode=semi_sync, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 4/9 (rung 0, 2 rounds): topology=directed_ring, aggregation=trimmed_mean, sync_mode=semi_sync, lr_factor=0.3, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 5/9 (rung 0, 2 rounds): topology=chain, aggregation=metropolis, sync_mode=async, lr_factor=1.0, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 6/9 (rung 0, 2 rounds): topology=star, aggregation=metropolis, sync_mode=semi_sync, lr_factor=1.0, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 7/9 (rung 1, 4 rounds): topology=directed_ring, aggregation=trimmed_mean, sync_mode=semi_sync, lr_factor=0.3, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 8/9 (rung 1, 4 rounds): topology=bidirectional_ring, aggregation=fedavg, sync_mode=async, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 9/9 (rung 2, 10 rounds): topology=bidirectional_ring, aggregation=fedavg, sync_mode=async, lr_factor=1.0, batch_size=32.
1. finish_workflow chosen by policy_hyperband: 9 of 9 configurations trained (hyperband).

Model left on every worker: Baseline (worker4), global val 95.79%, test 90.53%, installed.

### Seed 42 (run `23ecbb9f-bddd-4c65-9a4b-6c97ce4f4645`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,294 | 90.95% | 87.41% ± 3.43% | 93.58% |
| ablation_training | completed | bidirectional_ring | baseline-lr3x-bs32 | 28,294 | 64.44% | 59.70% ± 10.03% | 72.92% |
| ablation_training | completed | bidirectional_ring | baseline-lr3x-bs64 | 28,294 | 42.34% | 39.55% ± 5.44% | 47.05% |
| ablation_training | completed | mesh | baseline-lr3x-bs64 | 28,294 | 43.61% | 39.50% ± 0.00% | 41.49% |
| ablation_training | completed | star | baseline-lr3x-bs32 | 28,294 | 51.15% | 46.81% ± 14.76% | 57.19% |
| ablation_training | completed | star | baseline-lr1x-bs64 | 28,294 | 45.40% | 42.81% ± 10.41% | 59.15% |
| ablation_training | completed | directed_ring | baseline-lr0.3x-bs32 | 28,294 | 53.77% | 49.61% ± 13.13% | 62.68% |
| ablation_training | completed | bidirectional_ring | baseline-lr3x-bs32 | 28,294 | 84.56% | 81.35% ± 5.71% | 94.76% |
| ablation_training | completed | directed_ring | baseline-lr0.3x-bs32 | 28,294 | 81.84% | 80.01% ± 6.45% | 89.38% |
| ablation_training | completed | bidirectional_ring | baseline-lr3x-bs32 | 28,294 | 88.76% | 85.60% ± 4.77% | 98.20% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 90.95% | 86.55% | 87.41% | 81.61% | – | – | – |
| ablation_training | ablation_training | 64.44% | 49.05% | 59.70% | 45.98% | -26.51 | -26.51 | – |
| ablation_training | ablation_training | 42.34% | 30.98% | 39.55% | 30.88% | -22.10 | -48.61 | – |
| ablation_training | ablation_training | 43.61% | 43.61% | 39.50% | 39.50% | +1.27 | -47.33 | – |
| ablation_training | ablation_training | 51.15% | 32.61% | 46.81% | 30.37% | +7.54 | -39.79 | – |
| ablation_training | ablation_training | 45.40% | 27.31% | 42.81% | 27.04% | -5.76 | -45.55 | – |
| ablation_training | ablation_training | 53.77% | 36.01% | 49.61% | 31.59% | +8.37 | -37.18 | – |
| ablation_training | ablation_training | 84.56% | 75.54% | 81.35% | 72.31% | +30.79 | -6.39 | – |
| ablation_training | ablation_training | 81.84% | 66.71% | 80.01% | 66.34% | -2.72 | -9.10 | – |
| ablation_training | ablation_training | 88.76% | 80.16% | 85.60% | 75.03% | +6.91 | -2.19 | – |

Agent decisions:

1. ablation_training chosen by policy_hyperband: Hyperband trial 1/9 (rung 0, 2 rounds): topology=bidirectional_ring, aggregation=trimmed_mean, sync_mode=semi_sync, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 2/9 (rung 0, 2 rounds): topology=bidirectional_ring, aggregation=uniform, sync_mode=semi_sync, lr_factor=3.0, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 3/9 (rung 0, 2 rounds): topology=mesh, aggregation=fedavg, sync_mode=semi_sync, lr_factor=3.0, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 4/9 (rung 0, 2 rounds): topology=star, aggregation=metropolis, sync_mode=async, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 5/9 (rung 0, 2 rounds): topology=star, aggregation=trimmed_mean, sync_mode=sync, lr_factor=1.0, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 6/9 (rung 0, 2 rounds): topology=directed_ring, aggregation=fedavg, sync_mode=sync, lr_factor=0.3, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 7/9 (rung 1, 4 rounds): topology=bidirectional_ring, aggregation=trimmed_mean, sync_mode=semi_sync, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 8/9 (rung 1, 4 rounds): topology=directed_ring, aggregation=fedavg, sync_mode=sync, lr_factor=0.3, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 9/9 (rung 2, 10 rounds): topology=bidirectional_ring, aggregation=trimmed_mean, sync_mode=semi_sync, lr_factor=3.0, batch_size=32.
1. finish_workflow chosen by policy_hyperband: 9 of 9 configurations trained (hyperband).

Model left on every worker: Baseline (worker1), global val 94.43%, test 91.79%, installed.
