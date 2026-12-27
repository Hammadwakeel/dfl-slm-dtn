# Agentic end-to-end supervisor runs: MNIST, 3 seeds

Generated 2026-12-26 16:14 UTC by `scripts/paper_campaign.py`.

Each seed is one independent run of the autonomous supervisor on the real
8-Jetson cluster. The on-device SLM (Qwen3.5 4B on the master Jetson) chooses
every improvement step from the allowed tools; fixed rules only start the
baseline, compress a model that met the target and stop the run. Accuracy is
the coordinator's global evaluation of every worker's model on the official
test split (mean over the 8 workers); decisions use the global validation split.

## Goal

| Setting | Value |
|---|---|
| dataset | mnist |
| target_accuracy | 0.995 |
| max_experiments | 7 |
| time_budget_minutes | 360 |
| dataset_split | dirichlet_a07 |
| rounds | 5 |
| local_epochs | 3 |
| measure_each_step | True |
| decision_policy | hyperband |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 95.28% ± 1.57 |
| Best model test accuracy | 96.44% ± 0.69 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 97.60% ± 0.31 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 95.51% | ablation_training | chain | 32,794 | 96.76% ± 0.72% | n/a | 0 / 0 / 0 | 0.47 h |
| 17 | completed | 93.26% | ablation_training | directed_ring | 32,794 | 95.47% ± 2.09% | n/a | 0 / 0 / 0 | 0.48 h |
| 42 | completed | 97.07% | Baseline | directed_ring | 32,794 | 97.07% ± 0.55% | n/a | 0 / 0 / 0 | 0.45 h |

### Seed 2026 (run `5ace4993-5db0-4b56-8123-11cf5ff435eb`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 95.04% | 95.51% ± 2.80% | 96.14% |
| ablation_training | completed | chain | baseline-lr0.3x-bs32 | 32,794 | 74.20% | 74.63% ± 10.57% | 77.28% |
| ablation_training | completed | star | baseline-lr3x-bs64 | 32,794 | 67.64% | 68.18% ± 15.44% | 65.78% |
| ablation_training | completed | star | baseline-lr1x-bs64 | 32,794 | 52.16% | 52.38% ± 22.34% | 66.26% |
| ablation_training | completed | chain | baseline-lr3x-bs64 | 32,794 | 47.11% | 47.48% ± 15.93% | 56.90% |
| ablation_training | completed | chain | baseline-lr0.3x-bs64 | 32,794 | 36.40% | 36.60% ± 15.79% | 40.44% |
| ablation_training | completed | chain | baseline-lr0.3x-bs32 | 32,794 | 65.71% | 65.81% ± 15.46% | 75.62% |
| ablation_training | completed | chain | baseline-lr0.3x-bs32 | 32,794 | 92.63% | 93.25% ± 1.99% | 95.24% |
| ablation_training | completed | star | baseline-lr3x-bs64 | 32,794 | 89.96% | 90.44% ± 4.85% | 91.66% |
| ablation_training | completed | chain | baseline-lr0.3x-bs32 | 32,794 | 96.22% | 96.76% ± 0.72% | 97.52% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 95.04% | 90.27% | 95.51% | 90.49% | – | – | – |
| ablation_training | ablation_training | 74.20% | 60.36% | 74.63% | 60.65% | -20.85 | -20.85 | – |
| ablation_training | ablation_training | 67.64% | 30.76% | 68.18% | 30.53% | -6.56 | -27.40 | – |
| ablation_training | ablation_training | 52.16% | 23.75% | 52.38% | 23.72% | -15.48 | -42.88 | – |
| ablation_training | ablation_training | 47.11% | 25.44% | 47.48% | 25.68% | -5.06 | -47.93 | – |
| ablation_training | ablation_training | 36.40% | 19.85% | 36.60% | 19.89% | -10.70 | -58.64 | – |
| ablation_training | ablation_training | 65.71% | 34.39% | 65.81% | 34.31% | +29.31 | -29.33 | – |
| ablation_training | ablation_training | 92.63% | 89.40% | 93.25% | 89.41% | +26.92 | -2.41 | – |
| ablation_training | ablation_training | 89.96% | 81.21% | 90.44% | 81.83% | -2.67 | -5.08 | – |
| ablation_training | ablation_training | 96.22% | 94.62% | 96.76% | 95.14% | +6.26 | +1.18 | – |

Agent decisions:

1. ablation_training chosen by policy_hyperband: Hyperband trial 1/9 (rung 0, 1 rounds): topology=chain, aggregation=metropolis, sync_mode=semi_sync, lr_factor=0.3, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 2/9 (rung 0, 1 rounds): topology=star, aggregation=trimmed_mean, sync_mode=sync, lr_factor=3.0, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 3/9 (rung 0, 1 rounds): topology=star, aggregation=metropolis, sync_mode=async, lr_factor=1.0, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 4/9 (rung 0, 1 rounds): topology=chain, aggregation=metropolis, sync_mode=async, lr_factor=3.0, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 5/9 (rung 0, 1 rounds): topology=chain, aggregation=uniform, sync_mode=async, lr_factor=0.3, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 6/9 (rung 0, 1 rounds): topology=chain, aggregation=trimmed_mean, sync_mode=async, lr_factor=0.3, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 7/9 (rung 1, 2 rounds): topology=chain, aggregation=metropolis, sync_mode=semi_sync, lr_factor=0.3, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 8/9 (rung 1, 2 rounds): topology=star, aggregation=trimmed_mean, sync_mode=sync, lr_factor=3.0, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 9/9 (rung 2, 5 rounds): topology=chain, aggregation=metropolis, sync_mode=semi_sync, lr_factor=0.3, batch_size=32.
1. finish_workflow chosen by policy_hyperband: 9 of 9 configurations trained (hyperband).

Model left on every worker: ablation_training (worker4), global val 97.33%, test 97.43%, installed.

### Seed 17 (run `cb3e14f7-c677-4e6a-9e54-887b89d6a0c4`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 93.20% | 93.26% ± 4.63% | 97.71% |
| ablation_training | completed | directed_ring | baseline-lr3x-bs32 | 32,794 | 72.54% | 72.71% ± 5.40% | 83.56% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs64 | 32,794 | 51.06% | 51.32% ± 15.13% | 63.43% |
| ablation_training | completed | star | baseline-lr3x-bs32 | 32,794 | 72.05% | 72.14% ± 7.27% | 73.62% |
| ablation_training | completed | directed_ring | baseline-lr0.3x-bs32 | 32,794 | 75.22% | 75.20% ± 5.94% | 84.73% |
| ablation_training | completed | directed_ring | baseline-lr3x-bs32 | 32,794 | 78.45% | 78.87% ± 8.71% | 88.63% |
| ablation_training | completed | chain | baseline-lr3x-bs64 | 32,794 | 60.99% | 61.15% ± 15.95% | 73.93% |
| ablation_training | completed | directed_ring | baseline-lr3x-bs32 | 32,794 | 77.73% | 77.91% ± 11.33% | 86.53% |
| ablation_training | completed | directed_ring | baseline-lr0.3x-bs32 | 32,794 | 88.74% | 88.59% ± 4.94% | 94.88% |
| ablation_training | completed | directed_ring | baseline-lr0.3x-bs32 | 32,794 | 95.47% | 95.47% ± 2.09% | 97.63% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 93.20% | 86.30% | 93.26% | 86.54% | – | – | – |
| ablation_training | ablation_training | 72.54% | 61.96% | 72.71% | 61.76% | -20.66 | -20.66 | – |
| ablation_training | ablation_training | 51.06% | 25.50% | 51.32% | 25.73% | -21.48 | -42.14 | – |
| ablation_training | ablation_training | 72.05% | 59.61% | 72.14% | 59.17% | +20.98 | -21.15 | – |
| ablation_training | ablation_training | 75.22% | 63.36% | 75.20% | 63.04% | +3.18 | -17.98 | – |
| ablation_training | ablation_training | 78.45% | 58.76% | 78.87% | 60.10% | +3.23 | -14.75 | – |
| ablation_training | ablation_training | 60.99% | 35.24% | 61.15% | 35.20% | -17.45 | -32.21 | – |
| ablation_training | ablation_training | 77.73% | 63.71% | 77.91% | 64.50% | +16.74 | -15.47 | – |
| ablation_training | ablation_training | 88.74% | 81.66% | 88.59% | 82.01% | +11.01 | -4.46 | – |
| ablation_training | ablation_training | 95.47% | 92.23% | 95.47% | 92.10% | +6.73 | +2.27 | – |

Agent decisions:

1. ablation_training chosen by policy_hyperband: Hyperband trial 1/9 (rung 0, 1 rounds): topology=directed_ring, aggregation=trimmed_mean, sync_mode=semi_sync, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 2/9 (rung 0, 1 rounds): topology=directed_ring, aggregation=trimmed_mean, sync_mode=semi_sync, lr_factor=1.0, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 3/9 (rung 0, 1 rounds): topology=star, aggregation=fedavg, sync_mode=sync, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 4/9 (rung 0, 1 rounds): topology=directed_ring, aggregation=metropolis, sync_mode=sync, lr_factor=0.3, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 5/9 (rung 0, 1 rounds): topology=directed_ring, aggregation=trimmed_mean, sync_mode=async, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 6/9 (rung 0, 1 rounds): topology=chain, aggregation=trimmed_mean, sync_mode=async, lr_factor=3.0, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 7/9 (rung 1, 2 rounds): topology=directed_ring, aggregation=trimmed_mean, sync_mode=async, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 8/9 (rung 1, 2 rounds): topology=directed_ring, aggregation=metropolis, sync_mode=sync, lr_factor=0.3, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 9/9 (rung 2, 5 rounds): topology=directed_ring, aggregation=metropolis, sync_mode=sync, lr_factor=0.3, batch_size=32.
1. finish_workflow chosen by policy_hyperband: 9 of 9 configurations trained (hyperband).

Model left on every worker: ablation_training (worker8), global val 97.37%, test 97.34%, installed.

### Seed 42 (run `4393b7c0-43a6-4796-bad8-8145843d9fe9`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 96.84% | 97.07% ± 0.55% | 97.71% |
| ablation_training | completed | bidirectional_ring | baseline-lr0.3x-bs64 | 32,794 | 34.96% | 35.67% ± 10.09% | 42.23% |
| ablation_training | completed | directed_ring | baseline-lr0.3x-bs32 | 32,794 | 71.38% | 72.04% ± 11.56% | 83.10% |
| ablation_training | completed | directed_ring | baseline-lr0.3x-bs64 | 32,794 | 41.73% | 42.19% ± 15.51% | 57.15% |
| ablation_training | completed | directed_ring | baseline-lr3x-bs64 | 32,794 | 34.00% | 34.15% ± 11.95% | 46.70% |
| ablation_training | completed | chain | baseline-lr3x-bs32 | 32,794 | 58.13% | 58.63% ± 21.16% | 67.85% |
| ablation_training | completed | bidirectional_ring | baseline-lr0.3x-bs64 | 32,794 | 34.80% | 35.53% ± 10.05% | 41.96% |
| ablation_training | completed | directed_ring | baseline-lr0.3x-bs32 | 32,794 | 79.95% | 80.85% ± 9.51% | 83.35% |
| ablation_training | completed | chain | baseline-lr3x-bs32 | 32,794 | 47.03% | 47.49% ± 18.19% | 53.05% |
| ablation_training | completed | directed_ring | baseline-lr0.3x-bs32 | 32,794 | 95.06% | 95.40% ± 1.50% | 95.13% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 96.84% | 96.02% | 97.07% | 96.42% | – | – | – |
| ablation_training | ablation_training | 34.96% | 21.44% | 35.67% | 21.98% | -61.87 | -61.87 | – |
| ablation_training | ablation_training | 71.38% | 56.84% | 72.04% | 57.87% | +36.41 | -25.46 | – |
| ablation_training | ablation_training | 41.73% | 22.70% | 42.19% | 22.81% | -29.64 | -55.10 | – |
| ablation_training | ablation_training | 34.00% | 13.74% | 34.15% | 13.54% | -7.74 | -62.84 | – |
| ablation_training | ablation_training | 58.13% | 32.89% | 58.63% | 33.06% | +24.13 | -38.71 | – |
| ablation_training | ablation_training | 34.80% | 21.37% | 35.53% | 21.81% | -23.32 | -62.04 | – |
| ablation_training | ablation_training | 79.95% | 63.94% | 80.85% | 65.55% | +45.15 | -16.89 | – |
| ablation_training | ablation_training | 47.03% | 19.84% | 47.49% | 19.70% | -32.92 | -49.81 | – |
| ablation_training | ablation_training | 95.06% | 92.67% | 95.40% | 92.87% | +48.03 | -1.78 | – |

Agent decisions:

1. ablation_training chosen by policy_hyperband: Hyperband trial 1/9 (rung 0, 1 rounds): topology=bidirectional_ring, aggregation=uniform, sync_mode=sync, lr_factor=0.3, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 2/9 (rung 0, 1 rounds): topology=directed_ring, aggregation=trimmed_mean, sync_mode=async, lr_factor=0.3, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 3/9 (rung 0, 1 rounds): topology=directed_ring, aggregation=metropolis, sync_mode=async, lr_factor=0.3, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 4/9 (rung 0, 1 rounds): topology=directed_ring, aggregation=uniform, sync_mode=sync, lr_factor=3.0, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 5/9 (rung 0, 1 rounds): topology=chain, aggregation=fedavg, sync_mode=async, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 6/9 (rung 0, 1 rounds): topology=bidirectional_ring, aggregation=metropolis, sync_mode=semi_sync, lr_factor=0.3, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 7/9 (rung 1, 2 rounds): topology=directed_ring, aggregation=trimmed_mean, sync_mode=async, lr_factor=0.3, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 8/9 (rung 1, 2 rounds): topology=chain, aggregation=fedavg, sync_mode=async, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 9/9 (rung 2, 5 rounds): topology=directed_ring, aggregation=trimmed_mean, sync_mode=async, lr_factor=0.3, batch_size=32.
1. finish_workflow chosen by policy_hyperband: 9 of 9 configurations trained (hyperband).

Model left on every worker: Baseline (worker7), global val 97.98%, test 98.03%, installed.
