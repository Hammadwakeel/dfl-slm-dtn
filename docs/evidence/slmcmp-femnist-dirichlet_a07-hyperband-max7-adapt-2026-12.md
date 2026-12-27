# Agentic end-to-end supervisor runs: FEMNIST, 3 seeds

Generated 2026-12-27 07:24 UTC by `scripts/paper_campaign.py`.

Each seed is one independent run of the autonomous supervisor on the real
8-Jetson cluster. The on-device SLM (Qwen3.5 4B on the master Jetson) chooses
every improvement step from the allowed tools; fixed rules only start the
baseline, compress a model that met the target and stop the run. Accuracy is
the coordinator's global evaluation of every worker's model on the official
test split (mean over the 8 workers); decisions use the global validation split.

## Goal

| Setting | Value |
|---|---|
| dataset | femnist |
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
| Baseline test accuracy | 72.56% ± 0.31 |
| Best model test accuracy | 75.57% ± 4.24 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 77.25% ± 3.15 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 72.21% | Baseline | directed_ring | 35,518 | 72.21% ± 1.17% | n/a | 0 / 0 / 0 | 0.55 h |
| 17 | completed | 72.53% | ablation_training | mesh | 35,518 | 81.55% ± 0.00% | n/a | 0 / 0 / 0 | 0.47 h |
| 42 | completed | 72.95% | Baseline | directed_ring | 35,518 | 72.95% ± 4.09% | n/a | 0 / 0 / 0 | 0.53 h |

### Seed 2026 (run `4aa11c88-1c37-4516-ae36-12a0716fc017`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 72.31% | 72.21% ± 1.17% | 78.48% |
| ablation_training | completed | star | baseline-lr3x-bs32 | 35,518 | 38.60% | 38.54% ± 15.06% | 49.81% |
| ablation_training | completed | chain | baseline-lr3x-bs64 | 35,518 | 41.39% | 41.30% ± 18.20% | 48.64% |
| ablation_training | completed | star | baseline-lr1x-bs64 | 35,518 | 37.97% | 37.94% ± 13.91% | 45.69% |
| ablation_training | completed | chain | baseline-lr0.3x-bs64 | 35,518 | 40.98% | 40.89% ± 4.04% | 50.35% |
| ablation_training | completed | chain | baseline-lr3x-bs32 | 35,518 | 50.25% | 50.05% ± 6.21% | 57.56% |
| ablation_training | completed | star | baseline-lr1x-bs32 | 35,518 | 33.96% | 34.10% ± 12.89% | 47.93% |
| ablation_training | completed | chain | baseline-lr3x-bs32 | 35,518 | 67.47% | 66.97% ± 2.34% | 76.18% |
| ablation_training | completed | chain | baseline-lr3x-bs64 | 35,518 | 66.45% | 66.29% ± 2.10% | 75.37% |
| ablation_training | completed | chain | baseline-lr3x-bs32 | 35,518 | 69.71% | 69.13% ± 3.23% | 77.95% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 72.31% | 70.48% | 72.21% | 70.56% | – | – | – |
| ablation_training | ablation_training | 38.60% | 1.68% | 38.54% | 1.68% | -33.71 | -33.71 | – |
| ablation_training | ablation_training | 41.39% | 2.42% | 41.30% | 2.38% | +2.78 | -30.93 | – |
| ablation_training | ablation_training | 37.97% | 10.04% | 37.94% | 9.68% | -3.42 | -34.35 | – |
| ablation_training | ablation_training | 40.98% | 30.62% | 40.89% | 31.29% | +3.01 | -31.33 | – |
| ablation_training | ablation_training | 50.25% | 37.91% | 50.05% | 37.77% | +9.27 | -22.07 | – |
| ablation_training | ablation_training | 33.96% | 3.95% | 34.10% | 4.15% | -16.29 | -38.35 | – |
| ablation_training | ablation_training | 67.47% | 64.23% | 66.97% | 63.66% | +33.51 | -4.84 | – |
| ablation_training | ablation_training | 66.45% | 63.51% | 66.29% | 63.61% | -1.02 | -5.86 | – |
| ablation_training | ablation_training | 69.71% | 62.33% | 69.13% | 62.29% | +3.26 | -2.60 | – |

Agent decisions:

1. ablation_training chosen by policy_hyperband: Hyperband trial 1/9 (rung 0, 2 rounds): topology=star, aggregation=fedavg, sync_mode=semi_sync, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 2/9 (rung 0, 2 rounds): topology=chain, aggregation=trimmed_mean, sync_mode=async, lr_factor=3.0, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 3/9 (rung 0, 2 rounds): topology=star, aggregation=uniform, sync_mode=async, lr_factor=1.0, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 4/9 (rung 0, 2 rounds): topology=chain, aggregation=metropolis, sync_mode=semi_sync, lr_factor=0.3, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 5/9 (rung 0, 2 rounds): topology=chain, aggregation=trimmed_mean, sync_mode=sync, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 6/9 (rung 0, 2 rounds): topology=star, aggregation=trimmed_mean, sync_mode=async, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 7/9 (rung 1, 5 rounds): topology=chain, aggregation=trimmed_mean, sync_mode=sync, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 8/9 (rung 1, 5 rounds): topology=chain, aggregation=trimmed_mean, sync_mode=async, lr_factor=3.0, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 9/9 (rung 2, 15 rounds): topology=chain, aggregation=trimmed_mean, sync_mode=sync, lr_factor=3.0, batch_size=32.
1. finish_workflow chosen by policy_hyperband: 9 of 9 configurations trained (hyperband).

Model left on every worker: Baseline (worker1), global val 73.88%, test 74.10%, installed.

### Seed 17 (run `c9861e6c-a1ec-43d2-9a23-9e7c48dbf871`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 72.52% | 72.53% ± 4.62% | 78.32% |
| ablation_training | completed | chain | baseline-lr3x-bs64 | 35,518 | 30.17% | 29.84% ± 16.81% | 35.41% |
| ablation_training | completed | star | baseline-lr0.3x-bs64 | 35,518 | 35.94% | 35.78% ± 5.30% | 46.51% |
| ablation_training | completed | chain | baseline-lr3x-bs32 | 35,518 | 37.07% | 36.97% ± 10.52% | 47.58% |
| ablation_training | completed | star | baseline-lr1x-bs64 | 35,518 | 33.91% | 33.60% ± 14.81% | 42.48% |
| ablation_training | completed | mesh | baseline-lr1x-bs64 | 35,518 | 64.09% | 64.43% ± 0.00% | 64.30% |
| ablation_training | completed | chain | baseline-lr1x-bs32 | 35,518 | 26.34% | 26.24% ± 15.77% | 30.63% |
| ablation_training | completed | mesh | baseline-lr1x-bs64 | 35,518 | 78.51% | 78.75% ± 0.00% | 78.64% |
| ablation_training | completed | chain | baseline-lr3x-bs32 | 35,518 | 60.49% | 60.69% ± 7.60% | 68.63% |
| ablation_training | completed | mesh | baseline-lr1x-bs64 | 35,518 | 81.20% | 81.55% ± 0.00% | 81.53% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 72.52% | 62.61% | 72.53% | 62.26% | – | – | – |
| ablation_training | ablation_training | 30.17% | 3.97% | 29.84% | 3.94% | -42.35 | -42.35 | – |
| ablation_training | ablation_training | 35.94% | 27.89% | 35.78% | 27.53% | +5.76 | -36.58 | – |
| ablation_training | ablation_training | 37.07% | 18.34% | 36.97% | 17.73% | +1.13 | -35.45 | – |
| ablation_training | ablation_training | 33.91% | 8.75% | 33.60% | 9.13% | -3.16 | -38.61 | – |
| ablation_training | ablation_training | 64.09% | 64.09% | 64.43% | 64.43% | +30.18 | -8.43 | – |
| ablation_training | ablation_training | 26.34% | 1.87% | 26.24% | 1.83% | -37.75 | -46.18 | – |
| ablation_training | ablation_training | 78.51% | 78.51% | 78.75% | 78.75% | +52.17 | +5.99 | – |
| ablation_training | ablation_training | 60.49% | 45.16% | 60.69% | 45.71% | -18.03 | -12.03 | – |
| ablation_training | ablation_training | 81.20% | 81.20% | 81.55% | 81.55% | +20.71 | +8.68 | – |

Agent decisions:

1. ablation_training chosen by policy_hyperband: Hyperband trial 1/9 (rung 0, 2 rounds): topology=chain, aggregation=uniform, sync_mode=async, lr_factor=3.0, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 2/9 (rung 0, 2 rounds): topology=star, aggregation=trimmed_mean, sync_mode=sync, lr_factor=0.3, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 3/9 (rung 0, 2 rounds): topology=chain, aggregation=metropolis, sync_mode=sync, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 4/9 (rung 0, 2 rounds): topology=star, aggregation=fedavg, sync_mode=async, lr_factor=1.0, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 5/9 (rung 0, 2 rounds): topology=mesh, aggregation=trimmed_mean, sync_mode=semi_sync, lr_factor=1.0, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 6/9 (rung 0, 2 rounds): topology=chain, aggregation=uniform, sync_mode=async, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 7/9 (rung 1, 5 rounds): topology=mesh, aggregation=trimmed_mean, sync_mode=semi_sync, lr_factor=1.0, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 8/9 (rung 1, 5 rounds): topology=chain, aggregation=metropolis, sync_mode=sync, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 9/9 (rung 2, 15 rounds): topology=mesh, aggregation=trimmed_mean, sync_mode=semi_sync, lr_factor=1.0, batch_size=64.
1. finish_workflow chosen by policy_hyperband: 9 of 9 configurations trained (hyperband).

Model left on every worker: ablation_training (worker1), global val 81.20%, test 81.55%, installed.

### Seed 42 (run `81cf3119-2892-4909-b8fc-fcaccc150bcf`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 73.24% | 72.95% ± 4.09% | 76.89% |
| ablation_training | completed | chain | baseline-lr3x-bs64 | 35,518 | 44.55% | 44.72% ± 11.39% | 52.99% |
| ablation_training | completed | bidirectional_ring | baseline-lr1x-bs32 | 35,518 | 33.56% | 33.58% ± 9.11% | 41.11% |
| ablation_training | completed | bidirectional_ring | baseline-lr0.3x-bs64 | 35,518 | 34.82% | 34.78% ± 7.57% | 49.28% |
| ablation_training | completed | bidirectional_ring | baseline-lr0.3x-bs32 | 35,518 | 46.16% | 46.10% ± 6.31% | 54.95% |
| ablation_training | completed | star | baseline-lr1x-bs32 | 35,518 | 39.39% | 39.41% ± 18.90% | 48.22% |
| ablation_training | completed | chain | baseline-lr0.3x-bs64 | 35,518 | 34.87% | 34.81% ± 3.36% | 48.56% |
| ablation_training | completed | bidirectional_ring | baseline-lr0.3x-bs32 | 35,518 | 67.06% | 67.26% ± 1.37% | 72.09% |
| ablation_training | completed | chain | baseline-lr3x-bs64 | 35,518 | 68.22% | 68.05% ± 4.17% | 74.73% |
| ablation_training | completed | chain | baseline-lr3x-bs64 | 35,518 | 72.59% | 72.67% ± 2.31% | 77.81% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 73.24% | 63.39% | 72.95% | 62.64% | – | – | – |
| ablation_training | ablation_training | 44.55% | 27.19% | 44.72% | 27.55% | -28.69 | -28.69 | – |
| ablation_training | ablation_training | 33.56% | 19.02% | 33.58% | 19.60% | -10.99 | -39.68 | – |
| ablation_training | ablation_training | 34.82% | 24.72% | 34.78% | 25.20% | +1.26 | -38.42 | – |
| ablation_training | ablation_training | 46.16% | 37.41% | 46.10% | 36.69% | +11.34 | -27.08 | – |
| ablation_training | ablation_training | 39.39% | 9.47% | 39.41% | 9.59% | -6.76 | -33.84 | – |
| ablation_training | ablation_training | 34.87% | 30.96% | 34.81% | 30.65% | -4.52 | -38.36 | – |
| ablation_training | ablation_training | 67.06% | 64.51% | 67.26% | 65.17% | +32.18 | -6.18 | – |
| ablation_training | ablation_training | 68.22% | 60.68% | 68.05% | 60.56% | +1.16 | -5.02 | – |
| ablation_training | ablation_training | 72.59% | 69.41% | 72.67% | 69.12% | +4.37 | -0.64 | – |

Agent decisions:

1. ablation_training chosen by policy_hyperband: Hyperband trial 1/9 (rung 0, 2 rounds): topology=chain, aggregation=uniform, sync_mode=sync, lr_factor=3.0, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 2/9 (rung 0, 2 rounds): topology=bidirectional_ring, aggregation=uniform, sync_mode=sync, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 3/9 (rung 0, 2 rounds): topology=bidirectional_ring, aggregation=trimmed_mean, sync_mode=sync, lr_factor=0.3, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 4/9 (rung 0, 2 rounds): topology=bidirectional_ring, aggregation=metropolis, sync_mode=semi_sync, lr_factor=0.3, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 5/9 (rung 0, 2 rounds): topology=star, aggregation=uniform, sync_mode=async, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 6/9 (rung 0, 2 rounds): topology=chain, aggregation=metropolis, sync_mode=sync, lr_factor=0.3, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 7/9 (rung 1, 5 rounds): topology=bidirectional_ring, aggregation=metropolis, sync_mode=semi_sync, lr_factor=0.3, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 8/9 (rung 1, 5 rounds): topology=chain, aggregation=uniform, sync_mode=sync, lr_factor=3.0, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 9/9 (rung 2, 15 rounds): topology=chain, aggregation=uniform, sync_mode=sync, lr_factor=3.0, batch_size=64.
1. finish_workflow chosen by policy_hyperband: 9 of 9 configurations trained (hyperband).

Model left on every worker: Baseline (worker1), global val 76.15%, test 76.10%, installed.
