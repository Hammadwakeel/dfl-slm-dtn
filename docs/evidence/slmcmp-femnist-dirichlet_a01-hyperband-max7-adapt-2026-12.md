# Agentic end-to-end supervisor runs: FEMNIST, 3 seeds

Generated 2026-12-26 08:49 UTC by `scripts/paper_campaign.py`.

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
| dataset_split | dirichlet_a01 |
| rounds | 15 |
| local_epochs | 5 |
| measure_each_step | True |
| decision_policy | hyperband |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 38.19% ± 3.27 |
| Best model test accuracy | 48.75% ± 14.89 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 52.99% ± 12.00 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 41.63% | ablation_training | mesh | 35,518 | 69.78% ± 0.00% | n/a | 0 / 0 / 0 | 0.64 h |
| 17 | completed | 33.79% | ablation_training | directed_ring | 35,518 | 37.32% ± 4.54% | n/a | 0 / 0 / 0 | 0.61 h |
| 42 | completed | 39.16% | Baseline | directed_ring | 35,518 | 39.16% ± 5.26% | n/a | 0 / 0 / 0 | 0.63 h |

### Seed 2026 (run `a08c0173-4996-4b67-83ed-7ec5faadc419`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 41.74% | 41.63% ± 1.56% | 59.67% |
| ablation_training | completed | mesh | baseline-lr3x-bs32 | 35,518 | 25.40% | 25.44% ± 0.00% | 23.34% |
| ablation_training | completed | mesh | baseline-lr3x-bs32 | 35,518 | 19.44% | 19.16% ± 0.00% | 18.34% |
| ablation_training | completed | star | baseline-lr1x-bs64 | 35,518 | 22.12% | 21.93% ± 5.99% | 25.41% |
| ablation_training | completed | chain | baseline-lr3x-bs64 | 35,518 | 15.66% | 15.72% ± 9.04% | 32.99% |
| ablation_training | completed | directed_ring | baseline-lr0.3x-bs32 | 35,518 | 18.63% | 18.67% ± 4.50% | 39.77% |
| ablation_training | completed | star | baseline-lr3x-bs32 | 35,518 | 25.32% | 25.16% ± 9.81% | 71.36% |
| ablation_training | completed | mesh | baseline-lr3x-bs32 | 35,518 | 52.99% | 52.48% ± 0.00% | 54.35% |
| ablation_training | completed | star | baseline-lr3x-bs32 | 35,518 | 27.54% | 27.41% ± 10.64% | 72.94% |
| ablation_training | completed | mesh | baseline-lr3x-bs32 | 35,518 | 69.34% | 69.78% ± 0.00% | 71.53% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 41.74% | 39.91% | 41.63% | 39.99% | – | – | – |
| ablation_training | ablation_training | 25.40% | 25.40% | 25.44% | 25.44% | -16.34 | -16.34 | – |
| ablation_training | ablation_training | 19.44% | 19.44% | 19.16% | 19.16% | -5.97 | -22.31 | – |
| ablation_training | ablation_training | 22.12% | 10.25% | 21.93% | 9.71% | +2.68 | -19.63 | – |
| ablation_training | ablation_training | 15.66% | 1.68% | 15.72% | 1.69% | -6.46 | -26.08 | – |
| ablation_training | ablation_training | 18.63% | 13.72% | 18.67% | 13.41% | +2.97 | -23.12 | – |
| ablation_training | ablation_training | 25.32% | 5.20% | 25.16% | 5.24% | +6.69 | -16.43 | – |
| ablation_training | ablation_training | 52.99% | 52.99% | 52.48% | 52.48% | +27.68 | +11.25 | – |
| ablation_training | ablation_training | 27.54% | 1.82% | 27.41% | 1.75% | -25.45 | -14.20 | – |
| ablation_training | ablation_training | 69.34% | 69.34% | 69.78% | 69.78% | +41.80 | +27.60 | – |

Agent decisions:

1. ablation_training chosen by policy_hyperband: Hyperband trial 1/9 (rung 0, 2 rounds): topology=mesh, aggregation=metropolis, sync_mode=semi_sync, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 2/9 (rung 0, 2 rounds): topology=mesh, aggregation=uniform, sync_mode=semi_sync, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 3/9 (rung 0, 2 rounds): topology=star, aggregation=trimmed_mean, sync_mode=sync, lr_factor=1.0, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 4/9 (rung 0, 2 rounds): topology=chain, aggregation=metropolis, sync_mode=sync, lr_factor=3.0, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 5/9 (rung 0, 2 rounds): topology=directed_ring, aggregation=metropolis, sync_mode=async, lr_factor=0.3, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 6/9 (rung 0, 2 rounds): topology=star, aggregation=metropolis, sync_mode=semi_sync, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 7/9 (rung 1, 5 rounds): topology=mesh, aggregation=metropolis, sync_mode=semi_sync, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 8/9 (rung 1, 5 rounds): topology=star, aggregation=metropolis, sync_mode=semi_sync, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 9/9 (rung 2, 15 rounds): topology=mesh, aggregation=metropolis, sync_mode=semi_sync, lr_factor=3.0, batch_size=32.
1. finish_workflow chosen by policy_hyperband: 9 of 9 configurations trained (hyperband).

Model left on every worker: ablation_training (worker1), global val 69.34%, test 69.78%, installed.

### Seed 17 (run `74c9af9c-a002-428c-af3f-8c3ac2ea99d0`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 34.09% | 33.79% ± 5.11% | 35.12% |
| ablation_training | completed | bidirectional_ring | baseline-lr3x-bs32 | 35,518 | 11.67% | 11.71% ± 8.49% | 23.78% |
| ablation_training | completed | directed_ring | baseline-lr0.3x-bs32 | 35,518 | 12.22% | 12.10% ± 6.69% | 15.31% |
| ablation_training | completed | bidirectional_ring | baseline-lr3x-bs32 | 35,518 | 5.39% | 5.40% ± 3.37% | 15.52% |
| ablation_training | completed | chain | baseline-lr0.3x-bs64 | 35,518 | 8.60% | 8.43% ± 3.99% | 24.42% |
| ablation_training | completed | directed_ring | baseline-lr0.3x-bs64 | 35,518 | 13.91% | 13.98% ± 8.84% | 18.87% |
| ablation_training | completed | mesh | baseline-lr3x-bs64 | 35,518 | 10.30% | 10.06% ± 0.00% | 10.85% |
| ablation_training | completed | directed_ring | baseline-lr0.3x-bs64 | 35,518 | 24.15% | 24.23% ± 4.95% | 24.39% |
| ablation_training | completed | directed_ring | baseline-lr0.3x-bs32 | 35,518 | 20.88% | 20.75% ± 3.52% | 29.75% |
| ablation_training | completed | directed_ring | baseline-lr0.3x-bs64 | 35,518 | 37.82% | 37.32% ± 4.54% | 44.26% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 34.09% | 28.00% | 33.79% | 27.85% | – | – | – |
| ablation_training | ablation_training | 11.67% | 2.85% | 11.71% | 2.82% | -22.42 | -22.42 | – |
| ablation_training | ablation_training | 12.22% | 3.77% | 12.10% | 3.60% | +0.54 | -21.87 | – |
| ablation_training | ablation_training | 5.39% | 1.08% | 5.40% | 1.09% | -6.82 | -28.70 | – |
| ablation_training | ablation_training | 8.60% | 2.07% | 8.43% | 2.37% | +3.20 | -25.50 | – |
| ablation_training | ablation_training | 13.91% | 2.70% | 13.98% | 2.56% | +5.31 | -20.18 | – |
| ablation_training | ablation_training | 10.30% | 10.30% | 10.06% | 10.06% | -3.60 | -23.79 | – |
| ablation_training | ablation_training | 24.15% | 18.40% | 24.23% | 17.94% | +13.85 | -9.94 | – |
| ablation_training | ablation_training | 20.88% | 16.47% | 20.75% | 16.19% | -3.27 | -13.21 | – |
| ablation_training | ablation_training | 37.82% | 29.80% | 37.32% | 29.21% | +16.95 | +3.73 | – |

Agent decisions:

1. ablation_training chosen by policy_hyperband: Hyperband trial 1/9 (rung 0, 2 rounds): topology=bidirectional_ring, aggregation=fedavg, sync_mode=sync, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 2/9 (rung 0, 2 rounds): topology=directed_ring, aggregation=trimmed_mean, sync_mode=async, lr_factor=0.3, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 3/9 (rung 0, 2 rounds): topology=bidirectional_ring, aggregation=uniform, sync_mode=async, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 4/9 (rung 0, 2 rounds): topology=chain, aggregation=trimmed_mean, sync_mode=async, lr_factor=0.3, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 5/9 (rung 0, 2 rounds): topology=directed_ring, aggregation=fedavg, sync_mode=sync, lr_factor=0.3, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 6/9 (rung 0, 2 rounds): topology=mesh, aggregation=metropolis, sync_mode=semi_sync, lr_factor=3.0, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 7/9 (rung 1, 5 rounds): topology=directed_ring, aggregation=fedavg, sync_mode=sync, lr_factor=0.3, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 8/9 (rung 1, 5 rounds): topology=directed_ring, aggregation=trimmed_mean, sync_mode=async, lr_factor=0.3, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 9/9 (rung 2, 15 rounds): topology=directed_ring, aggregation=fedavg, sync_mode=sync, lr_factor=0.3, batch_size=64.
1. finish_workflow chosen by policy_hyperband: 9 of 9 configurations trained (hyperband).

Model left on every worker: ablation_training (worker6), global val 42.84%, test 42.42%, installed.

### Seed 42 (run `30788772-fab9-4bdf-83c0-7fa3d01e838e`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 39.18% | 39.16% ± 5.26% | 54.80% |
| ablation_training | completed | mesh | baseline-lr0.3x-bs32 | 35,518 | 3.64% | 3.73% ± 1.42% | 6.08% |
| ablation_training | completed | star | baseline-lr1x-bs32 | 35,518 | 24.89% | 24.82% ± 11.17% | 78.33% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs64 | 35,518 | 19.78% | 19.71% ± 11.08% | 30.86% |
| ablation_training | completed | chain | baseline-lr0.3x-bs64 | 35,518 | 12.27% | 12.22% ± 6.00% | 32.29% |
| ablation_training | completed | bidirectional_ring | baseline-lr3x-bs32 | 35,518 | 18.36% | 18.09% ± 14.74% | 32.45% |
| ablation_training | completed | star | baseline-lr0.3x-bs64 | 35,518 | 17.57% | 17.50% ± 10.71% | 66.64% |
| ablation_training | completed | star | baseline-lr1x-bs32 | 35,518 | 25.99% | 25.86% ± 11.96% | 78.89% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs64 | 35,518 | 26.05% | 26.01% ± 9.38% | 37.04% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs64 | 35,518 | 38.52% | 38.33% ± 5.23% | 57.70% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 39.18% | 32.57% | 39.16% | 32.49% | – | – | – |
| ablation_training | ablation_training | 3.64% | 2.68% | 3.73% | 2.85% | -35.53 | -35.53 | – |
| ablation_training | ablation_training | 24.89% | 3.88% | 24.82% | 3.84% | +21.25 | -14.29 | – |
| ablation_training | ablation_training | 19.78% | 7.07% | 19.71% | 7.04% | -5.11 | -19.40 | – |
| ablation_training | ablation_training | 12.27% | 5.95% | 12.22% | 6.02% | -7.51 | -26.91 | – |
| ablation_training | ablation_training | 18.36% | 2.72% | 18.09% | 2.62% | +6.09 | -20.82 | – |
| ablation_training | ablation_training | 17.57% | 2.50% | 17.50% | 2.35% | -0.79 | -21.61 | – |
| ablation_training | ablation_training | 25.99% | 1.95% | 25.86% | 1.95% | +8.42 | -13.19 | – |
| ablation_training | ablation_training | 26.05% | 13.32% | 26.01% | 13.11% | +0.07 | -13.12 | – |
| ablation_training | ablation_training | 38.52% | 30.89% | 38.33% | 30.56% | +12.46 | -0.66 | – |

Agent decisions:

1. ablation_training chosen by policy_hyperband: Hyperband trial 1/9 (rung 0, 2 rounds): topology=mesh, aggregation=metropolis, sync_mode=async, lr_factor=0.3, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 2/9 (rung 0, 2 rounds): topology=star, aggregation=metropolis, sync_mode=sync, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 3/9 (rung 0, 2 rounds): topology=directed_ring, aggregation=trimmed_mean, sync_mode=semi_sync, lr_factor=1.0, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 4/9 (rung 0, 2 rounds): topology=chain, aggregation=metropolis, sync_mode=async, lr_factor=0.3, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 5/9 (rung 0, 2 rounds): topology=bidirectional_ring, aggregation=fedavg, sync_mode=sync, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 6/9 (rung 0, 2 rounds): topology=star, aggregation=metropolis, sync_mode=async, lr_factor=0.3, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 7/9 (rung 1, 5 rounds): topology=star, aggregation=metropolis, sync_mode=sync, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 8/9 (rung 1, 5 rounds): topology=directed_ring, aggregation=trimmed_mean, sync_mode=semi_sync, lr_factor=1.0, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 9/9 (rung 2, 15 rounds): topology=directed_ring, aggregation=trimmed_mean, sync_mode=semi_sync, lr_factor=1.0, batch_size=64.
1. finish_workflow chosen by policy_hyperband: 9 of 9 configurations trained (hyperband).

Model left on every worker: Baseline (worker3), global val 47.11%, test 46.77%, installed.
