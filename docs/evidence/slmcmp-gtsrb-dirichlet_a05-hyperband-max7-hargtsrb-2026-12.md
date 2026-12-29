# Agentic end-to-end supervisor runs: GTSRB, 3 seeds

Generated 2026-12-28 09:24 UTC by `scripts/paper_campaign.py`.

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
| dataset_split | dirichlet_a05 |
| rounds | 15 |
| local_epochs | 5 |
| measure_each_step | True |
| decision_policy | hyperband |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 82.53% ± 1.40 |
| Best model test accuracy | 86.19% ± 3.74 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 89.46% ± 1.45 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 83.91% | ablation_training | bidirectional_ring | 33,643 | 84.05% ± 3.25% | n/a | 0 / 0 / 0 | 0.47 h |
| 17 | completed | 80.62% | ablation_training | mesh | 33,643 | 91.45% ± 0.00% | n/a | 0 / 0 / 0 | 0.48 h |
| 42 | completed | 83.06% | Baseline | directed_ring | 33,643 | 83.06% ± 2.93% | n/a | 0 / 0 / 0 | 0.47 h |

### Seed 2026 (run `35f1851d-02b1-4047-9338-55f3ab2d079a`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 33,643 | 88.69% | 83.91% ± 2.30% | 92.57% |
| ablation_training | completed | star | baseline-lr1x-bs32 | 33,643 | 28.82% | 27.17% ± 5.92% | 35.91% |
| ablation_training | completed | bidirectional_ring | baseline-lr1x-bs32 | 33,643 | 40.68% | 37.57% ± 5.43% | 50.60% |
| ablation_training | completed | bidirectional_ring | baseline-lr1x-bs32 | 33,643 | 40.01% | 36.48% ± 4.65% | 54.72% |
| ablation_training | completed | bidirectional_ring | baseline-lr3x-bs32 | 33,643 | 25.82% | 24.57% ± 3.31% | 35.46% |
| ablation_training | completed | bidirectional_ring | baseline-lr3x-bs32 | 33,643 | 28.16% | 26.85% ± 1.52% | 36.58% |
| ablation_training | completed | chain | baseline-lr0.3x-bs32 | 33,643 | 23.62% | 20.97% ± 4.24% | 32.14% |
| ablation_training | completed | bidirectional_ring | baseline-lr1x-bs32 | 33,643 | 73.21% | 67.95% ± 6.38% | 82.02% |
| ablation_training | completed | bidirectional_ring | baseline-lr1x-bs32 | 33,643 | 67.37% | 61.29% ± 6.09% | 88.06% |
| ablation_training | completed | bidirectional_ring | baseline-lr1x-bs32 | 33,643 | 89.68% | 84.05% ± 3.25% | 92.83% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 88.69% | 82.53% | 83.91% | 79.07% | – | – | – |
| ablation_training | ablation_training | 28.82% | 21.68% | 27.17% | 19.72% | -59.87 | -59.87 | – |
| ablation_training | ablation_training | 40.68% | 33.92% | 37.57% | 31.26% | +11.86 | -48.01 | – |
| ablation_training | ablation_training | 40.01% | 30.30% | 36.48% | 28.02% | -0.67 | -48.68 | – |
| ablation_training | ablation_training | 25.82% | 21.27% | 24.57% | 19.30% | -14.19 | -62.87 | – |
| ablation_training | ablation_training | 28.16% | 25.94% | 26.85% | 24.94% | +2.34 | -60.53 | – |
| ablation_training | ablation_training | 23.62% | 17.14% | 20.97% | 16.51% | -4.54 | -65.07 | – |
| ablation_training | ablation_training | 73.21% | 63.76% | 67.95% | 58.73% | +49.59 | -15.48 | – |
| ablation_training | ablation_training | 67.37% | 55.55% | 61.29% | 49.46% | -5.83 | -21.32 | – |
| ablation_training | ablation_training | 89.68% | 85.23% | 84.05% | 79.23% | +22.31 | +0.99 | – |

Agent decisions:

1. ablation_training chosen by policy_hyperband: Hyperband trial 1/9 (rung 0, 2 rounds): topology=star, aggregation=uniform, sync_mode=async, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 2/9 (rung 0, 2 rounds): topology=bidirectional_ring, aggregation=fedavg, sync_mode=semi_sync, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 3/9 (rung 0, 2 rounds): topology=bidirectional_ring, aggregation=trimmed_mean, sync_mode=sync, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 4/9 (rung 0, 2 rounds): topology=bidirectional_ring, aggregation=uniform, sync_mode=sync, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 5/9 (rung 0, 2 rounds): topology=bidirectional_ring, aggregation=uniform, sync_mode=semi_sync, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 6/9 (rung 0, 2 rounds): topology=chain, aggregation=trimmed_mean, sync_mode=async, lr_factor=0.3, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 7/9 (rung 1, 5 rounds): topology=bidirectional_ring, aggregation=fedavg, sync_mode=semi_sync, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 8/9 (rung 1, 5 rounds): topology=bidirectional_ring, aggregation=trimmed_mean, sync_mode=sync, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 9/9 (rung 2, 15 rounds): topology=bidirectional_ring, aggregation=fedavg, sync_mode=semi_sync, lr_factor=1.0, batch_size=32.
1. finish_workflow chosen by policy_hyperband: 9 of 9 configurations trained (hyperband).

Model left on every worker: ablation_training (worker8), global val 93.19%, test 88.92%, installed.

### Seed 17 (run `3e6f6641-965d-4146-824d-e416010f7ea5`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 33,643 | 85.73% | 80.62% ± 2.36% | 90.33% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 33,643 | 53.10% | 50.55% ± 0.00% | 51.89% |
| ablation_training | completed | bidirectional_ring | baseline-lr1x-bs32 | 33,643 | 43.40% | 39.92% ± 3.63% | 63.99% |
| ablation_training | completed | mesh | baseline-lr3x-bs32 | 33,643 | 20.63% | 19.87% ± 8.79% | 20.89% |
| ablation_training | completed | chain | baseline-lr1x-bs32 | 33,643 | 39.02% | 36.60% ± 7.92% | 55.76% |
| ablation_training | completed | bidirectional_ring | baseline-lr3x-bs32 | 33,643 | 23.79% | 22.97% ± 10.79% | 32.78% |
| ablation_training | completed | chain | baseline-lr1x-bs32 | 33,643 | 49.58% | 46.23% ± 5.22% | 64.27% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 33,643 | 87.50% | 82.91% ± 0.00% | 87.94% |
| ablation_training | completed | chain | baseline-lr1x-bs32 | 33,643 | 72.55% | 68.29% ± 3.77% | 84.61% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 33,643 | 96.79% | 91.45% ± 0.00% | 96.87% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 85.73% | 81.10% | 80.62% | 76.88% | – | – | – |
| ablation_training | ablation_training | 53.10% | 53.10% | 50.55% | 50.55% | -32.63 | -32.63 | – |
| ablation_training | ablation_training | 43.40% | 35.73% | 39.92% | 33.25% | -9.69 | -42.32 | – |
| ablation_training | ablation_training | 20.63% | 10.15% | 19.87% | 10.15% | -22.77 | -65.10 | – |
| ablation_training | ablation_training | 39.02% | 22.77% | 36.60% | 21.45% | +18.39 | -46.70 | – |
| ablation_training | ablation_training | 23.79% | 7.52% | 22.97% | 8.35% | -15.23 | -61.93 | – |
| ablation_training | ablation_training | 49.58% | 41.21% | 46.23% | 38.04% | +25.79 | -36.15 | – |
| ablation_training | ablation_training | 87.50% | 87.50% | 82.91% | 82.91% | +37.92 | +1.78 | – |
| ablation_training | ablation_training | 72.55% | 62.89% | 68.29% | 60.02% | -14.95 | -13.17 | – |
| ablation_training | ablation_training | 96.79% | 96.79% | 91.45% | 91.45% | +24.23 | +11.06 | – |

Agent decisions:

1. ablation_training chosen by policy_hyperband: Hyperband trial 1/9 (rung 0, 2 rounds): topology=mesh, aggregation=fedavg, sync_mode=sync, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 2/9 (rung 0, 2 rounds): topology=bidirectional_ring, aggregation=trimmed_mean, sync_mode=semi_sync, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 3/9 (rung 0, 2 rounds): topology=mesh, aggregation=fedavg, sync_mode=async, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 4/9 (rung 0, 2 rounds): topology=chain, aggregation=fedavg, sync_mode=async, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 5/9 (rung 0, 2 rounds): topology=bidirectional_ring, aggregation=fedavg, sync_mode=async, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 6/9 (rung 0, 2 rounds): topology=chain, aggregation=fedavg, sync_mode=sync, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 7/9 (rung 1, 5 rounds): topology=mesh, aggregation=fedavg, sync_mode=sync, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 8/9 (rung 1, 5 rounds): topology=chain, aggregation=fedavg, sync_mode=sync, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 9/9 (rung 2, 15 rounds): topology=mesh, aggregation=fedavg, sync_mode=sync, lr_factor=1.0, batch_size=32.
1. finish_workflow chosen by policy_hyperband: 9 of 9 configurations trained (hyperband).

Model left on every worker: ablation_training (worker1), global val 96.79%, test 91.45%, installed.

### Seed 42 (run `7ff7a33c-4dc8-41d8-8fd9-1754d2e082a2`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 33,643 | 86.92% | 83.06% ± 2.93% | 93.18% |
| ablation_training | completed | chain | baseline-lr3x-bs32 | 33,643 | 41.87% | 39.61% ± 9.75% | 58.55% |
| ablation_training | completed | directed_ring | baseline-lr0.3x-bs32 | 33,643 | 29.86% | 28.33% ± 7.41% | 44.06% |
| ablation_training | completed | star | baseline-lr1x-bs32 | 33,643 | 38.18% | 36.53% ± 5.04% | 53.85% |
| ablation_training | completed | bidirectional_ring | baseline-lr3x-bs32 | 33,643 | 31.25% | 30.84% ± 9.29% | 44.68% |
| ablation_training | completed | star | baseline-lr0.3x-bs32 | 33,643 | 30.23% | 29.12% ± 3.88% | 44.58% |
| ablation_training | completed | bidirectional_ring | baseline-lr3x-bs32 | 33,643 | 33.85% | 33.09% ± 6.24% | 47.56% |
| ablation_training | completed | chain | baseline-lr3x-bs32 | 33,643 | 69.60% | 64.83% ± 12.69% | 82.56% |
| ablation_training | completed | star | baseline-lr1x-bs32 | 33,643 | 68.82% | 64.94% ± 5.12% | 82.17% |
| ablation_training | completed | chain | baseline-lr3x-bs32 | 33,643 | 81.86% | 77.18% ± 9.75% | 90.55% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 86.92% | 83.24% | 83.06% | 78.42% | – | – | – |
| ablation_training | ablation_training | 41.87% | 17.90% | 39.61% | 18.69% | -45.05 | -45.05 | – |
| ablation_training | ablation_training | 29.86% | 22.29% | 28.33% | 21.93% | -12.01 | -57.06 | – |
| ablation_training | ablation_training | 38.18% | 30.86% | 36.53% | 28.12% | +8.32 | -48.74 | – |
| ablation_training | ablation_training | 31.25% | 20.48% | 30.84% | 21.38% | -6.93 | -55.67 | – |
| ablation_training | ablation_training | 30.23% | 23.72% | 29.12% | 23.82% | -1.03 | -56.69 | – |
| ablation_training | ablation_training | 33.85% | 27.42% | 33.09% | 27.09% | +3.62 | -53.07 | – |
| ablation_training | ablation_training | 69.60% | 36.65% | 64.83% | 33.01% | +35.75 | -17.32 | – |
| ablation_training | ablation_training | 68.82% | 60.24% | 64.94% | 57.05% | -0.78 | -18.09 | – |
| ablation_training | ablation_training | 81.86% | 57.82% | 77.18% | 53.67% | +13.03 | -5.06 | – |

Agent decisions:

1. ablation_training chosen by policy_hyperband: Hyperband trial 1/9 (rung 0, 2 rounds): topology=chain, aggregation=fedavg, sync_mode=semi_sync, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 2/9 (rung 0, 2 rounds): topology=directed_ring, aggregation=uniform, sync_mode=semi_sync, lr_factor=0.3, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 3/9 (rung 0, 2 rounds): topology=star, aggregation=uniform, sync_mode=sync, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 4/9 (rung 0, 2 rounds): topology=bidirectional_ring, aggregation=uniform, sync_mode=semi_sync, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 5/9 (rung 0, 2 rounds): topology=star, aggregation=uniform, sync_mode=sync, lr_factor=0.3, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 6/9 (rung 0, 2 rounds): topology=bidirectional_ring, aggregation=metropolis, sync_mode=semi_sync, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 7/9 (rung 1, 5 rounds): topology=chain, aggregation=fedavg, sync_mode=semi_sync, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 8/9 (rung 1, 5 rounds): topology=star, aggregation=uniform, sync_mode=sync, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 9/9 (rung 2, 15 rounds): topology=chain, aggregation=fedavg, sync_mode=semi_sync, lr_factor=3.0, batch_size=32.
1. finish_workflow chosen by policy_hyperband: 9 of 9 configurations trained (hyperband).

Model left on every worker: Baseline (worker7), global val 91.69%, test 88.02%, installed.
