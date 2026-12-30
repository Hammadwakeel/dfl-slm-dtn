# Agentic end-to-end supervisor runs: GTSRB, 3 seeds

Generated 2026-12-30 02:32 UTC by `scripts/paper_campaign.py`.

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
| dataset_split | dirichlet_a01 |
| rounds | 15 |
| local_epochs | 5 |
| measure_each_step | True |
| decision_policy | hyperband |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 47.60% ± 2.21 |
| Best model test accuracy | 65.65% ± 14.97 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 70.66% ± 7.89 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 49.13% | ablation_training | mesh | 33,643 | 76.46% ± 0.00% | n/a | 0 / 0 / 0 | 0.56 h |
| 17 | completed | 49.20% | ablation_training | mesh | 33,643 | 76.01% ± 0.00% | n/a | 0 / 0 / 0 | 0.56 h |
| 42 | completed | 44.48% | Baseline | directed_ring | 33,643 | 44.48% ± 6.97% | n/a | 0 / 0 / 0 | 0.52 h |

### Seed 2026 (run `2960d2c7-0294-46f1-b72f-8742a94a1f87`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 33,643 | 51.59% | 49.13% ± 8.86% | 54.73% |
| ablation_training | completed | bidirectional_ring | baseline-lr3x-bs32 | 33,643 | 12.79% | 12.34% ± 5.33% | 19.07% |
| ablation_training | completed | star | baseline-lr0.3x-bs32 | 33,643 | 13.34% | 11.82% ± 3.44% | 34.98% |
| ablation_training | completed | chain | baseline-lr1x-bs32 | 33,643 | 15.74% | 14.81% ± 6.16% | 23.57% |
| ablation_training | completed | mesh | baseline-lr3x-bs32 | 33,643 | 5.69% | 5.83% ± 0.00% | 5.03% |
| ablation_training | completed | star | baseline-lr3x-bs32 | 33,643 | 14.62% | 14.04% ± 8.77% | 34.69% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 33,643 | 17.73% | 16.73% ± 0.00% | 17.17% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 33,643 | 55.80% | 50.32% ± 0.00% | 51.86% |
| ablation_training | completed | chain | baseline-lr1x-bs32 | 33,643 | 27.92% | 26.08% ± 8.15% | 47.48% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 33,643 | 80.69% | 76.46% ± 0.00% | 77.45% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 51.59% | 35.20% | 49.13% | 32.38% | – | – | – |
| ablation_training | ablation_training | 12.79% | 6.25% | 12.34% | 5.97% | -38.80 | -38.80 | – |
| ablation_training | ablation_training | 13.34% | 7.35% | 11.82% | 6.94% | +0.54 | -38.26 | – |
| ablation_training | ablation_training | 15.74% | 9.61% | 14.81% | 8.29% | +2.40 | -35.85 | – |
| ablation_training | ablation_training | 5.69% | 5.69% | 5.83% | 5.83% | -10.05 | -45.91 | – |
| ablation_training | ablation_training | 14.62% | 4.08% | 14.04% | 4.47% | +8.93 | -36.97 | – |
| ablation_training | ablation_training | 17.73% | 17.73% | 16.73% | 16.73% | +3.11 | -33.87 | – |
| ablation_training | ablation_training | 55.80% | 55.80% | 50.32% | 50.32% | +38.08 | +4.21 | – |
| ablation_training | ablation_training | 27.92% | 20.58% | 26.08% | 18.95% | -27.89 | -23.68 | – |
| ablation_training | ablation_training | 80.69% | 80.69% | 76.46% | 76.46% | +52.78 | +29.10 | – |

Agent decisions:

1. ablation_training chosen by policy_hyperband: Hyperband trial 1/9 (rung 0, 2 rounds): topology=bidirectional_ring, aggregation=uniform, sync_mode=semi_sync, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 2/9 (rung 0, 2 rounds): topology=star, aggregation=uniform, sync_mode=semi_sync, lr_factor=0.3, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 3/9 (rung 0, 2 rounds): topology=chain, aggregation=uniform, sync_mode=async, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 4/9 (rung 0, 2 rounds): topology=mesh, aggregation=uniform, sync_mode=semi_sync, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 5/9 (rung 0, 2 rounds): topology=star, aggregation=trimmed_mean, sync_mode=async, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 6/9 (rung 0, 2 rounds): topology=mesh, aggregation=uniform, sync_mode=semi_sync, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 7/9 (rung 1, 5 rounds): topology=mesh, aggregation=uniform, sync_mode=semi_sync, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 8/9 (rung 1, 5 rounds): topology=chain, aggregation=uniform, sync_mode=async, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 9/9 (rung 2, 15 rounds): topology=mesh, aggregation=uniform, sync_mode=semi_sync, lr_factor=1.0, batch_size=32.
1. finish_workflow chosen by policy_hyperband: 9 of 9 configurations trained (hyperband).

Model left on every worker: ablation_training (worker1), global val 80.69%, test 76.46%, installed.

### Seed 17 (run `2460993b-fd0a-436f-a4b1-b31956b62271`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 33,643 | 51.69% | 49.20% ± 2.52% | 64.65% |
| ablation_training | completed | mesh | baseline-lr0.3x-bs32 | 33,643 | 28.95% | 26.43% ± 0.00% | 29.79% |
| ablation_training | completed | chain | baseline-lr0.3x-bs32 | 33,643 | 21.42% | 20.03% ± 7.45% | 39.95% |
| ablation_training | completed | mesh | baseline-lr0.3x-bs32 | 33,643 | 22.36% | 20.29% ± 0.74% | 25.56% |
| ablation_training | completed | chain | baseline-lr0.3x-bs32 | 33,643 | 17.43% | 16.46% ± 6.15% | 41.21% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 33,643 | 31.24% | 27.07% ± 0.00% | 32.32% |
| ablation_training | completed | bidirectional_ring | baseline-lr0.3x-bs32 | 33,643 | 15.53% | 14.35% ± 3.81% | 39.08% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 33,643 | 53.58% | 50.09% ± 0.00% | 55.26% |
| ablation_training | completed | mesh | baseline-lr0.3x-bs32 | 33,643 | 47.41% | 44.89% ± 0.00% | 46.58% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 33,643 | 80.74% | 76.01% ± 0.00% | 81.65% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 51.69% | 48.94% | 49.20% | 46.29% | – | – | – |
| ablation_training | ablation_training | 28.95% | 28.95% | 26.43% | 26.43% | -22.75 | -22.75 | – |
| ablation_training | ablation_training | 21.42% | 11.58% | 20.03% | 9.75% | -7.52 | -30.27 | – |
| ablation_training | ablation_training | 22.36% | 20.66% | 20.29% | 19.24% | +0.93 | -29.34 | – |
| ablation_training | ablation_training | 17.43% | 9.36% | 16.46% | 8.07% | -4.93 | -34.27 | – |
| ablation_training | ablation_training | 31.24% | 31.24% | 27.07% | 27.07% | +13.82 | -20.45 | – |
| ablation_training | ablation_training | 15.53% | 9.84% | 14.35% | 8.10% | -15.71 | -36.16 | – |
| ablation_training | ablation_training | 53.58% | 53.58% | 50.09% | 50.09% | +38.05 | +1.89 | – |
| ablation_training | ablation_training | 47.41% | 47.41% | 44.89% | 44.89% | -6.17 | -4.28 | – |
| ablation_training | ablation_training | 80.74% | 80.74% | 76.01% | 76.01% | +33.33 | +29.05 | – |

Agent decisions:

1. ablation_training chosen by policy_hyperband: Hyperband trial 1/9 (rung 0, 2 rounds): topology=mesh, aggregation=metropolis, sync_mode=semi_sync, lr_factor=0.3, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 2/9 (rung 0, 2 rounds): topology=chain, aggregation=fedavg, sync_mode=semi_sync, lr_factor=0.3, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 3/9 (rung 0, 2 rounds): topology=mesh, aggregation=trimmed_mean, sync_mode=async, lr_factor=0.3, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 4/9 (rung 0, 2 rounds): topology=chain, aggregation=trimmed_mean, sync_mode=semi_sync, lr_factor=0.3, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 5/9 (rung 0, 2 rounds): topology=mesh, aggregation=uniform, sync_mode=sync, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 6/9 (rung 0, 2 rounds): topology=bidirectional_ring, aggregation=trimmed_mean, sync_mode=sync, lr_factor=0.3, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 7/9 (rung 1, 5 rounds): topology=mesh, aggregation=uniform, sync_mode=sync, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 8/9 (rung 1, 5 rounds): topology=mesh, aggregation=metropolis, sync_mode=semi_sync, lr_factor=0.3, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 9/9 (rung 2, 15 rounds): topology=mesh, aggregation=uniform, sync_mode=sync, lr_factor=1.0, batch_size=32.
1. finish_workflow chosen by policy_hyperband: 9 of 9 configurations trained (hyperband).

Model left on every worker: ablation_training (worker1), global val 80.74%, test 76.01%, installed.

### Seed 42 (run `17d4fe65-a441-48a1-b1ad-1175828b6dac`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 33,643 | 46.41% | 44.48% ± 6.97% | 63.33% |
| ablation_training | completed | directed_ring | baseline-lr3x-bs32 | 33,643 | 17.47% | 16.82% ± 8.06% | 37.60% |
| ablation_training | completed | star | baseline-lr3x-bs32 | 33,643 | 13.71% | 13.28% ± 6.24% | 31.57% |
| ablation_training | completed | mesh | baseline-lr3x-bs32 | 33,643 | 9.49% | 9.60% ± 0.00% | 8.35% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs32 | 33,643 | 14.47% | 13.91% ± 3.21% | 33.43% |
| ablation_training | completed | chain | baseline-lr3x-bs32 | 33,643 | 17.74% | 17.43% ± 9.18% | 39.72% |
| ablation_training | completed | star | baseline-lr3x-bs32 | 33,643 | 22.92% | 21.31% ± 8.80% | 72.67% |
| ablation_training | completed | star | baseline-lr3x-bs32 | 33,643 | 29.63% | 27.76% ± 9.37% | 80.93% |
| ablation_training | completed | chain | baseline-lr3x-bs32 | 33,643 | 30.26% | 28.72% ± 8.91% | 55.89% |
| ablation_training | completed | chain | baseline-lr3x-bs32 | 33,643 | 45.98% | 43.39% ± 5.58% | 76.22% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 46.41% | 38.20% | 44.48% | 35.16% | – | – | – |
| ablation_training | ablation_training | 17.47% | 7.04% | 16.82% | 6.87% | -28.95 | -28.95 | – |
| ablation_training | ablation_training | 13.71% | 8.26% | 13.28% | 8.76% | -3.75 | -32.70 | – |
| ablation_training | ablation_training | 9.49% | 9.49% | 9.60% | 9.60% | -4.23 | -36.93 | – |
| ablation_training | ablation_training | 14.47% | 10.18% | 13.91% | 8.62% | +4.98 | -31.95 | – |
| ablation_training | ablation_training | 17.74% | 10.20% | 17.43% | 9.50% | +3.28 | -28.67 | – |
| ablation_training | ablation_training | 22.92% | 3.88% | 21.31% | 3.81% | +5.18 | -23.49 | – |
| ablation_training | ablation_training | 29.63% | 8.37% | 27.76% | 8.42% | +6.71 | -16.78 | – |
| ablation_training | ablation_training | 30.26% | 18.24% | 28.72% | 16.82% | +0.63 | -16.15 | – |
| ablation_training | ablation_training | 45.98% | 36.37% | 43.39% | 34.70% | +15.71 | -0.44 | – |

Agent decisions:

1. ablation_training chosen by policy_hyperband: Hyperband trial 1/9 (rung 0, 2 rounds): topology=directed_ring, aggregation=trimmed_mean, sync_mode=semi_sync, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 2/9 (rung 0, 2 rounds): topology=star, aggregation=fedavg, sync_mode=semi_sync, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 3/9 (rung 0, 2 rounds): topology=mesh, aggregation=fedavg, sync_mode=sync, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 4/9 (rung 0, 2 rounds): topology=directed_ring, aggregation=metropolis, sync_mode=async, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 5/9 (rung 0, 2 rounds): topology=chain, aggregation=fedavg, sync_mode=sync, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 6/9 (rung 0, 2 rounds): topology=star, aggregation=metropolis, sync_mode=async, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 7/9 (rung 1, 5 rounds): topology=star, aggregation=metropolis, sync_mode=async, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 8/9 (rung 1, 5 rounds): topology=chain, aggregation=fedavg, sync_mode=sync, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 9/9 (rung 2, 15 rounds): topology=chain, aggregation=fedavg, sync_mode=sync, lr_factor=3.0, batch_size=32.
1. finish_workflow chosen by policy_hyperband: 9 of 9 configurations trained (hyperband).

Model left on every worker: Baseline (worker6), global val 61.51%, test 59.51%, installed.
