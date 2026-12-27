# Agentic end-to-end supervisor runs: FASHION_MNIST, 3 seeds

Generated 2026-12-26 23:33 UTC by `scripts/paper_campaign.py`.

Each seed is one independent run of the autonomous supervisor on the real
8-Jetson cluster. The on-device SLM (Qwen3.5 4B on the master Jetson) chooses
every improvement step from the allowed tools; fixed rules only start the
baseline, compress a model that met the target and stop the run. Accuracy is
the coordinator's global evaluation of every worker's model on the official
test split (mean over the 8 workers); decisions use the global validation split.

## Goal

| Setting | Value |
|---|---|
| dataset | fashion_mnist |
| target_accuracy | 0.995 |
| max_experiments | 7 |
| time_budget_minutes | 480 |
| dataset_split | dirichlet_a07 |
| rounds | 10 |
| local_epochs | 5 |
| measure_each_step | True |
| decision_policy | hyperband |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 81.12% ± 1.41 |
| Best model test accuracy | 82.65% ± 2.81 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 85.60% ± 0.98 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 82.07% | Baseline | directed_ring | 28,810 | 82.07% ± 3.48% | n/a | 0 / 0 / 0 | 0.40 h |
| 17 | completed | 79.13% | ablation_training | directed_ring | 28,810 | 79.54% ± 3.05% | n/a | 0 / 0 / 0 | 0.47 h |
| 42 | completed | 82.15% | ablation_training | mesh | 28,810 | 86.34% ± 0.00% | n/a | 0 / 0 / 0 | 0.49 h |

### Seed 2026 (run `451ef1bb-246e-4495-810f-fa3878294550`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 82.42% | 82.07% ± 3.48% | 86.66% |
| ablation_training | completed | star | baseline-lr0.3x-bs32 | 28,810 | 69.43% | 69.25% ± 7.61% | 85.60% |
| ablation_training | completed | mesh | baseline-lr3x-bs64 | 28,810 | 59.25% | 59.34% ± 0.00% | 59.60% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs32 | 28,810 | 72.72% | 72.20% ± 4.02% | 80.84% |
| ablation_training | completed | star | baseline-lr1x-bs64 | 28,810 | 69.41% | 68.70% ± 5.19% | 80.33% |
| ablation_training | completed | bidirectional_ring | baseline-lr3x-bs64 | 28,810 | 56.96% | 56.61% ± 8.56% | 58.87% |
| ablation_training | completed | chain | baseline-lr0.3x-bs64 | 28,810 | 65.50% | 64.86% ± 5.38% | 75.77% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs32 | 28,810 | 75.42% | 74.97% ± 5.28% | 82.26% |
| ablation_training | completed | star | baseline-lr0.3x-bs32 | 28,810 | 73.71% | 73.14% ± 7.18% | 87.14% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs32 | 28,810 | 82.20% | 81.77% ± 2.28% | 86.59% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 82.42% | 74.95% | 82.07% | 74.98% | – | – | – |
| ablation_training | ablation_training | 69.43% | 52.13% | 69.25% | 51.47% | -12.99 | -12.99 | – |
| ablation_training | ablation_training | 59.25% | 59.25% | 59.34% | 59.34% | -10.18 | -23.17 | – |
| ablation_training | ablation_training | 72.72% | 66.35% | 72.20% | 66.15% | +13.47 | -9.70 | – |
| ablation_training | ablation_training | 69.41% | 60.62% | 68.70% | 59.49% | -3.32 | -13.01 | – |
| ablation_training | ablation_training | 56.96% | 45.13% | 56.61% | 44.70% | -12.45 | -25.46 | – |
| ablation_training | ablation_training | 65.50% | 56.83% | 64.86% | 56.74% | +8.55 | -16.92 | – |
| ablation_training | ablation_training | 75.42% | 68.30% | 74.97% | 67.14% | +9.92 | -7.00 | – |
| ablation_training | ablation_training | 73.71% | 57.12% | 73.14% | 56.66% | -1.71 | -8.71 | – |
| ablation_training | ablation_training | 82.20% | 78.40% | 81.77% | 77.98% | +8.49 | -0.22 | – |

Agent decisions:

1. ablation_training chosen by policy_hyperband: Hyperband trial 1/9 (rung 0, 2 rounds): topology=star, aggregation=metropolis, sync_mode=sync, lr_factor=0.3, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 2/9 (rung 0, 2 rounds): topology=mesh, aggregation=uniform, sync_mode=sync, lr_factor=3.0, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 3/9 (rung 0, 2 rounds): topology=directed_ring, aggregation=fedavg, sync_mode=sync, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 4/9 (rung 0, 2 rounds): topology=star, aggregation=fedavg, sync_mode=sync, lr_factor=1.0, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 5/9 (rung 0, 2 rounds): topology=bidirectional_ring, aggregation=uniform, sync_mode=semi_sync, lr_factor=3.0, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 6/9 (rung 0, 2 rounds): topology=chain, aggregation=trimmed_mean, sync_mode=semi_sync, lr_factor=0.3, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 7/9 (rung 1, 4 rounds): topology=directed_ring, aggregation=fedavg, sync_mode=sync, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 8/9 (rung 1, 4 rounds): topology=star, aggregation=metropolis, sync_mode=sync, lr_factor=0.3, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 9/9 (rung 2, 10 rounds): topology=directed_ring, aggregation=fedavg, sync_mode=sync, lr_factor=1.0, batch_size=32.
1. finish_workflow chosen by policy_hyperband: 9 of 9 configurations trained (hyperband).

Model left on every worker: Baseline (worker2), global val 86.27%, test 86.25%, installed.

### Seed 17 (run `473dd4cd-e46a-4b2b-be1d-a254c4e07047`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 79.92% | 79.13% ± 5.50% | 82.91% |
| ablation_training | completed | bidirectional_ring | baseline-lr1x-bs64 | 28,810 | 67.76% | 67.12% ± 3.04% | 70.99% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs32 | 28,810 | 62.53% | 61.98% ± 8.18% | 75.67% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs32 | 28,810 | 69.40% | 69.05% ± 4.68% | 75.32% |
| ablation_training | completed | directed_ring | baseline-lr0.3x-bs32 | 28,810 | 69.22% | 68.42% ± 4.21% | 76.39% |
| ablation_training | completed | star | baseline-lr3x-bs32 | 28,810 | 35.60% | 35.39% ± 14.55% | 49.13% |
| ablation_training | completed | bidirectional_ring | baseline-lr0.3x-bs32 | 28,810 | 70.37% | 69.53% ± 4.08% | 73.97% |
| ablation_training | completed | bidirectional_ring | baseline-lr0.3x-bs32 | 28,810 | 76.30% | 75.66% ± 4.69% | 78.52% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs32 | 28,810 | 77.82% | 77.19% ± 4.24% | 80.96% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs32 | 28,810 | 80.53% | 79.54% ± 3.05% | 82.54% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 79.92% | 69.83% | 79.13% | 69.28% | – | – | – |
| ablation_training | ablation_training | 67.76% | 61.28% | 67.12% | 61.29% | -12.16 | -12.16 | – |
| ablation_training | ablation_training | 62.53% | 52.68% | 61.98% | 53.39% | -5.23 | -17.40 | – |
| ablation_training | ablation_training | 69.40% | 60.50% | 69.05% | 60.58% | +6.87 | -10.53 | – |
| ablation_training | ablation_training | 69.22% | 63.90% | 68.42% | 63.78% | -0.18 | -10.71 | – |
| ablation_training | ablation_training | 35.60% | 10.03% | 35.39% | 10.01% | -33.62 | -44.32 | – |
| ablation_training | ablation_training | 70.37% | 63.40% | 69.53% | 63.12% | +34.76 | -9.56 | – |
| ablation_training | ablation_training | 76.30% | 68.93% | 75.66% | 68.59% | +5.94 | -3.62 | – |
| ablation_training | ablation_training | 77.82% | 71.85% | 77.19% | 71.37% | +1.52 | -2.10 | – |
| ablation_training | ablation_training | 80.53% | 75.55% | 79.54% | 74.61% | +2.70 | +0.60 | – |

Agent decisions:

1. ablation_training chosen by policy_hyperband: Hyperband trial 1/9 (rung 0, 2 rounds): topology=bidirectional_ring, aggregation=fedavg, sync_mode=semi_sync, lr_factor=1.0, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 2/9 (rung 0, 2 rounds): topology=directed_ring, aggregation=trimmed_mean, sync_mode=async, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 3/9 (rung 0, 2 rounds): topology=directed_ring, aggregation=trimmed_mean, sync_mode=semi_sync, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 4/9 (rung 0, 2 rounds): topology=directed_ring, aggregation=fedavg, sync_mode=semi_sync, lr_factor=0.3, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 5/9 (rung 0, 2 rounds): topology=star, aggregation=uniform, sync_mode=async, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 6/9 (rung 0, 2 rounds): topology=bidirectional_ring, aggregation=fedavg, sync_mode=sync, lr_factor=0.3, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 7/9 (rung 1, 4 rounds): topology=bidirectional_ring, aggregation=fedavg, sync_mode=sync, lr_factor=0.3, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 8/9 (rung 1, 4 rounds): topology=directed_ring, aggregation=trimmed_mean, sync_mode=semi_sync, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 9/9 (rung 2, 10 rounds): topology=directed_ring, aggregation=trimmed_mean, sync_mode=semi_sync, lr_factor=1.0, batch_size=32.
1. finish_workflow chosen by policy_hyperband: 9 of 9 configurations trained (hyperband).

Model left on every worker: ablation_training (worker4), global val 85.02%, test 84.22%, installed.

### Seed 42 (run `45feb147-8c3a-4325-98c2-4be2f4cb10f0`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 82.51% | 82.15% ± 1.29% | 87.37% |
| ablation_training | completed | bidirectional_ring | baseline-lr0.3x-bs64 | 28,810 | 71.35% | 71.50% ± 2.38% | 77.28% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs64 | 28,810 | 70.22% | 69.74% ± 6.56% | 77.28% |
| ablation_training | completed | mesh | baseline-lr1x-bs64 | 28,810 | 71.15% | 71.18% ± 0.00% | 71.92% |
| ablation_training | completed | chain | baseline-lr1x-bs64 | 28,810 | 71.36% | 71.19% ± 2.23% | 77.46% |
| ablation_training | completed | mesh | baseline-lr1x-bs64 | 28,810 | 57.82% | 58.18% ± 15.34% | 60.09% |
| ablation_training | completed | mesh | baseline-lr0.3x-bs32 | 28,810 | 77.73% | 77.60% ± 0.00% | 78.71% |
| ablation_training | completed | mesh | baseline-lr0.3x-bs32 | 28,810 | 83.93% | 83.85% ± 0.00% | 85.42% |
| ablation_training | completed | chain | baseline-lr1x-bs64 | 28,810 | 77.06% | 76.99% ± 2.92% | 83.94% |
| ablation_training | completed | mesh | baseline-lr0.3x-bs32 | 28,810 | 87.22% | 86.34% ± 0.00% | 87.97% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 82.51% | 80.63% | 82.15% | 80.20% | – | – | – |
| ablation_training | ablation_training | 71.35% | 68.45% | 71.50% | 68.82% | -11.16 | -11.16 | – |
| ablation_training | ablation_training | 70.22% | 55.82% | 69.74% | 55.57% | -1.14 | -12.30 | – |
| ablation_training | ablation_training | 71.15% | 71.15% | 71.18% | 71.18% | +0.93 | -11.36 | – |
| ablation_training | ablation_training | 71.36% | 67.07% | 71.19% | 67.62% | +0.21 | -11.15 | – |
| ablation_training | ablation_training | 57.82% | 23.82% | 58.18% | 23.62% | -13.54 | -24.69 | – |
| ablation_training | ablation_training | 77.73% | 77.73% | 77.60% | 77.60% | +19.91 | -4.78 | – |
| ablation_training | ablation_training | 83.93% | 83.93% | 83.85% | 83.85% | +6.20 | +1.42 | – |
| ablation_training | ablation_training | 77.06% | 72.22% | 76.99% | 72.14% | -6.87 | -5.45 | – |
| ablation_training | ablation_training | 87.22% | 87.22% | 86.34% | 86.34% | +10.15 | +4.70 | – |

Agent decisions:

1. ablation_training chosen by policy_hyperband: Hyperband trial 1/9 (rung 0, 2 rounds): topology=bidirectional_ring, aggregation=fedavg, sync_mode=semi_sync, lr_factor=0.3, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 2/9 (rung 0, 2 rounds): topology=directed_ring, aggregation=trimmed_mean, sync_mode=semi_sync, lr_factor=1.0, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 3/9 (rung 0, 2 rounds): topology=mesh, aggregation=uniform, sync_mode=semi_sync, lr_factor=1.0, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 4/9 (rung 0, 2 rounds): topology=chain, aggregation=trimmed_mean, sync_mode=sync, lr_factor=1.0, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 5/9 (rung 0, 2 rounds): topology=mesh, aggregation=fedavg, sync_mode=async, lr_factor=1.0, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 6/9 (rung 0, 2 rounds): topology=mesh, aggregation=trimmed_mean, sync_mode=semi_sync, lr_factor=0.3, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 7/9 (rung 1, 4 rounds): topology=mesh, aggregation=trimmed_mean, sync_mode=semi_sync, lr_factor=0.3, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 8/9 (rung 1, 4 rounds): topology=chain, aggregation=trimmed_mean, sync_mode=sync, lr_factor=1.0, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 9/9 (rung 2, 10 rounds): topology=mesh, aggregation=trimmed_mean, sync_mode=semi_sync, lr_factor=0.3, batch_size=32.
1. finish_workflow chosen by policy_hyperband: 9 of 9 configurations trained (hyperband).

Model left on every worker: ablation_training (worker1), global val 87.22%, test 86.34%, installed.
