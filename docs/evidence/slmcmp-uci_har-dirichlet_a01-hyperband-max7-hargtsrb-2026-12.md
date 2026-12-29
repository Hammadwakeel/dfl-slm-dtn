# Agentic end-to-end supervisor runs: UCI_HAR, 3 seeds

Generated 2026-12-29 00:36 UTC by `scripts/paper_campaign.py`.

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
| dataset_split | dirichlet_a01 |
| rounds | 10 |
| local_epochs | 5 |
| measure_each_step | True |
| decision_policy | hyperband |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 55.31% ± 5.11 |
| Best model test accuracy | 66.33% ± 12.80 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 79.52% ± 4.39 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 57.41% | ablation_training | star | 28,294 | 74.52% ± 11.09% | n/a | 0 / 0 / 0 | 0.20 h |
| 17 | completed | 48.26% | Baseline | directed_ring | 28,294 | 48.26% ± 14.87% | n/a | 0 / 0 / 0 | 0.19 h |
| 42 | completed | 60.25% | ablation_training | mesh | 28,294 | 76.21% ± 0.00% | n/a | 0 / 0 / 0 | 0.20 h |

### Seed 2026 (run `609ab48e-9dca-4e3b-912c-776d2533850f`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,294 | 58.66% | 57.41% ± 17.56% | 78.74% |
| ablation_training | completed | star | baseline-lr1x-bs32 | 28,294 | 41.29% | 39.66% ± 12.28% | 60.66% |
| ablation_training | completed | chain | baseline-lr3x-bs32 | 28,294 | 42.78% | 40.24% ± 6.11% | 56.52% |
| ablation_training | completed | bidirectional_ring | baseline-lr1x-bs64 | 28,294 | 41.47% | 37.44% ± 5.79% | 51.29% |
| ablation_training | completed | directed_ring | baseline-lr3x-bs64 | 28,294 | 38.18% | 33.90% ± 10.61% | 35.07% |
| ablation_training | completed | star | baseline-lr0.3x-bs32 | 28,294 | 55.15% | 52.20% ± 9.19% | 46.21% |
| ablation_training | completed | bidirectional_ring | baseline-lr3x-bs32 | 28,294 | 41.03% | 38.38% ± 16.43% | 54.83% |
| ablation_training | completed | star | baseline-lr0.3x-bs32 | 28,294 | 73.66% | 70.86% ± 9.44% | 64.81% |
| ablation_training | completed | chain | baseline-lr3x-bs32 | 28,294 | 54.16% | 52.40% ± 18.21% | 69.07% |
| ablation_training | completed | star | baseline-lr0.3x-bs32 | 28,294 | 77.79% | 74.52% ± 11.09% | 83.21% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 58.66% | 30.57% | 57.41% | 32.37% | – | – | – |
| ablation_training | ablation_training | 41.29% | 20.52% | 39.66% | 20.02% | -17.37 | -17.37 | – |
| ablation_training | ablation_training | 42.78% | 33.42% | 40.24% | 30.44% | +1.49 | -15.88 | – |
| ablation_training | ablation_training | 41.47% | 34.38% | 37.44% | 30.74% | -1.31 | -17.19 | – |
| ablation_training | ablation_training | 38.18% | 21.47% | 33.90% | 18.73% | -3.29 | -20.48 | – |
| ablation_training | ablation_training | 55.15% | 48.51% | 52.20% | 42.18% | +16.97 | -3.52 | – |
| ablation_training | ablation_training | 41.03% | 18.07% | 38.38% | 16.90% | -14.11 | -17.63 | – |
| ablation_training | ablation_training | 73.66% | 56.25% | 70.86% | 50.25% | +32.63 | +15.00 | – |
| ablation_training | ablation_training | 54.16% | 27.58% | 52.40% | 25.01% | -19.50 | -4.50 | – |
| ablation_training | ablation_training | 77.79% | 53.67% | 74.52% | 51.51% | +23.62 | +19.12 | – |

Agent decisions:

1. ablation_training chosen by policy_hyperband: Hyperband trial 1/9 (rung 0, 2 rounds): topology=star, aggregation=metropolis, sync_mode=sync, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 2/9 (rung 0, 2 rounds): topology=chain, aggregation=trimmed_mean, sync_mode=sync, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 3/9 (rung 0, 2 rounds): topology=bidirectional_ring, aggregation=fedavg, sync_mode=async, lr_factor=1.0, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 4/9 (rung 0, 2 rounds): topology=directed_ring, aggregation=metropolis, sync_mode=sync, lr_factor=3.0, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 5/9 (rung 0, 2 rounds): topology=star, aggregation=uniform, sync_mode=async, lr_factor=0.3, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 6/9 (rung 0, 2 rounds): topology=bidirectional_ring, aggregation=metropolis, sync_mode=semi_sync, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 7/9 (rung 1, 4 rounds): topology=star, aggregation=uniform, sync_mode=async, lr_factor=0.3, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 8/9 (rung 1, 4 rounds): topology=chain, aggregation=trimmed_mean, sync_mode=sync, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 9/9 (rung 2, 10 rounds): topology=star, aggregation=uniform, sync_mode=async, lr_factor=0.3, batch_size=32.
1. finish_workflow chosen by policy_hyperband: 9 of 9 configurations trained (hyperband).

Model left on every worker: ablation_training (worker2), global val 90.76%, test 85.71%, installed.

### Seed 17 (run `8a282f69-bd32-4d3c-b6b1-374bf1f34856`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,294 | 49.59% | 48.26% ± 14.87% | 77.55% |
| ablation_training | completed | bidirectional_ring | baseline-lr3x-bs64 | 28,294 | 27.21% | 26.65% ± 7.06% | 53.08% |
| ablation_training | completed | chain | baseline-lr3x-bs32 | 28,294 | 22.93% | 21.74% ± 4.01% | 32.58% |
| ablation_training | completed | bidirectional_ring | baseline-lr3x-bs32 | 28,294 | 24.01% | 23.49% ± 4.04% | 35.45% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs32 | 28,294 | 31.25% | 28.99% ± 8.98% | 43.05% |
| ablation_training | completed | directed_ring | baseline-lr0.3x-bs64 | 28,294 | 29.62% | 27.54% ± 9.16% | 42.98% |
| ablation_training | completed | bidirectional_ring | baseline-lr1x-bs64 | 28,294 | 26.27% | 25.60% ± 8.46% | 37.10% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs32 | 28,294 | 38.77% | 37.11% ± 11.03% | 46.74% |
| ablation_training | completed | directed_ring | baseline-lr0.3x-bs64 | 28,294 | 38.59% | 37.33% ± 17.36% | 61.26% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs32 | 28,294 | 49.01% | 49.03% ± 5.70% | 76.88% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 49.59% | 34.24% | 48.26% | 33.49% | – | – | – |
| ablation_training | ablation_training | 27.21% | 18.34% | 26.65% | 17.20% | -22.38 | -22.38 | – |
| ablation_training | ablation_training | 22.93% | 16.71% | 21.74% | 16.83% | -4.28 | -26.66 | – |
| ablation_training | ablation_training | 24.01% | 18.75% | 23.49% | 18.19% | +1.09 | -25.58 | – |
| ablation_training | ablation_training | 31.25% | 18.89% | 28.99% | 18.63% | +7.24 | -18.34 | – |
| ablation_training | ablation_training | 29.62% | 17.53% | 27.54% | 16.42% | -1.63 | -19.97 | – |
| ablation_training | ablation_training | 26.27% | 17.12% | 25.60% | 18.09% | -3.35 | -23.32 | – |
| ablation_training | ablation_training | 38.77% | 19.16% | 37.11% | 19.31% | +12.50 | -10.82 | – |
| ablation_training | ablation_training | 38.59% | 20.52% | 37.33% | 19.82% | -0.19 | -11.01 | – |
| ablation_training | ablation_training | 49.01% | 40.90% | 49.03% | 41.33% | +10.43 | -0.58 | – |

Agent decisions:

1. ablation_training chosen by policy_hyperband: Hyperband trial 1/9 (rung 0, 2 rounds): topology=bidirectional_ring, aggregation=trimmed_mean, sync_mode=async, lr_factor=3.0, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 2/9 (rung 0, 2 rounds): topology=chain, aggregation=metropolis, sync_mode=async, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 3/9 (rung 0, 2 rounds): topology=bidirectional_ring, aggregation=metropolis, sync_mode=semi_sync, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 4/9 (rung 0, 2 rounds): topology=directed_ring, aggregation=uniform, sync_mode=sync, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 5/9 (rung 0, 2 rounds): topology=directed_ring, aggregation=fedavg, sync_mode=semi_sync, lr_factor=0.3, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 6/9 (rung 0, 2 rounds): topology=bidirectional_ring, aggregation=fedavg, sync_mode=async, lr_factor=1.0, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 7/9 (rung 1, 4 rounds): topology=directed_ring, aggregation=uniform, sync_mode=sync, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 8/9 (rung 1, 4 rounds): topology=directed_ring, aggregation=fedavg, sync_mode=semi_sync, lr_factor=0.3, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 9/9 (rung 2, 10 rounds): topology=directed_ring, aggregation=uniform, sync_mode=sync, lr_factor=1.0, batch_size=32.
1. finish_workflow chosen by policy_hyperband: 9 of 9 configurations trained (hyperband).

Model left on every worker: Baseline (worker8), global val 76.49%, test 76.62%, installed.

### Seed 42 (run `8d89927d-e8c6-4c64-927b-cf08356064c1`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,294 | 61.07% | 60.25% ± 11.04% | 84.80% |
| ablation_training | completed | directed_ring | baseline-lr3x-bs64 | 28,294 | 28.63% | 26.80% ± 4.33% | 49.57% |
| ablation_training | completed | directed_ring | baseline-lr3x-bs32 | 28,294 | 35.36% | 34.43% ± 14.87% | 56.17% |
| ablation_training | completed | mesh | baseline-lr0.3x-bs32 | 28,294 | 52.72% | 53.38% ± 0.00% | 46.22% |
| ablation_training | completed | chain | baseline-lr0.3x-bs32 | 28,294 | 36.92% | 35.91% ± 14.21% | 53.48% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs64 | 28,294 | 35.29% | 32.89% ± 10.48% | 58.44% |
| ablation_training | completed | mesh | baseline-lr0.3x-bs64 | 28,294 | 36.01% | 31.96% ± 0.00% | 25.84% |
| ablation_training | completed | mesh | baseline-lr0.3x-bs32 | 28,294 | 64.67% | 62.57% ± 0.00% | 57.80% |
| ablation_training | completed | chain | baseline-lr0.3x-bs32 | 28,294 | 45.11% | 43.48% ± 13.25% | 76.33% |
| ablation_training | completed | mesh | baseline-lr0.3x-bs32 | 28,294 | 78.67% | 76.21% ± 0.00% | 79.35% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 61.07% | 40.35% | 60.25% | 36.95% | – | – | – |
| ablation_training | ablation_training | 28.63% | 23.51% | 26.80% | 21.41% | -32.44 | -32.44 | – |
| ablation_training | ablation_training | 35.36% | 18.75% | 34.43% | 17.14% | +6.73 | -25.71 | – |
| ablation_training | ablation_training | 52.72% | 52.72% | 53.38% | 53.38% | +17.36 | -8.36 | – |
| ablation_training | ablation_training | 36.92% | 21.60% | 35.91% | 20.67% | -15.79 | -24.15 | – |
| ablation_training | ablation_training | 35.29% | 21.06% | 32.89% | 19.68% | -1.63 | -25.78 | – |
| ablation_training | ablation_training | 36.01% | 36.01% | 31.96% | 31.96% | +0.71 | -25.07 | – |
| ablation_training | ablation_training | 64.67% | 64.67% | 62.57% | 62.57% | +28.67 | +3.60 | – |
| ablation_training | ablation_training | 45.11% | 27.99% | 43.48% | 24.53% | -19.57 | -15.96 | – |
| ablation_training | ablation_training | 78.67% | 78.67% | 76.21% | 76.21% | +33.56 | +17.60 | – |

Agent decisions:

1. ablation_training chosen by policy_hyperband: Hyperband trial 1/9 (rung 0, 2 rounds): topology=directed_ring, aggregation=metropolis, sync_mode=sync, lr_factor=3.0, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 2/9 (rung 0, 2 rounds): topology=directed_ring, aggregation=metropolis, sync_mode=sync, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 3/9 (rung 0, 2 rounds): topology=mesh, aggregation=fedavg, sync_mode=sync, lr_factor=0.3, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 4/9 (rung 0, 2 rounds): topology=chain, aggregation=trimmed_mean, sync_mode=async, lr_factor=0.3, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 5/9 (rung 0, 2 rounds): topology=directed_ring, aggregation=trimmed_mean, sync_mode=sync, lr_factor=1.0, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 6/9 (rung 0, 2 rounds): topology=mesh, aggregation=fedavg, sync_mode=sync, lr_factor=0.3, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 7/9 (rung 1, 4 rounds): topology=mesh, aggregation=fedavg, sync_mode=sync, lr_factor=0.3, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 8/9 (rung 1, 4 rounds): topology=chain, aggregation=trimmed_mean, sync_mode=async, lr_factor=0.3, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 9/9 (rung 2, 10 rounds): topology=mesh, aggregation=fedavg, sync_mode=sync, lr_factor=0.3, batch_size=32.
1. finish_workflow chosen by policy_hyperband: 9 of 9 configurations trained (hyperband).

Model left on every worker: ablation_training (worker1), global val 78.67%, test 76.21%, installed.
