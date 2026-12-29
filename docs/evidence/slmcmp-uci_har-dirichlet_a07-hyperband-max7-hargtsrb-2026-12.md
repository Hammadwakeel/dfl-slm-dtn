# Agentic end-to-end supervisor runs: UCI_HAR, 3 seeds

Generated 2026-12-28 17:44 UTC by `scripts/paper_campaign.py`.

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
| dataset_split | dirichlet_a07 |
| rounds | 10 |
| local_epochs | 5 |
| measure_each_step | True |
| decision_policy | hyperband |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 88.64% ± 1.41 |
| Best model test accuracy | 91.43% ± 1.38 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 91.99% ± 0.58 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 89.48% | Baseline | directed_ring | 28,294 | 89.48% ± 1.62% | n/a | 0 / 0 / 0 | 0.20 h |
| 17 | completed | 86.65% | ablation_training | mesh | 28,294 | 92.43% ± 0.00% | n/a | 0 / 0 / 0 | 0.21 h |
| 42 | completed | 89.79% | ablation_training | mesh | 28,294 | 92.37% ± 0.00% | n/a | 0 / 0 / 0 | 0.24 h |

### Seed 2026 (run `81b2c522-76c8-4699-9d9c-82c19548d4bb`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,294 | 93.70% | 89.48% ± 1.62% | 95.72% |
| ablation_training | completed | directed_ring | baseline-lr0.3x-bs32 | 28,294 | 72.40% | 65.77% ± 3.97% | 77.62% |
| ablation_training | completed | chain | baseline-lr0.3x-bs32 | 28,294 | 69.07% | 63.32% ± 1.76% | 75.25% |
| ablation_training | completed | chain | baseline-lr1x-bs64 | 28,294 | 55.67% | 50.39% ± 3.22% | 61.37% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs64 | 28,294 | 56.40% | 51.25% ± 3.83% | 61.09% |
| ablation_training | completed | star | baseline-lr1x-bs32 | 28,294 | 71.55% | 65.36% ± 7.10% | 75.59% |
| ablation_training | completed | star | baseline-lr0.3x-bs64 | 28,294 | 61.28% | 56.92% ± 3.98% | 65.58% |
| ablation_training | completed | directed_ring | baseline-lr0.3x-bs32 | 28,294 | 86.11% | 81.30% ± 4.26% | 90.96% |
| ablation_training | completed | star | baseline-lr1x-bs32 | 28,294 | 85.16% | 81.08% ± 5.37% | 87.60% |
| ablation_training | completed | directed_ring | baseline-lr0.3x-bs32 | 28,294 | 92.34% | 88.11% ± 2.96% | 95.15% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 93.70% | 90.22% | 89.48% | 86.83% | – | – | – |
| ablation_training | ablation_training | 72.40% | 63.86% | 65.77% | 58.77% | -21.30 | -21.30 | – |
| ablation_training | ablation_training | 69.07% | 64.54% | 63.32% | 60.98% | -3.33 | -24.63 | – |
| ablation_training | ablation_training | 55.67% | 46.47% | 50.39% | 44.25% | -13.40 | -38.03 | – |
| ablation_training | ablation_training | 56.40% | 47.83% | 51.25% | 44.93% | +0.73 | -37.30 | – |
| ablation_training | ablation_training | 71.55% | 64.13% | 65.36% | 58.26% | +15.15 | -22.15 | – |
| ablation_training | ablation_training | 61.28% | 50.00% | 56.92% | 47.57% | -10.28 | -32.42 | – |
| ablation_training | ablation_training | 86.11% | 79.35% | 81.30% | 74.89% | +24.83 | -7.59 | – |
| ablation_training | ablation_training | 85.16% | 77.99% | 81.08% | 70.51% | -0.95 | -8.54 | – |
| ablation_training | ablation_training | 92.34% | 86.41% | 88.11% | 82.52% | +7.18 | -1.36 | – |

Agent decisions:

1. ablation_training chosen by policy_hyperband: Hyperband trial 1/9 (rung 0, 2 rounds): topology=directed_ring, aggregation=trimmed_mean, sync_mode=semi_sync, lr_factor=0.3, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 2/9 (rung 0, 2 rounds): topology=chain, aggregation=metropolis, sync_mode=sync, lr_factor=0.3, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 3/9 (rung 0, 2 rounds): topology=chain, aggregation=uniform, sync_mode=sync, lr_factor=1.0, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 4/9 (rung 0, 2 rounds): topology=directed_ring, aggregation=metropolis, sync_mode=async, lr_factor=1.0, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 5/9 (rung 0, 2 rounds): topology=star, aggregation=metropolis, sync_mode=async, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 6/9 (rung 0, 2 rounds): topology=star, aggregation=uniform, sync_mode=sync, lr_factor=0.3, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 7/9 (rung 1, 4 rounds): topology=directed_ring, aggregation=trimmed_mean, sync_mode=semi_sync, lr_factor=0.3, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 8/9 (rung 1, 4 rounds): topology=star, aggregation=metropolis, sync_mode=async, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 9/9 (rung 2, 10 rounds): topology=directed_ring, aggregation=trimmed_mean, sync_mode=semi_sync, lr_factor=0.3, batch_size=32.
1. finish_workflow chosen by policy_hyperband: 9 of 9 configurations trained (hyperband).

Model left on every worker: Baseline (worker3), global val 95.65%, test 91.18%, installed.

### Seed 17 (run `628c9cd6-27f8-4b06-92df-3dd1b5f731f7`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,294 | 90.56% | 86.65% ± 3.02% | 94.98% |
| ablation_training | completed | mesh | baseline-lr0.3x-bs32 | 28,294 | 60.34% | 50.43% ± 1.05% | 59.38% |
| ablation_training | completed | chain | baseline-lr1x-bs32 | 28,294 | 60.48% | 53.33% ± 13.82% | 64.16% |
| ablation_training | completed | chain | baseline-lr0.3x-bs64 | 28,294 | 53.65% | 48.50% ± 4.63% | 55.93% |
| ablation_training | completed | bidirectional_ring | baseline-lr0.3x-bs32 | 28,294 | 62.02% | 54.19% ± 11.92% | 67.76% |
| ablation_training | completed | star | baseline-lr1x-bs64 | 28,294 | 51.04% | 45.11% ± 4.16% | 54.62% |
| ablation_training | completed | mesh | baseline-lr3x-bs32 | 28,294 | 69.70% | 59.42% ± 0.00% | 67.98% |
| ablation_training | completed | mesh | baseline-lr3x-bs32 | 28,294 | 94.43% | 89.55% ± 0.00% | 94.05% |
| ablation_training | completed | bidirectional_ring | baseline-lr0.3x-bs32 | 28,294 | 88.09% | 80.47% ± 8.10% | 93.03% |
| ablation_training | completed | mesh | baseline-lr3x-bs32 | 28,294 | 96.06% | 92.43% ± 0.00% | 95.49% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 90.56% | 85.05% | 86.65% | 83.10% | – | – | – |
| ablation_training | ablation_training | 60.34% | 56.66% | 50.43% | 47.64% | -30.21 | -30.21 | – |
| ablation_training | ablation_training | 60.48% | 42.12% | 53.33% | 37.73% | +0.14 | -30.08 | – |
| ablation_training | ablation_training | 53.65% | 47.01% | 48.50% | 41.23% | -6.83 | -36.91 | – |
| ablation_training | ablation_training | 62.02% | 45.65% | 54.19% | 40.38% | +8.37 | -28.53 | – |
| ablation_training | ablation_training | 51.04% | 41.03% | 45.11% | 38.65% | -10.99 | -39.52 | – |
| ablation_training | ablation_training | 69.70% | 69.70% | 59.42% | 59.42% | +18.67 | -20.86 | – |
| ablation_training | ablation_training | 94.43% | 94.43% | 89.55% | 89.55% | +24.73 | +3.87 | – |
| ablation_training | ablation_training | 88.09% | 76.63% | 80.47% | 64.88% | -6.33 | -2.46 | – |
| ablation_training | ablation_training | 96.06% | 96.06% | 92.43% | 92.43% | +7.97 | +5.50 | – |

Agent decisions:

1. ablation_training chosen by policy_hyperband: Hyperband trial 1/9 (rung 0, 2 rounds): topology=mesh, aggregation=uniform, sync_mode=async, lr_factor=0.3, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 2/9 (rung 0, 2 rounds): topology=chain, aggregation=metropolis, sync_mode=sync, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 3/9 (rung 0, 2 rounds): topology=chain, aggregation=trimmed_mean, sync_mode=sync, lr_factor=0.3, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 4/9 (rung 0, 2 rounds): topology=bidirectional_ring, aggregation=uniform, sync_mode=async, lr_factor=0.3, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 5/9 (rung 0, 2 rounds): topology=star, aggregation=uniform, sync_mode=async, lr_factor=1.0, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 6/9 (rung 0, 2 rounds): topology=mesh, aggregation=trimmed_mean, sync_mode=sync, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 7/9 (rung 1, 4 rounds): topology=mesh, aggregation=trimmed_mean, sync_mode=sync, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 8/9 (rung 1, 4 rounds): topology=bidirectional_ring, aggregation=uniform, sync_mode=async, lr_factor=0.3, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 9/9 (rung 2, 10 rounds): topology=mesh, aggregation=trimmed_mean, sync_mode=sync, lr_factor=3.0, batch_size=32.
1. finish_workflow chosen by policy_hyperband: 9 of 9 configurations trained (hyperband).

Model left on every worker: ablation_training (worker1), global val 96.06%, test 92.43%, installed.

### Seed 42 (run `ca03f9f8-0fd3-43f5-ba29-2431126f6fcc`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,294 | 93.26% | 89.79% ± 2.57% | 95.97% |
| ablation_training | completed | chain | baseline-lr0.3x-bs64 | 28,294 | 38.42% | 36.09% ± 8.21% | 39.60% |
| ablation_training | completed | star | baseline-lr1x-bs32 | 28,294 | 47.47% | 43.95% ± 14.62% | 46.99% |
| ablation_training | completed | star | baseline-lr3x-bs64 | 28,294 | 41.53% | 39.19% ± 11.30% | 41.09% |
| ablation_training | completed | mesh | baseline-lr1x-bs64 | 28,294 | 31.11% | 29.11% ± 0.00% | 28.56% |
| ablation_training | completed | mesh | baseline-lr0.3x-bs32 | 28,294 | 51.09% | 45.16% ± 0.00% | 48.81% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 28,294 | 45.24% | 43.77% ± 0.00% | 47.50% |
| ablation_training | completed | mesh | baseline-lr0.3x-bs32 | 28,294 | 88.04% | 84.19% ± 0.00% | 88.33% |
| ablation_training | completed | star | baseline-lr1x-bs32 | 28,294 | 85.97% | 82.25% ± 3.66% | 87.86% |
| ablation_training | completed | mesh | baseline-lr0.3x-bs32 | 28,294 | 95.65% | 92.37% ± 0.00% | 94.79% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 93.26% | 87.77% | 89.79% | 85.21% | – | – | – |
| ablation_training | ablation_training | 38.42% | 25.68% | 36.09% | 24.43% | -54.84 | -54.84 | – |
| ablation_training | ablation_training | 47.47% | 33.97% | 43.95% | 31.86% | +9.05 | -45.79 | – |
| ablation_training | ablation_training | 41.53% | 25.27% | 39.19% | 22.77% | -5.94 | -51.73 | – |
| ablation_training | ablation_training | 31.11% | 31.11% | 29.11% | 29.11% | -10.41 | -62.14 | – |
| ablation_training | ablation_training | 51.09% | 51.09% | 45.16% | 45.16% | +19.97 | -42.17 | – |
| ablation_training | ablation_training | 45.24% | 45.24% | 43.77% | 43.77% | -5.84 | -48.01 | – |
| ablation_training | ablation_training | 88.04% | 88.04% | 84.19% | 84.19% | +42.80 | -5.21 | – |
| ablation_training | ablation_training | 85.97% | 80.16% | 82.25% | 76.18% | -2.07 | -7.29 | – |
| ablation_training | ablation_training | 95.65% | 95.65% | 92.37% | 92.37% | +9.68 | +2.39 | – |

Agent decisions:

1. ablation_training chosen by policy_hyperband: Hyperband trial 1/9 (rung 0, 2 rounds): topology=chain, aggregation=fedavg, sync_mode=sync, lr_factor=0.3, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 2/9 (rung 0, 2 rounds): topology=star, aggregation=fedavg, sync_mode=sync, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 3/9 (rung 0, 2 rounds): topology=star, aggregation=fedavg, sync_mode=semi_sync, lr_factor=3.0, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 4/9 (rung 0, 2 rounds): topology=mesh, aggregation=trimmed_mean, sync_mode=semi_sync, lr_factor=1.0, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 5/9 (rung 0, 2 rounds): topology=mesh, aggregation=trimmed_mean, sync_mode=sync, lr_factor=0.3, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 6/9 (rung 0, 2 rounds): topology=mesh, aggregation=trimmed_mean, sync_mode=semi_sync, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 7/9 (rung 1, 4 rounds): topology=mesh, aggregation=trimmed_mean, sync_mode=sync, lr_factor=0.3, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 8/9 (rung 1, 4 rounds): topology=star, aggregation=fedavg, sync_mode=sync, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 9/9 (rung 2, 10 rounds): topology=mesh, aggregation=trimmed_mean, sync_mode=sync, lr_factor=0.3, batch_size=32.
1. finish_workflow chosen by policy_hyperband: 9 of 9 configurations trained (hyperband).

Model left on every worker: ablation_training (worker1), global val 95.65%, test 92.37%, installed.
