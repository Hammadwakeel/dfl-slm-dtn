# Agentic end-to-end supervisor runs: FEMNIST, 3 seeds

Generated 2026-12-09 08:35 UTC by `scripts/paper_campaign.py`.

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
| dataset_split | dirichlet_a05 |
| rounds | 15 |
| local_epochs | 5 |
| measure_each_step | True |
| decision_policy | hyperband |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 68.56% ± 2.13 |
| Best model test accuracy | 76.24% ± 4.38 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 77.83% ± 2.70 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 65.56% | ablation_training | mesh | 35,518 | 77.42% ± 0.00% | n/a | 0 / 0 / 0 | 0.58 h |
| 17 | completed | 70.39% | Baseline | directed_ring | 35,518 | 70.39% ± 2.39% | n/a | 0 / 0 / 0 | 0.52 h |
| 42 | completed | 69.72% | ablation_training | mesh | 35,518 | 80.92% ± 0.66% | n/a | 0 / 0 / 0 | 0.54 h |

### Seed 2026 (run `d659ffe9-9b9a-432d-a27d-25bff45c86e4`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 66.06% | 65.56% ± 2.66% | 73.78% |
| ablation_training | completed | star | baseline-lr3x-bs64 | 35,518 | 49.32% | 48.88% ± 17.93% | 68.02% |
| ablation_training | completed | bidirectional_ring | baseline-lr0.3x-bs64 | 35,518 | 36.92% | 36.89% ± 1.87% | 47.91% |
| ablation_training | completed | bidirectional_ring | baseline-lr1x-bs64 | 35,518 | 25.69% | 25.64% ± 10.10% | 31.93% |
| ablation_training | completed | directed_ring | baseline-lr3x-bs32 | 35,518 | 33.56% | 33.30% ± 8.60% | 44.11% |
| ablation_training | completed | mesh | baseline-lr3x-bs64 | 35,518 | 21.97% | 22.66% ± 0.00% | 22.54% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 35,518 | 53.59% | 53.13% ± 0.00% | 52.83% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 35,518 | 73.60% | 73.01% ± 0.00% | 72.89% |
| ablation_training | completed | star | baseline-lr3x-bs64 | 35,518 | 47.84% | 47.49% ± 17.83% | 67.29% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 35,518 | 78.11% | 77.42% ± 0.00% | 78.15% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 66.06% | 61.54% | 65.56% | 61.98% | – | – | – |
| ablation_training | ablation_training | 49.32% | 2.28% | 48.88% | 2.30% | -16.73 | -16.73 | – |
| ablation_training | ablation_training | 36.92% | 34.29% | 36.89% | 34.91% | -12.41 | -29.14 | – |
| ablation_training | ablation_training | 25.69% | 10.69% | 25.64% | 10.91% | -11.23 | -40.37 | – |
| ablation_training | ablation_training | 33.56% | 17.22% | 33.30% | 17.28% | +7.87 | -32.50 | – |
| ablation_training | ablation_training | 21.97% | 21.97% | 22.66% | 22.66% | -11.59 | -44.09 | – |
| ablation_training | ablation_training | 53.59% | 53.59% | 53.13% | 53.13% | +31.62 | -12.46 | – |
| ablation_training | ablation_training | 73.60% | 73.60% | 73.01% | 73.01% | +20.00 | +7.54 | – |
| ablation_training | ablation_training | 47.84% | 2.25% | 47.49% | 2.25% | -25.75 | -18.21 | – |
| ablation_training | ablation_training | 78.11% | 78.11% | 77.42% | 77.42% | +30.27 | +12.06 | – |

Agent decisions:

1. ablation_training chosen by policy_hyperband: Hyperband trial 1/9 (rung 0, 2 rounds): topology=star, aggregation=metropolis, sync_mode=sync, lr_factor=3.0, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 2/9 (rung 0, 2 rounds): topology=bidirectional_ring, aggregation=fedavg, sync_mode=sync, lr_factor=0.3, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 3/9 (rung 0, 2 rounds): topology=bidirectional_ring, aggregation=metropolis, sync_mode=async, lr_factor=1.0, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 4/9 (rung 0, 2 rounds): topology=directed_ring, aggregation=metropolis, sync_mode=semi_sync, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 5/9 (rung 0, 2 rounds): topology=mesh, aggregation=uniform, sync_mode=semi_sync, lr_factor=3.0, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 6/9 (rung 0, 2 rounds): topology=mesh, aggregation=fedavg, sync_mode=sync, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 7/9 (rung 1, 5 rounds): topology=mesh, aggregation=fedavg, sync_mode=sync, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 8/9 (rung 1, 5 rounds): topology=star, aggregation=metropolis, sync_mode=sync, lr_factor=3.0, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 9/9 (rung 2, 15 rounds): topology=mesh, aggregation=fedavg, sync_mode=sync, lr_factor=1.0, batch_size=32.
1. finish_workflow chosen by policy_hyperband: 9 of 9 configurations trained (hyperband).

Model left on every worker: ablation_training (worker1), global val 78.11%, test 77.42%, installed.

### Seed 17 (run `7d57c5b5-cce0-45bf-8d7f-5beb04e92742`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 70.47% | 70.39% ± 2.39% | 76.36% |
| ablation_training | completed | bidirectional_ring | baseline-lr3x-bs64 | 35,518 | 22.36% | 22.27% ± 10.67% | 26.02% |
| ablation_training | completed | star | baseline-lr3x-bs32 | 35,518 | 23.77% | 23.76% ± 14.10% | 27.74% |
| ablation_training | completed | directed_ring | baseline-lr3x-bs64 | 35,518 | 35.94% | 35.97% ± 16.10% | 42.14% |
| ablation_training | completed | star | baseline-lr3x-bs32 | 35,518 | 30.70% | 30.61% ± 8.43% | 38.30% |
| ablation_training | completed | bidirectional_ring | baseline-lr0.3x-bs32 | 35,518 | 32.80% | 32.78% ± 5.54% | 42.77% |
| ablation_training | completed | bidirectional_ring | baseline-lr3x-bs64 | 35,518 | 34.33% | 34.26% ± 12.13% | 42.51% |
| ablation_training | completed | directed_ring | baseline-lr3x-bs64 | 35,518 | 57.00% | 56.70% ± 8.88% | 63.24% |
| ablation_training | completed | bidirectional_ring | baseline-lr3x-bs64 | 35,518 | 63.26% | 62.93% ± 3.01% | 73.90% |
| ablation_training | completed | bidirectional_ring | baseline-lr3x-bs64 | 35,518 | 65.57% | 65.57% ± 5.36% | 77.21% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 70.47% | 66.51% | 70.39% | 67.17% | – | – | – |
| ablation_training | ablation_training | 22.36% | 6.33% | 22.27% | 6.26% | -48.11 | -48.11 | – |
| ablation_training | ablation_training | 23.77% | 5.85% | 23.76% | 5.75% | +1.42 | -46.69 | – |
| ablation_training | ablation_training | 35.94% | 3.13% | 35.97% | 3.16% | +12.16 | -34.53 | – |
| ablation_training | ablation_training | 30.70% | 17.07% | 30.61% | 17.64% | -5.24 | -39.77 | – |
| ablation_training | ablation_training | 32.80% | 22.69% | 32.78% | 22.25% | +2.10 | -37.66 | – |
| ablation_training | ablation_training | 34.33% | 5.67% | 34.26% | 5.41% | +1.53 | -36.14 | – |
| ablation_training | ablation_training | 57.00% | 35.07% | 56.70% | 34.75% | +22.67 | -13.47 | – |
| ablation_training | ablation_training | 63.26% | 59.71% | 62.93% | 59.25% | +6.27 | -7.21 | – |
| ablation_training | ablation_training | 65.57% | 54.29% | 65.57% | 54.97% | +2.30 | -4.90 | – |

Agent decisions:

1. ablation_training chosen by policy_hyperband: Hyperband trial 1/9 (rung 0, 2 rounds): topology=bidirectional_ring, aggregation=uniform, sync_mode=async, lr_factor=3.0, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 2/9 (rung 0, 2 rounds): topology=star, aggregation=uniform, sync_mode=async, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 3/9 (rung 0, 2 rounds): topology=directed_ring, aggregation=trimmed_mean, sync_mode=sync, lr_factor=3.0, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 4/9 (rung 0, 2 rounds): topology=star, aggregation=trimmed_mean, sync_mode=semi_sync, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 5/9 (rung 0, 2 rounds): topology=bidirectional_ring, aggregation=uniform, sync_mode=semi_sync, lr_factor=0.3, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 6/9 (rung 0, 2 rounds): topology=bidirectional_ring, aggregation=trimmed_mean, sync_mode=async, lr_factor=3.0, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 7/9 (rung 1, 5 rounds): topology=directed_ring, aggregation=trimmed_mean, sync_mode=sync, lr_factor=3.0, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 8/9 (rung 1, 5 rounds): topology=bidirectional_ring, aggregation=trimmed_mean, sync_mode=async, lr_factor=3.0, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 9/9 (rung 2, 15 rounds): topology=bidirectional_ring, aggregation=trimmed_mean, sync_mode=async, lr_factor=3.0, batch_size=64.
1. finish_workflow chosen by policy_hyperband: 9 of 9 configurations trained (hyperband).

Model left on every worker: Baseline (worker7), global val 74.88%, test 74.75%, installed.

### Seed 42 (run `2138e77b-d8d9-4078-982b-e36083301250`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 69.85% | 69.72% ± 4.52% | 78.50% |
| ablation_training | completed | star | baseline-lr3x-bs64 | 35,518 | 37.74% | 37.36% ± 12.01% | 50.81% |
| ablation_training | completed | mesh | baseline-lr1x-bs64 | 35,518 | 36.77% | 36.53% ± 11.19% | 37.54% |
| ablation_training | completed | star | baseline-lr3x-bs64 | 35,518 | 41.32% | 40.83% ± 15.28% | 52.68% |
| ablation_training | completed | bidirectional_ring | baseline-lr0.3x-bs32 | 35,518 | 43.33% | 43.07% ± 6.45% | 61.53% |
| ablation_training | completed | mesh | baseline-lr3x-bs64 | 35,518 | 49.31% | 49.16% ± 7.43% | 48.87% |
| ablation_training | completed | directed_ring | baseline-lr3x-bs64 | 35,518 | 31.28% | 31.18% ± 10.96% | 41.59% |
| ablation_training | completed | mesh | baseline-lr3x-bs64 | 35,518 | 76.12% | 76.52% ± 0.69% | 76.24% |
| ablation_training | completed | bidirectional_ring | baseline-lr0.3x-bs32 | 35,518 | 56.60% | 56.12% ± 7.32% | 75.77% |
| ablation_training | completed | mesh | baseline-lr3x-bs64 | 35,518 | 80.84% | 80.92% ± 0.66% | 81.12% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 69.85% | 59.73% | 69.72% | 59.84% | – | – | – |
| ablation_training | ablation_training | 37.74% | 16.09% | 37.36% | 15.27% | -32.11 | -32.11 | – |
| ablation_training | ablation_training | 36.77% | 20.70% | 36.53% | 21.04% | -0.97 | -33.08 | – |
| ablation_training | ablation_training | 41.32% | 9.08% | 40.83% | 9.03% | +4.54 | -28.54 | – |
| ablation_training | ablation_training | 43.33% | 30.69% | 43.07% | 30.70% | +2.02 | -26.52 | – |
| ablation_training | ablation_training | 49.31% | 39.57% | 49.16% | 39.48% | +5.98 | -20.54 | – |
| ablation_training | ablation_training | 31.28% | 6.10% | 31.18% | 6.10% | -18.03 | -38.57 | – |
| ablation_training | ablation_training | 76.12% | 75.23% | 76.52% | 75.34% | +44.84 | +6.27 | – |
| ablation_training | ablation_training | 56.60% | 43.62% | 56.12% | 42.73% | -19.52 | -13.25 | – |
| ablation_training | ablation_training | 80.84% | 79.30% | 80.92% | 79.28% | +24.24 | +10.99 | – |

Agent decisions:

1. ablation_training chosen by policy_hyperband: Hyperband trial 1/9 (rung 0, 2 rounds): topology=star, aggregation=uniform, sync_mode=semi_sync, lr_factor=3.0, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 2/9 (rung 0, 2 rounds): topology=mesh, aggregation=fedavg, sync_mode=async, lr_factor=1.0, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 3/9 (rung 0, 2 rounds): topology=star, aggregation=fedavg, sync_mode=semi_sync, lr_factor=3.0, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 4/9 (rung 0, 2 rounds): topology=bidirectional_ring, aggregation=trimmed_mean, sync_mode=semi_sync, lr_factor=0.3, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 5/9 (rung 0, 2 rounds): topology=mesh, aggregation=trimmed_mean, sync_mode=async, lr_factor=3.0, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 6/9 (rung 0, 2 rounds): topology=directed_ring, aggregation=metropolis, sync_mode=async, lr_factor=3.0, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 7/9 (rung 1, 5 rounds): topology=mesh, aggregation=trimmed_mean, sync_mode=async, lr_factor=3.0, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 8/9 (rung 1, 5 rounds): topology=bidirectional_ring, aggregation=trimmed_mean, sync_mode=semi_sync, lr_factor=0.3, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 9/9 (rung 2, 15 rounds): topology=mesh, aggregation=trimmed_mean, sync_mode=async, lr_factor=3.0, batch_size=64.
1. finish_workflow chosen by policy_hyperband: 9 of 9 configurations trained (hyperband).

Model left on every worker: ablation_training (worker6), global val 81.35%, test 81.32%, installed.
