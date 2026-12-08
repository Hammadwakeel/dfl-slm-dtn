# Agentic end-to-end supervisor runs: MNIST, 3 seeds

Generated 2026-12-07 22:37 UTC by `scripts/paper_campaign.py`.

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
| dataset_split | dirichlet_a05 |
| rounds | 5 |
| local_epochs | 3 |
| measure_each_step | True |
| decision_policy | hyperband |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 93.82% ± 1.66 |
| Best model test accuracy | 97.60% ± 0.81 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 97.99% ± 0.36 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 94.42% | ablation_training | bidirectional_ring | 32,794 | 96.52% ± 1.30% | n/a | 0 / 0 / 0 | 0.46 h |
| 17 | completed | 91.56% | ablation_training | mesh | 32,794 | 98.49% ± 0.00% | n/a | 0 / 0 / 0 | 0.50 h |
| 42 | completed | 95.48% | ablation_training | mesh | 32,794 | 97.79% ± 0.00% | n/a | 0 / 0 / 0 | 0.50 h |

### Seed 2026 (run `6a8055ff-3b6a-46f0-98a3-c6598c6af5d3`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 93.81% | 94.42% ± 5.58% | 97.73% |
| ablation_training | completed | bidirectional_ring | baseline-lr3x-bs64 | 32,794 | 39.35% | 39.27% ± 13.91% | 43.15% |
| ablation_training | completed | mesh | baseline-lr0.3x-bs64 | 32,794 | 30.31% | 29.69% ± 0.00% | 28.11% |
| ablation_training | completed | mesh | baseline-lr0.3x-bs64 | 32,794 | 29.97% | 29.02% ± 0.00% | 27.35% |
| ablation_training | completed | chain | baseline-lr1x-bs64 | 32,794 | 50.86% | 51.03% ± 10.87% | 56.46% |
| ablation_training | completed | mesh | baseline-lr3x-bs32 | 32,794 | 38.77% | 39.27% ± 0.00% | 36.24% |
| ablation_training | completed | bidirectional_ring | baseline-lr0.3x-bs32 | 32,794 | 72.88% | 73.06% ± 8.20% | 76.50% |
| ablation_training | completed | bidirectional_ring | baseline-lr0.3x-bs32 | 32,794 | 90.40% | 91.01% ± 2.81% | 94.22% |
| ablation_training | completed | chain | baseline-lr1x-bs64 | 32,794 | 88.96% | 89.52% ± 5.78% | 92.44% |
| ablation_training | completed | bidirectional_ring | baseline-lr0.3x-bs32 | 32,794 | 96.02% | 96.52% ± 1.30% | 97.37% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 93.81% | 79.45% | 94.42% | 79.85% | – | – | – |
| ablation_training | ablation_training | 39.35% | 19.15% | 39.27% | 18.88% | -54.45 | -54.45 | – |
| ablation_training | ablation_training | 30.31% | 30.31% | 29.69% | 29.69% | -9.05 | -63.50 | – |
| ablation_training | ablation_training | 29.97% | 29.97% | 29.02% | 29.02% | -0.33 | -63.83 | – |
| ablation_training | ablation_training | 50.86% | 33.62% | 51.03% | 33.48% | +20.88 | -42.95 | – |
| ablation_training | ablation_training | 38.77% | 38.77% | 39.27% | 39.27% | -12.08 | -55.03 | – |
| ablation_training | ablation_training | 72.88% | 61.08% | 73.06% | 60.37% | +34.11 | -20.93 | – |
| ablation_training | ablation_training | 90.40% | 84.76% | 91.01% | 85.10% | +17.52 | -3.40 | – |
| ablation_training | ablation_training | 88.96% | 74.81% | 89.52% | 75.38% | -1.44 | -4.84 | – |
| ablation_training | ablation_training | 96.02% | 93.15% | 96.52% | 93.31% | +7.06 | +2.21 | – |

Agent decisions:

1. ablation_training chosen by policy_hyperband: Hyperband trial 1/9 (rung 0, 1 rounds): topology=bidirectional_ring, aggregation=trimmed_mean, sync_mode=sync, lr_factor=3.0, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 2/9 (rung 0, 1 rounds): topology=mesh, aggregation=trimmed_mean, sync_mode=semi_sync, lr_factor=0.3, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 3/9 (rung 0, 1 rounds): topology=mesh, aggregation=metropolis, sync_mode=semi_sync, lr_factor=0.3, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 4/9 (rung 0, 1 rounds): topology=chain, aggregation=fedavg, sync_mode=semi_sync, lr_factor=1.0, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 5/9 (rung 0, 1 rounds): topology=mesh, aggregation=trimmed_mean, sync_mode=semi_sync, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 6/9 (rung 0, 1 rounds): topology=bidirectional_ring, aggregation=fedavg, sync_mode=semi_sync, lr_factor=0.3, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 7/9 (rung 1, 2 rounds): topology=bidirectional_ring, aggregation=fedavg, sync_mode=semi_sync, lr_factor=0.3, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 8/9 (rung 1, 2 rounds): topology=chain, aggregation=fedavg, sync_mode=semi_sync, lr_factor=1.0, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 9/9 (rung 2, 5 rounds): topology=bidirectional_ring, aggregation=fedavg, sync_mode=semi_sync, lr_factor=0.3, batch_size=32.
1. finish_workflow chosen by policy_hyperband: 9 of 9 configurations trained (hyperband).

Model left on every worker: ablation_training (worker1), global val 97.10%, test 97.69%, installed.

### Seed 17 (run `9d7c540f-af5f-433e-ae25-222b1168343a`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 91.28% | 91.56% ± 3.29% | 97.15% |
| ablation_training | completed | star | baseline-lr0.3x-bs32 | 32,794 | 51.99% | 52.31% ± 11.77% | 76.73% |
| ablation_training | completed | bidirectional_ring | baseline-lr0.3x-bs64 | 32,794 | 36.12% | 36.37% ± 12.96% | 56.73% |
| ablation_training | completed | directed_ring | baseline-lr0.3x-bs32 | 32,794 | 61.14% | 61.42% ± 12.22% | 84.60% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 32,794 | 63.53% | 64.39% ± 0.00% | 64.07% |
| ablation_training | completed | star | baseline-lr3x-bs32 | 32,794 | 51.32% | 51.59% ± 21.24% | 62.06% |
| ablation_training | completed | mesh | baseline-lr3x-bs64 | 32,794 | 11.42% | 11.46% ± 0.00% | 10.26% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 32,794 | 95.45% | 95.35% ± 0.00% | 95.22% |
| ablation_training | completed | directed_ring | baseline-lr0.3x-bs32 | 32,794 | 78.11% | 78.22% ± 9.62% | 94.21% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 32,794 | 98.37% | 98.49% ± 0.00% | 98.44% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 91.28% | 86.26% | 91.56% | 86.50% | – | – | – |
| ablation_training | ablation_training | 51.99% | 37.17% | 52.31% | 37.14% | -39.29 | -39.29 | – |
| ablation_training | ablation_training | 36.12% | 21.15% | 36.37% | 20.58% | -15.87 | -55.16 | – |
| ablation_training | ablation_training | 61.14% | 39.04% | 61.42% | 38.64% | +25.02 | -30.14 | – |
| ablation_training | ablation_training | 63.53% | 63.53% | 64.39% | 64.39% | +2.39 | -27.75 | – |
| ablation_training | ablation_training | 51.32% | 17.47% | 51.59% | 17.40% | -12.21 | -39.96 | – |
| ablation_training | ablation_training | 11.42% | 11.42% | 11.46% | 11.46% | -39.90 | -79.86 | – |
| ablation_training | ablation_training | 95.45% | 95.45% | 95.35% | 95.35% | +84.03 | +4.17 | – |
| ablation_training | ablation_training | 78.11% | 59.18% | 78.22% | 59.75% | -17.34 | -13.16 | – |
| ablation_training | ablation_training | 98.37% | 98.37% | 98.49% | 98.49% | +20.25 | +7.09 | – |

Agent decisions:

1. ablation_training chosen by policy_hyperband: Hyperband trial 1/9 (rung 0, 1 rounds): topology=star, aggregation=fedavg, sync_mode=sync, lr_factor=0.3, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 2/9 (rung 0, 1 rounds): topology=bidirectional_ring, aggregation=uniform, sync_mode=semi_sync, lr_factor=0.3, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 3/9 (rung 0, 1 rounds): topology=directed_ring, aggregation=fedavg, sync_mode=semi_sync, lr_factor=0.3, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 4/9 (rung 0, 1 rounds): topology=mesh, aggregation=trimmed_mean, sync_mode=sync, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 5/9 (rung 0, 1 rounds): topology=star, aggregation=trimmed_mean, sync_mode=sync, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 6/9 (rung 0, 1 rounds): topology=mesh, aggregation=trimmed_mean, sync_mode=sync, lr_factor=3.0, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 7/9 (rung 1, 2 rounds): topology=mesh, aggregation=trimmed_mean, sync_mode=sync, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 8/9 (rung 1, 2 rounds): topology=directed_ring, aggregation=fedavg, sync_mode=semi_sync, lr_factor=0.3, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 9/9 (rung 2, 5 rounds): topology=mesh, aggregation=trimmed_mean, sync_mode=sync, lr_factor=1.0, batch_size=32.
1. finish_workflow chosen by policy_hyperband: 9 of 9 configurations trained (hyperband).

Model left on every worker: ablation_training (worker1), global val 98.37%, test 98.49%, installed.

### Seed 42 (run `0aa5145c-e9b1-4632-b4f5-0bad5e0114f9`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 95.26% | 95.48% ± 2.24% | 96.19% |
| ablation_training | completed | star | baseline-lr1x-bs32 | 32,794 | 73.17% | 73.67% ± 14.92% | 88.48% |
| ablation_training | completed | directed_ring | baseline-lr3x-bs64 | 32,794 | 40.86% | 41.13% ± 28.17% | 43.74% |
| ablation_training | completed | mesh | baseline-lr0.3x-bs32 | 32,794 | 44.47% | 45.63% ± 0.00% | 46.07% |
| ablation_training | completed | mesh | baseline-lr0.3x-bs64 | 32,794 | 19.68% | 19.93% ± 2.50% | 20.54% |
| ablation_training | completed | directed_ring | baseline-lr3x-bs64 | 32,794 | 43.54% | 43.73% ± 24.54% | 49.78% |
| ablation_training | completed | mesh | baseline-lr3x-bs32 | 32,794 | 12.74% | 12.80% ± 0.00% | 12.60% |
| ablation_training | completed | star | baseline-lr1x-bs32 | 32,794 | 78.41% | 79.00% ± 18.61% | 88.91% |
| ablation_training | completed | mesh | baseline-lr0.3x-bs32 | 32,794 | 94.62% | 95.13% ± 0.00% | 94.60% |
| ablation_training | completed | mesh | baseline-lr0.3x-bs32 | 32,794 | 97.67% | 97.79% ± 0.00% | 97.53% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 95.26% | 91.28% | 95.48% | 91.08% | – | – | – |
| ablation_training | ablation_training | 73.17% | 52.76% | 73.67% | 53.04% | -22.09 | -22.09 | – |
| ablation_training | ablation_training | 40.86% | 14.74% | 41.13% | 15.59% | -32.31 | -54.40 | – |
| ablation_training | ablation_training | 44.47% | 44.47% | 45.63% | 45.63% | +3.62 | -50.79 | – |
| ablation_training | ablation_training | 19.68% | 17.34% | 19.93% | 17.38% | -24.79 | -75.58 | – |
| ablation_training | ablation_training | 43.54% | 16.85% | 43.73% | 16.82% | +23.86 | -51.72 | – |
| ablation_training | ablation_training | 12.74% | 12.74% | 12.80% | 12.80% | -30.81 | -82.53 | – |
| ablation_training | ablation_training | 78.41% | 34.34% | 79.00% | 34.81% | +65.68 | -16.85 | – |
| ablation_training | ablation_training | 94.62% | 94.62% | 95.13% | 95.13% | +16.20 | -0.65 | – |
| ablation_training | ablation_training | 97.67% | 97.67% | 97.79% | 97.79% | +3.05 | +2.40 | – |

Agent decisions:

1. ablation_training chosen by policy_hyperband: Hyperband trial 1/9 (rung 0, 1 rounds): topology=star, aggregation=metropolis, sync_mode=async, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 2/9 (rung 0, 1 rounds): topology=directed_ring, aggregation=fedavg, sync_mode=semi_sync, lr_factor=3.0, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 3/9 (rung 0, 1 rounds): topology=mesh, aggregation=metropolis, sync_mode=sync, lr_factor=0.3, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 4/9 (rung 0, 1 rounds): topology=mesh, aggregation=uniform, sync_mode=async, lr_factor=0.3, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 5/9 (rung 0, 1 rounds): topology=directed_ring, aggregation=trimmed_mean, sync_mode=semi_sync, lr_factor=3.0, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 6/9 (rung 0, 1 rounds): topology=mesh, aggregation=fedavg, sync_mode=sync, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 7/9 (rung 1, 2 rounds): topology=star, aggregation=metropolis, sync_mode=async, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 8/9 (rung 1, 2 rounds): topology=mesh, aggregation=metropolis, sync_mode=sync, lr_factor=0.3, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 9/9 (rung 2, 5 rounds): topology=mesh, aggregation=metropolis, sync_mode=sync, lr_factor=0.3, batch_size=32.
1. finish_workflow chosen by policy_hyperband: 9 of 9 configurations trained (hyperband).

Model left on every worker: ablation_training (worker1), global val 97.67%, test 97.79%, installed.
