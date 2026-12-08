# Agentic end-to-end supervisor runs: FASHION_MNIST, 3 seeds

Generated 2026-12-08 17:21 UTC by `scripts/paper_campaign.py`.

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
| dataset_split | dirichlet_a05 |
| rounds | 10 |
| local_epochs | 5 |
| measure_each_step | True |
| decision_policy | hyperband |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 77.87% ± 2.48 |
| Best model test accuracy | 87.28% ± 1.03 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 87.28% ± 1.03 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 80.68% | ablation_training | mesh | 28,810 | 88.72% ± 0.00% | n/a | 0 / 0 / 0 | 0.42 h |
| 17 | completed | 78.27% | ablation_training | mesh | 28,810 | 86.76% ± 0.00% | n/a | 0 / 0 / 0 | 0.38 h |
| 42 | completed | 74.65% | ablation_training | mesh | 28,810 | 86.37% ± 0.00% | n/a | 0 / 0 / 0 | 0.42 h |

### Seed 2026 (run `d29a09b9-0230-4d49-a240-0717cd5eb6bf`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 81.19% | 80.68% ± 2.15% | 87.69% |
| ablation_training | completed | star | baseline-lr3x-bs64 | 28,810 | 55.49% | 55.53% ± 20.33% | 67.56% |
| ablation_training | completed | star | baseline-lr1x-bs64 | 28,810 | 52.61% | 52.66% ± 20.99% | 64.02% |
| ablation_training | completed | star | baseline-lr0.3x-bs64 | 28,810 | 63.31% | 63.45% ± 5.03% | 78.28% |
| ablation_training | completed | star | baseline-lr1x-bs64 | 28,810 | 45.77% | 45.84% ± 19.29% | 53.19% |
| ablation_training | completed | mesh | baseline-lr3x-bs64 | 28,810 | 70.82% | 70.53% ± 0.00% | 70.43% |
| ablation_training | completed | directed_ring | baseline-lr3x-bs32 | 28,810 | 58.55% | 58.29% ± 7.62% | 72.48% |
| ablation_training | completed | mesh | baseline-lr3x-bs64 | 28,810 | 86.53% | 86.24% ± 0.00% | 85.75% |
| ablation_training | completed | star | baseline-lr0.3x-bs64 | 28,810 | 75.30% | 75.01% ± 2.56% | 88.18% |
| ablation_training | completed | mesh | baseline-lr3x-bs64 | 28,810 | 88.93% | 88.72% ± 0.00% | 88.67% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 81.19% | 77.93% | 80.68% | 77.81% | – | – | – |
| ablation_training | ablation_training | 55.49% | 10.08% | 55.53% | 10.10% | -25.70 | -25.70 | – |
| ablation_training | ablation_training | 52.61% | 11.25% | 52.66% | 11.22% | -2.87 | -28.57 | – |
| ablation_training | ablation_training | 63.31% | 53.87% | 63.45% | 53.74% | +10.70 | -17.88 | – |
| ablation_training | ablation_training | 45.77% | 10.03% | 45.84% | 10.06% | -17.54 | -35.42 | – |
| ablation_training | ablation_training | 70.82% | 70.82% | 70.53% | 70.53% | +25.05 | -10.37 | – |
| ablation_training | ablation_training | 58.55% | 49.82% | 58.29% | 48.95% | -12.27 | -22.64 | – |
| ablation_training | ablation_training | 86.53% | 86.53% | 86.24% | 86.24% | +27.99 | +5.35 | – |
| ablation_training | ablation_training | 75.30% | 72.10% | 75.01% | 71.83% | -11.23 | -5.89 | – |
| ablation_training | ablation_training | 88.93% | 88.93% | 88.72% | 88.72% | +13.63 | +7.75 | – |

Agent decisions:

1. ablation_training chosen by policy_hyperband: Hyperband trial 1/9 (rung 0, 2 rounds): topology=star, aggregation=fedavg, sync_mode=sync, lr_factor=3.0, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 2/9 (rung 0, 2 rounds): topology=star, aggregation=fedavg, sync_mode=async, lr_factor=1.0, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 3/9 (rung 0, 2 rounds): topology=star, aggregation=fedavg, sync_mode=sync, lr_factor=0.3, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 4/9 (rung 0, 2 rounds): topology=star, aggregation=trimmed_mean, sync_mode=async, lr_factor=1.0, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 5/9 (rung 0, 2 rounds): topology=mesh, aggregation=trimmed_mean, sync_mode=sync, lr_factor=3.0, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 6/9 (rung 0, 2 rounds): topology=directed_ring, aggregation=fedavg, sync_mode=async, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 7/9 (rung 1, 4 rounds): topology=mesh, aggregation=trimmed_mean, sync_mode=sync, lr_factor=3.0, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 8/9 (rung 1, 4 rounds): topology=star, aggregation=fedavg, sync_mode=sync, lr_factor=0.3, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 9/9 (rung 2, 10 rounds): topology=mesh, aggregation=trimmed_mean, sync_mode=sync, lr_factor=3.0, batch_size=64.
1. finish_workflow chosen by policy_hyperband: 9 of 9 configurations trained (hyperband).

Model left on every worker: ablation_training (worker1), global val 88.93%, test 88.72%, installed.

### Seed 17 (run `5fe20145-0f19-4831-88bc-9e1ef041dfc3`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 79.07% | 78.27% ± 3.79% | 80.69% |
| ablation_training | completed | chain | baseline-lr1x-bs64 | 28,810 | 67.49% | 66.99% ± 5.27% | 72.24% |
| ablation_training | completed | chain | baseline-lr0.3x-bs32 | 28,810 | 69.11% | 68.45% ± 4.49% | 77.59% |
| ablation_training | completed | chain | baseline-lr1x-bs64 | 28,810 | 53.72% | 53.48% ± 18.15% | 60.44% |
| ablation_training | completed | mesh | baseline-lr0.3x-bs64 | 28,810 | 78.27% | 78.08% ± 0.00% | 78.51% |
| ablation_training | completed | directed_ring | baseline-lr3x-bs64 | 28,810 | 53.04% | 52.67% ± 5.97% | 58.51% |
| ablation_training | completed | star | baseline-lr3x-bs64 | 28,810 | 35.07% | 34.69% ± 17.00% | 42.05% |
| ablation_training | completed | mesh | baseline-lr0.3x-bs64 | 28,810 | 83.80% | 83.55% ± 0.00% | 83.94% |
| ablation_training | completed | chain | baseline-lr0.3x-bs32 | 28,810 | 73.36% | 72.57% ± 5.18% | 84.28% |
| ablation_training | completed | mesh | baseline-lr0.3x-bs64 | 28,810 | 87.25% | 86.76% ± 0.00% | 87.05% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 79.07% | 72.37% | 78.27% | 71.37% | – | – | – |
| ablation_training | ablation_training | 67.49% | 59.27% | 66.99% | 59.35% | -11.59 | -11.59 | – |
| ablation_training | ablation_training | 69.11% | 63.25% | 68.45% | 61.57% | +1.62 | -9.96 | – |
| ablation_training | ablation_training | 53.72% | 13.32% | 53.48% | 13.12% | -15.39 | -25.35 | – |
| ablation_training | ablation_training | 78.27% | 78.27% | 78.08% | 78.08% | +24.54 | -0.80 | – |
| ablation_training | ablation_training | 53.04% | 44.43% | 52.67% | 44.30% | -25.23 | -26.04 | – |
| ablation_training | ablation_training | 35.07% | 10.30% | 34.69% | 10.31% | -17.97 | -44.00 | – |
| ablation_training | ablation_training | 83.80% | 83.80% | 83.55% | 83.55% | +48.73 | +4.73 | – |
| ablation_training | ablation_training | 73.36% | 65.00% | 72.57% | 63.95% | -10.44 | -5.71 | – |
| ablation_training | ablation_training | 87.25% | 87.25% | 86.76% | 86.76% | +13.89 | +8.18 | – |

Agent decisions:

1. ablation_training chosen by policy_hyperband: Hyperband trial 1/9 (rung 0, 2 rounds): topology=chain, aggregation=uniform, sync_mode=semi_sync, lr_factor=1.0, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 2/9 (rung 0, 2 rounds): topology=chain, aggregation=trimmed_mean, sync_mode=semi_sync, lr_factor=0.3, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 3/9 (rung 0, 2 rounds): topology=chain, aggregation=uniform, sync_mode=async, lr_factor=1.0, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 4/9 (rung 0, 2 rounds): topology=mesh, aggregation=metropolis, sync_mode=semi_sync, lr_factor=0.3, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 5/9 (rung 0, 2 rounds): topology=directed_ring, aggregation=uniform, sync_mode=sync, lr_factor=3.0, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 6/9 (rung 0, 2 rounds): topology=star, aggregation=fedavg, sync_mode=async, lr_factor=3.0, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 7/9 (rung 1, 4 rounds): topology=mesh, aggregation=metropolis, sync_mode=semi_sync, lr_factor=0.3, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 8/9 (rung 1, 4 rounds): topology=chain, aggregation=trimmed_mean, sync_mode=semi_sync, lr_factor=0.3, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 9/9 (rung 2, 10 rounds): topology=mesh, aggregation=metropolis, sync_mode=semi_sync, lr_factor=0.3, batch_size=64.
1. finish_workflow chosen by policy_hyperband: 9 of 9 configurations trained (hyperband).

Model left on every worker: ablation_training (worker1), global val 87.25%, test 86.76%, installed.

### Seed 42 (run `74783add-2747-40c6-8ca2-146d799c5767`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 74.60% | 74.65% ± 5.33% | 84.80% |
| ablation_training | completed | chain | baseline-lr1x-bs64 | 28,810 | 65.92% | 65.41% ± 9.19% | 80.13% |
| ablation_training | completed | star | baseline-lr0.3x-bs32 | 28,810 | 60.43% | 60.17% ± 8.38% | 85.95% |
| ablation_training | completed | mesh | baseline-lr0.3x-bs32 | 28,810 | 73.48% | 72.97% ± 0.00% | 73.49% |
| ablation_training | completed | mesh | baseline-lr0.3x-bs64 | 28,810 | 66.15% | 66.01% ± 0.00% | 66.25% |
| ablation_training | completed | bidirectional_ring | baseline-lr3x-bs32 | 28,810 | 39.43% | 39.48% ± 8.75% | 52.66% |
| ablation_training | completed | bidirectional_ring | baseline-lr3x-bs64 | 28,810 | 49.10% | 48.92% ± 5.25% | 59.46% |
| ablation_training | completed | mesh | baseline-lr0.3x-bs32 | 28,810 | 83.10% | 82.98% ± 0.00% | 83.89% |
| ablation_training | completed | mesh | baseline-lr0.3x-bs64 | 28,810 | 78.82% | 78.62% ± 0.00% | 78.87% |
| ablation_training | completed | mesh | baseline-lr0.3x-bs32 | 28,810 | 86.50% | 86.37% ± 0.00% | 87.42% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 74.60% | 64.50% | 74.65% | 63.77% | – | – | – |
| ablation_training | ablation_training | 65.92% | 47.67% | 65.41% | 47.11% | -8.67 | -8.67 | – |
| ablation_training | ablation_training | 60.43% | 45.67% | 60.17% | 45.24% | -5.49 | -14.16 | – |
| ablation_training | ablation_training | 73.48% | 73.48% | 72.97% | 72.97% | +13.05 | -1.11 | – |
| ablation_training | ablation_training | 66.15% | 66.15% | 66.01% | 66.01% | -7.33 | -8.45 | – |
| ablation_training | ablation_training | 39.43% | 25.12% | 39.48% | 25.78% | -26.72 | -35.17 | – |
| ablation_training | ablation_training | 49.10% | 41.58% | 48.92% | 41.19% | +9.67 | -25.50 | – |
| ablation_training | ablation_training | 83.10% | 83.10% | 82.98% | 82.98% | +34.00 | +8.50 | – |
| ablation_training | ablation_training | 78.82% | 78.82% | 78.62% | 78.62% | -4.28 | +4.22 | – |
| ablation_training | ablation_training | 86.50% | 86.50% | 86.37% | 86.37% | +7.68 | +11.90 | – |

Agent decisions:

1. ablation_training chosen by policy_hyperband: Hyperband trial 1/9 (rung 0, 2 rounds): topology=chain, aggregation=trimmed_mean, sync_mode=sync, lr_factor=1.0, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 2/9 (rung 0, 2 rounds): topology=star, aggregation=metropolis, sync_mode=async, lr_factor=0.3, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 3/9 (rung 0, 2 rounds): topology=mesh, aggregation=trimmed_mean, sync_mode=sync, lr_factor=0.3, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 4/9 (rung 0, 2 rounds): topology=mesh, aggregation=fedavg, sync_mode=semi_sync, lr_factor=0.3, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 5/9 (rung 0, 2 rounds): topology=bidirectional_ring, aggregation=fedavg, sync_mode=sync, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 6/9 (rung 0, 2 rounds): topology=bidirectional_ring, aggregation=fedavg, sync_mode=sync, lr_factor=3.0, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 7/9 (rung 1, 4 rounds): topology=mesh, aggregation=trimmed_mean, sync_mode=sync, lr_factor=0.3, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 8/9 (rung 1, 4 rounds): topology=mesh, aggregation=fedavg, sync_mode=semi_sync, lr_factor=0.3, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 9/9 (rung 2, 10 rounds): topology=mesh, aggregation=trimmed_mean, sync_mode=sync, lr_factor=0.3, batch_size=32.
1. finish_workflow chosen by policy_hyperband: 9 of 9 configurations trained (hyperband).

Model left on every worker: ablation_training (worker1), global val 86.50%, test 86.37%, installed.
