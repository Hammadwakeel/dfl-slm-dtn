# Agentic end-to-end supervisor runs: FASHION_MNIST, 3 seeds

Generated 2026-12-25 22:04 UTC by `scripts/paper_campaign.py`.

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
| dataset_split | dirichlet_a01 |
| rounds | 10 |
| local_epochs | 5 |
| measure_each_step | True |
| decision_policy | hyperband |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 40.02% ± 4.09 |
| Best model test accuracy | 56.16% ± 9.53 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 61.45% ± 2.50 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 34.24% | ablation_training | mesh | 28,810 | 60.84% ± 0.00% | n/a | 0 / 0 / 0 | 0.52 h |
| 17 | completed | 42.88% | Baseline | directed_ring | 28,810 | 42.88% ± 8.82% | n/a | 0 / 0 / 0 | 0.52 h |
| 42 | completed | 42.95% | ablation_training | mesh | 28,810 | 64.77% ± 0.00% | n/a | 0 / 0 / 0 | 0.56 h |

### Seed 2026 (run `dca5f5c4-3ffd-48ea-aa10-aade1fe33a0e`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 34.50% | 34.24% ± 11.35% | 63.57% |
| ablation_training | completed | chain | baseline-lr1x-bs64 | 28,810 | 33.97% | 33.76% ± 15.33% | 60.66% |
| ablation_training | completed | directed_ring | baseline-lr0.3x-bs64 | 28,810 | 33.38% | 33.36% ± 15.22% | 61.79% |
| ablation_training | completed | mesh | baseline-lr3x-bs64 | 28,810 | 10.09% | 10.08% ± 0.22% | 8.20% |
| ablation_training | completed | mesh | baseline-lr0.3x-bs32 | 28,810 | 53.75% | 54.01% ± 0.00% | 47.65% |
| ablation_training | completed | star | baseline-lr0.3x-bs64 | 28,810 | 28.62% | 28.80% ± 14.32% | 76.27% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs32 | 28,810 | 31.45% | 31.57% ± 17.64% | 67.08% |
| ablation_training | completed | mesh | baseline-lr0.3x-bs32 | 28,810 | 56.07% | 56.14% ± 0.00% | 50.64% |
| ablation_training | completed | chain | baseline-lr1x-bs64 | 28,810 | 37.98% | 37.97% ± 13.43% | 61.37% |
| ablation_training | completed | mesh | baseline-lr0.3x-bs32 | 28,810 | 61.58% | 60.84% ± 0.00% | 57.25% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 34.50% | 16.47% | 34.24% | 16.30% | – | – | – |
| ablation_training | ablation_training | 33.97% | 10.00% | 33.76% | 10.00% | -0.53 | -0.53 | – |
| ablation_training | ablation_training | 33.38% | 15.17% | 33.36% | 14.70% | -0.59 | -1.12 | – |
| ablation_training | ablation_training | 10.09% | 10.00% | 10.08% | 10.00% | -23.29 | -24.40 | – |
| ablation_training | ablation_training | 53.75% | 53.75% | 54.01% | 54.01% | +43.66 | +19.25 | – |
| ablation_training | ablation_training | 28.62% | 13.23% | 28.80% | 13.11% | -25.12 | -5.87 | – |
| ablation_training | ablation_training | 31.45% | 10.45% | 31.57% | 10.52% | +2.82 | -3.05 | – |
| ablation_training | ablation_training | 56.07% | 56.07% | 56.14% | 56.14% | +24.62 | +21.57 | – |
| ablation_training | ablation_training | 37.98% | 12.05% | 37.97% | 12.11% | -18.09 | +3.48 | – |
| ablation_training | ablation_training | 61.58% | 61.58% | 60.84% | 60.84% | +23.60 | +27.09 | – |

Agent decisions:

1. ablation_training chosen by policy_hyperband: Hyperband trial 1/9 (rung 0, 2 rounds): topology=chain, aggregation=fedavg, sync_mode=sync, lr_factor=1.0, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 2/9 (rung 0, 2 rounds): topology=directed_ring, aggregation=fedavg, sync_mode=semi_sync, lr_factor=0.3, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 3/9 (rung 0, 2 rounds): topology=mesh, aggregation=fedavg, sync_mode=async, lr_factor=3.0, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 4/9 (rung 0, 2 rounds): topology=mesh, aggregation=fedavg, sync_mode=semi_sync, lr_factor=0.3, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 5/9 (rung 0, 2 rounds): topology=star, aggregation=metropolis, sync_mode=semi_sync, lr_factor=0.3, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 6/9 (rung 0, 2 rounds): topology=directed_ring, aggregation=trimmed_mean, sync_mode=async, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 7/9 (rung 1, 4 rounds): topology=mesh, aggregation=fedavg, sync_mode=semi_sync, lr_factor=0.3, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 8/9 (rung 1, 4 rounds): topology=chain, aggregation=fedavg, sync_mode=sync, lr_factor=1.0, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 9/9 (rung 2, 10 rounds): topology=mesh, aggregation=fedavg, sync_mode=semi_sync, lr_factor=0.3, batch_size=32.
1. finish_workflow chosen by policy_hyperband: 9 of 9 configurations trained (hyperband).

Model left on every worker: ablation_training (worker1), global val 61.58%, test 60.84%, installed.

### Seed 17 (run `a4b4639e-b6f8-4a20-bb68-b31290fbc04e`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 42.96% | 42.88% ± 8.82% | 74.99% |
| ablation_training | completed | directed_ring | baseline-lr0.3x-bs64 | 28,810 | 32.50% | 32.55% ± 11.45% | 57.03% |
| ablation_training | completed | chain | baseline-lr3x-bs64 | 28,810 | 24.98% | 24.98% ± 10.73% | 37.39% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs32 | 28,810 | 30.60% | 30.39% ± 5.68% | 49.17% |
| ablation_training | completed | chain | baseline-lr1x-bs32 | 28,810 | 32.82% | 32.54% ± 10.26% | 51.75% |
| ablation_training | completed | chain | baseline-lr1x-bs32 | 28,810 | 36.66% | 36.63% ± 6.40% | 62.49% |
| ablation_training | completed | bidirectional_ring | baseline-lr0.3x-bs32 | 28,810 | 36.31% | 36.02% ± 7.08% | 61.29% |
| ablation_training | completed | chain | baseline-lr1x-bs32 | 28,810 | 41.99% | 41.86% ± 9.65% | 82.05% |
| ablation_training | completed | bidirectional_ring | baseline-lr0.3x-bs32 | 28,810 | 40.43% | 40.32% ± 7.42% | 72.43% |
| ablation_training | completed | chain | baseline-lr1x-bs32 | 28,810 | 41.86% | 41.65% ± 11.06% | 82.05% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 42.96% | 33.02% | 42.88% | 33.09% | – | – | – |
| ablation_training | ablation_training | 32.50% | 11.53% | 32.55% | 11.76% | -10.45 | -10.45 | – |
| ablation_training | ablation_training | 24.98% | 10.02% | 24.98% | 10.02% | -7.52 | -17.98 | – |
| ablation_training | ablation_training | 30.60% | 21.07% | 30.39% | 20.88% | +5.62 | -12.36 | – |
| ablation_training | ablation_training | 32.82% | 16.48% | 32.54% | 16.24% | +2.22 | -10.14 | – |
| ablation_training | ablation_training | 36.66% | 29.72% | 36.63% | 29.37% | +3.84 | -6.30 | – |
| ablation_training | ablation_training | 36.31% | 29.33% | 36.02% | 29.25% | -0.35 | -6.65 | – |
| ablation_training | ablation_training | 41.99% | 29.08% | 41.86% | 29.10% | +5.68 | -0.97 | – |
| ablation_training | ablation_training | 40.43% | 31.42% | 40.32% | 31.82% | -1.56 | -2.53 | – |
| ablation_training | ablation_training | 41.86% | 29.43% | 41.65% | 29.49% | +1.43 | -1.10 | – |

Agent decisions:

1. ablation_training chosen by policy_hyperband: Hyperband trial 1/9 (rung 0, 2 rounds): topology=directed_ring, aggregation=fedavg, sync_mode=async, lr_factor=0.3, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 2/9 (rung 0, 2 rounds): topology=chain, aggregation=trimmed_mean, sync_mode=semi_sync, lr_factor=3.0, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 3/9 (rung 0, 2 rounds): topology=directed_ring, aggregation=metropolis, sync_mode=async, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 4/9 (rung 0, 2 rounds): topology=chain, aggregation=metropolis, sync_mode=sync, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 5/9 (rung 0, 2 rounds): topology=chain, aggregation=trimmed_mean, sync_mode=semi_sync, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 6/9 (rung 0, 2 rounds): topology=bidirectional_ring, aggregation=uniform, sync_mode=sync, lr_factor=0.3, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 7/9 (rung 1, 4 rounds): topology=chain, aggregation=trimmed_mean, sync_mode=semi_sync, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 8/9 (rung 1, 4 rounds): topology=bidirectional_ring, aggregation=uniform, sync_mode=sync, lr_factor=0.3, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 9/9 (rung 2, 10 rounds): topology=chain, aggregation=trimmed_mean, sync_mode=semi_sync, lr_factor=1.0, batch_size=32.
1. finish_workflow chosen by policy_hyperband: 9 of 9 configurations trained (hyperband).

Model left on every worker: Baseline (worker8), global val 59.17%, test 58.74%, installed.

### Seed 42 (run `f6f2f657-6ee2-442b-98ff-24e93b4d6f51`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 43.18% | 42.95% ± 10.40% | 44.27% |
| ablation_training | completed | bidirectional_ring | baseline-lr0.3x-bs32 | 28,810 | 38.35% | 38.16% ± 7.13% | 57.59% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 28,810 | 49.12% | 49.99% ± 0.00% | 40.89% |
| ablation_training | completed | star | baseline-lr0.3x-bs64 | 28,810 | 33.52% | 33.47% ± 12.08% | 65.72% |
| ablation_training | completed | chain | baseline-lr3x-bs64 | 28,810 | 21.17% | 21.12% ± 8.72% | 22.68% |
| ablation_training | completed | star | baseline-lr0.3x-bs32 | 28,810 | 45.37% | 45.18% ± 4.38% | 56.04% |
| ablation_training | completed | chain | baseline-lr1x-bs64 | 28,810 | 31.60% | 31.33% ± 12.70% | 53.07% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 28,810 | 54.70% | 54.18% ± 0.00% | 51.08% |
| ablation_training | completed | star | baseline-lr0.3x-bs32 | 28,810 | 48.56% | 48.44% ± 6.71% | 59.87% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 28,810 | 64.50% | 64.77% ± 0.00% | 66.83% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 43.18% | 25.08% | 42.95% | 25.05% | – | – | – |
| ablation_training | ablation_training | 38.35% | 23.93% | 38.16% | 23.73% | -4.84 | -4.84 | – |
| ablation_training | ablation_training | 49.12% | 49.12% | 49.99% | 49.99% | +10.77 | +5.94 | – |
| ablation_training | ablation_training | 33.52% | 12.80% | 33.47% | 12.56% | -15.60 | -9.66 | – |
| ablation_training | ablation_training | 21.17% | 10.00% | 21.12% | 10.00% | -12.35 | -22.01 | – |
| ablation_training | ablation_training | 45.37% | 37.73% | 45.18% | 37.67% | +24.20 | +2.19 | – |
| ablation_training | ablation_training | 31.60% | 10.00% | 31.33% | 10.00% | -13.77 | -11.58 | – |
| ablation_training | ablation_training | 54.70% | 54.70% | 54.18% | 54.18% | +23.10 | +11.52 | – |
| ablation_training | ablation_training | 48.56% | 35.22% | 48.44% | 34.81% | -6.14 | +5.38 | – |
| ablation_training | ablation_training | 64.50% | 64.50% | 64.77% | 64.77% | +15.94 | +21.32 | – |

Agent decisions:

1. ablation_training chosen by policy_hyperband: Hyperband trial 1/9 (rung 0, 2 rounds): topology=bidirectional_ring, aggregation=fedavg, sync_mode=semi_sync, lr_factor=0.3, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 2/9 (rung 0, 2 rounds): topology=mesh, aggregation=metropolis, sync_mode=semi_sync, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 3/9 (rung 0, 2 rounds): topology=star, aggregation=fedavg, sync_mode=async, lr_factor=0.3, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 4/9 (rung 0, 2 rounds): topology=chain, aggregation=metropolis, sync_mode=async, lr_factor=3.0, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 5/9 (rung 0, 2 rounds): topology=star, aggregation=uniform, sync_mode=semi_sync, lr_factor=0.3, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 6/9 (rung 0, 2 rounds): topology=chain, aggregation=metropolis, sync_mode=sync, lr_factor=1.0, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 7/9 (rung 1, 4 rounds): topology=mesh, aggregation=metropolis, sync_mode=semi_sync, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 8/9 (rung 1, 4 rounds): topology=star, aggregation=uniform, sync_mode=semi_sync, lr_factor=0.3, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 9/9 (rung 2, 10 rounds): topology=mesh, aggregation=metropolis, sync_mode=semi_sync, lr_factor=1.0, batch_size=32.
1. finish_workflow chosen by policy_hyperband: 9 of 9 configurations trained (hyperband).

Model left on every worker: ablation_training (worker1), global val 64.50%, test 64.77%, installed.
