# Agentic end-to-end supervisor runs: MNIST, 3 seeds

Generated 2026-12-25 13:39 UTC by `scripts/paper_campaign.py`.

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
| dataset_split | dirichlet_a01 |
| rounds | 5 |
| local_epochs | 3 |
| measure_each_step | True |
| decision_policy | hyperband |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 53.74% ± 5.73 |
| Best model test accuracy | 53.74% ± 5.74 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 63.44% ± 5.96 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 59.15% | Baseline | directed_ring | 32,794 | 59.15% ± 8.68% | n/a | 0 / 0 / 0 | 0.40 h |
| 17 | completed | 45.81% | ablation_training | directed_ring | 32,794 | 45.80% ± 8.42% | n/a | 0 / 0 / 0 | 0.50 h |
| 42 | completed | 56.27% | Baseline | directed_ring | 32,794 | 56.27% ± 6.35% | n/a | 0 / 0 / 0 | 0.64 h |

### Seed 2026 (run `7f8d838f-0457-4045-afdb-91f85817b680`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 58.69% | 59.15% ± 8.68% | 72.00% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 32,794 | 32.40% | 33.08% ± 5.36% | 46.28% |
| ablation_training | completed | star | baseline-lr3x-bs64 | 32,794 | 40.97% | 41.46% ± 11.56% | 82.90% |
| ablation_training | completed | chain | baseline-lr3x-bs64 | 32,794 | 26.68% | 27.23% ± 8.67% | 54.01% |
| ablation_training | completed | star | baseline-lr3x-bs32 | 32,794 | 38.23% | 38.57% ± 10.58% | 79.75% |
| ablation_training | completed | mesh | baseline-lr3x-bs64 | 32,794 | 21.15% | 21.36% ± 9.57% | 35.88% |
| ablation_training | completed | chain | baseline-lr3x-bs32 | 32,794 | 31.20% | 31.68% ± 7.79% | 30.84% |
| ablation_training | completed | star | baseline-lr3x-bs64 | 32,794 | 44.72% | 45.08% ± 14.26% | 86.12% |
| ablation_training | completed | star | baseline-lr3x-bs32 | 32,794 | 42.37% | 42.39% ± 9.61% | 51.04% |
| ablation_training | completed | star | baseline-lr3x-bs64 | 32,794 | 47.30% | 47.58% ± 11.84% | 91.17% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 58.69% | 44.64% | 59.15% | 45.21% | – | – | – |
| ablation_training | ablation_training | 32.40% | 20.77% | 33.08% | 21.27% | -26.29 | -26.29 | – |
| ablation_training | ablation_training | 40.97% | 19.77% | 41.46% | 19.87% | +8.57 | -17.72 | – |
| ablation_training | ablation_training | 26.68% | 16.09% | 27.23% | 16.32% | -14.30 | -32.01 | – |
| ablation_training | ablation_training | 38.23% | 13.27% | 38.57% | 13.24% | +11.55 | -20.46 | – |
| ablation_training | ablation_training | 21.15% | 11.60% | 21.36% | 11.58% | -17.08 | -37.54 | – |
| ablation_training | ablation_training | 31.20% | 21.79% | 31.68% | 21.53% | +10.05 | -27.49 | – |
| ablation_training | ablation_training | 44.72% | 15.49% | 45.08% | 15.91% | +13.52 | -13.97 | – |
| ablation_training | ablation_training | 42.37% | 21.67% | 42.39% | 21.33% | -2.34 | -16.32 | – |
| ablation_training | ablation_training | 47.30% | 31.69% | 47.58% | 32.31% | +4.93 | -11.38 | – |

Agent decisions:

1. ablation_training chosen by policy_hyperband: Hyperband trial 1/9 (rung 0, 1 rounds): topology=mesh, aggregation=uniform, sync_mode=async, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 2/9 (rung 0, 1 rounds): topology=star, aggregation=metropolis, sync_mode=async, lr_factor=3.0, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 3/9 (rung 0, 1 rounds): topology=chain, aggregation=metropolis, sync_mode=async, lr_factor=3.0, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 4/9 (rung 0, 1 rounds): topology=star, aggregation=fedavg, sync_mode=async, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 5/9 (rung 0, 1 rounds): topology=mesh, aggregation=metropolis, sync_mode=async, lr_factor=3.0, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 6/9 (rung 0, 1 rounds): topology=chain, aggregation=uniform, sync_mode=sync, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 7/9 (rung 1, 2 rounds): topology=star, aggregation=metropolis, sync_mode=async, lr_factor=3.0, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 8/9 (rung 1, 2 rounds): topology=star, aggregation=fedavg, sync_mode=async, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 9/9 (rung 2, 5 rounds): topology=star, aggregation=metropolis, sync_mode=async, lr_factor=3.0, batch_size=64.
1. finish_workflow chosen by policy_hyperband: 9 of 9 configurations trained (hyperband).

Model left on every worker: Baseline (worker2), global val 72.00%, test 71.87%, installed.

### Seed 17 (run `309903ca-80d3-4af5-bfc5-91621afa3841`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 45.55% | 45.81% ± 8.00% | 64.94% |
| ablation_training | completed | bidirectional_ring | baseline-lr3x-bs64 | 32,794 | 23.79% | 24.00% ± 9.19% | 54.76% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs64 | 32,794 | 25.16% | 25.14% ± 5.45% | 38.28% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 32,794 | 29.25% | 29.51% ± 6.16% | 63.72% |
| ablation_training | completed | chain | baseline-lr0.3x-bs64 | 32,794 | 21.33% | 21.25% ± 8.92% | 63.08% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs64 | 32,794 | 25.60% | 25.69% ± 6.86% | 40.35% |
| ablation_training | completed | mesh | baseline-lr3x-bs32 | 32,794 | 13.09% | 12.98% ± 0.00% | 13.16% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 32,794 | 30.49% | 31.04% ± 2.56% | 40.66% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs64 | 32,794 | 36.89% | 36.96% ± 5.87% | 61.55% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs64 | 32,794 | 45.72% | 45.80% ± 8.42% | 65.11% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 45.55% | 33.57% | 45.81% | 34.12% | – | – | – |
| ablation_training | ablation_training | 23.79% | 11.24% | 24.00% | 11.35% | -21.76 | -21.76 | – |
| ablation_training | ablation_training | 25.16% | 18.95% | 25.14% | 19.12% | +1.36 | -20.39 | – |
| ablation_training | ablation_training | 29.25% | 19.12% | 29.51% | 19.71% | +4.10 | -16.29 | – |
| ablation_training | ablation_training | 21.33% | 9.87% | 21.25% | 9.58% | -7.92 | -24.22 | – |
| ablation_training | ablation_training | 25.60% | 17.84% | 25.69% | 17.43% | +4.27 | -19.94 | – |
| ablation_training | ablation_training | 13.09% | 13.09% | 12.98% | 12.98% | -12.52 | -32.46 | – |
| ablation_training | ablation_training | 30.49% | 27.49% | 31.04% | 27.97% | +17.40 | -15.06 | – |
| ablation_training | ablation_training | 36.89% | 28.80% | 36.96% | 29.64% | +6.41 | -8.66 | – |
| ablation_training | ablation_training | 45.72% | 35.22% | 45.80% | 34.73% | +8.83 | +0.17 | – |

Agent decisions:

1. ablation_training chosen by policy_hyperband: Hyperband trial 1/9 (rung 0, 1 rounds): topology=bidirectional_ring, aggregation=fedavg, sync_mode=async, lr_factor=3.0, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 2/9 (rung 0, 1 rounds): topology=directed_ring, aggregation=metropolis, sync_mode=semi_sync, lr_factor=1.0, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 3/9 (rung 0, 1 rounds): topology=mesh, aggregation=metropolis, sync_mode=async, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 4/9 (rung 0, 1 rounds): topology=chain, aggregation=metropolis, sync_mode=async, lr_factor=0.3, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 5/9 (rung 0, 1 rounds): topology=directed_ring, aggregation=fedavg, sync_mode=semi_sync, lr_factor=1.0, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 6/9 (rung 0, 1 rounds): topology=mesh, aggregation=metropolis, sync_mode=sync, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 7/9 (rung 1, 2 rounds): topology=mesh, aggregation=metropolis, sync_mode=async, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 8/9 (rung 1, 2 rounds): topology=directed_ring, aggregation=fedavg, sync_mode=semi_sync, lr_factor=1.0, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 9/9 (rung 2, 5 rounds): topology=directed_ring, aggregation=fedavg, sync_mode=semi_sync, lr_factor=1.0, batch_size=64.
1. finish_workflow chosen by policy_hyperband: 9 of 9 configurations trained (hyperband).

Model left on every worker: ablation_training (worker3), global val 59.09%, test 59.15%, installed.

### Seed 42 (run `f4050fef-789e-4f15-ba15-3fedda719048`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 56.22% | 56.27% ± 6.35% | 78.30% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs32 | 32,794 | 42.67% | 42.96% ± 14.26% | 58.03% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 32,794 | 19.27% | 19.54% ± 0.00% | 13.14% |
| ablation_training | completed | bidirectional_ring | baseline-lr3x-bs32 | 32,794 | 31.56% | 31.66% ± 13.68% | 75.38% |
| ablation_training | completed | chain | baseline-lr3x-bs64 | 32,794 | 23.39% | 23.76% ± 9.79% | 62.63% |
| ablation_training | completed | chain | baseline-lr3x-bs32 | 32,794 | 25.45% | 25.62% ± 12.68% | 64.07% |
| ablation_training | completed | bidirectional_ring | baseline-lr3x-bs64 | 32,794 | 25.27% | 25.73% ± 13.07% | 64.03% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs32 | 32,794 | 50.03% | 50.56% ± 10.65% | 70.52% |
| ablation_training | completed | bidirectional_ring | baseline-lr3x-bs32 | 32,794 | 29.76% | 29.90% ± 15.43% | 49.47% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs32 | 32,794 | 55.93% | 56.09% ± 6.12% | 79.08% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 56.22% | 39.41% | 56.27% | 39.64% | – | – | – |
| ablation_training | ablation_training | 42.67% | 11.57% | 42.96% | 11.55% | -13.55 | -13.55 | – |
| ablation_training | ablation_training | 19.27% | 19.27% | 19.54% | 19.54% | -23.40 | -36.95 | – |
| ablation_training | ablation_training | 31.56% | 9.92% | 31.66% | 10.09% | +12.29 | -24.66 | – |
| ablation_training | ablation_training | 23.39% | 9.92% | 23.76% | 10.09% | -8.17 | -32.83 | – |
| ablation_training | ablation_training | 25.45% | 9.92% | 25.62% | 10.09% | +2.07 | -30.77 | – |
| ablation_training | ablation_training | 25.27% | 9.92% | 25.73% | 10.09% | -0.18 | -30.95 | – |
| ablation_training | ablation_training | 50.03% | 23.44% | 50.56% | 24.21% | +24.76 | -6.19 | – |
| ablation_training | ablation_training | 29.76% | 11.24% | 29.90% | 11.35% | -20.27 | -26.46 | – |
| ablation_training | ablation_training | 55.93% | 40.37% | 56.09% | 40.26% | +26.17 | -0.29 | – |

Agent decisions:

1. ablation_training chosen by policy_hyperband: Hyperband trial 1/9 (rung 0, 1 rounds): topology=directed_ring, aggregation=trimmed_mean, sync_mode=sync, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 2/9 (rung 0, 1 rounds): topology=mesh, aggregation=fedavg, sync_mode=sync, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 3/9 (rung 0, 1 rounds): topology=bidirectional_ring, aggregation=fedavg, sync_mode=async, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 4/9 (rung 0, 1 rounds): topology=chain, aggregation=trimmed_mean, sync_mode=async, lr_factor=3.0, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 5/9 (rung 0, 1 rounds): topology=chain, aggregation=metropolis, sync_mode=async, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 6/9 (rung 0, 1 rounds): topology=bidirectional_ring, aggregation=fedavg, sync_mode=async, lr_factor=3.0, batch_size=64.
1. ablation_training chosen by policy_hyperband: Hyperband trial 7/9 (rung 1, 2 rounds): topology=directed_ring, aggregation=trimmed_mean, sync_mode=sync, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 8/9 (rung 1, 2 rounds): topology=bidirectional_ring, aggregation=fedavg, sync_mode=async, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_hyperband: Hyperband trial 9/9 (rung 2, 5 rounds): topology=directed_ring, aggregation=trimmed_mean, sync_mode=sync, lr_factor=1.0, batch_size=32.
1. finish_workflow chosen by policy_hyperband: 9 of 9 configurations trained (hyperband).

Model left on every worker: Baseline (worker8), global val 59.78%, test 59.31%, installed.
