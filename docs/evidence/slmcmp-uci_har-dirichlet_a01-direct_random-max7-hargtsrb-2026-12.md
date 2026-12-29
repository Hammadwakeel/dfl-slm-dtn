# Agentic end-to-end supervisor runs: UCI_HAR, 3 seeds

Generated 2026-12-28 23:57 UTC by `scripts/paper_campaign.py`.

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
| decision_policy | direct_random |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 55.85% ± 4.58 |
| Best model test accuracy | 60.81% ± 3.18 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 78.42% ± 4.59 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 59.11% | ablation_training | bidirectional_ring | 28,294 | 65.19% ± 13.13% | n/a | 0 / 0 / 0 | 0.11 h |
| 17 | completed | 49.37% | ablation_training | exponential | 129,510 | 57.72% ± 10.71% | n/a | 0 / 0 / 0 | 0.12 h |
| 42 | completed | 59.07% | ablation_training | directed_ring | 28,294 | 59.52% ± 10.64% | n/a | 0 / 0 / 0 | 0.11 h |

### Seed 2026 (run `3a2facfd-bcfc-4a9d-b3b0-3b575e695c73`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,294 | 60.22% | 59.11% ± 18.84% | 78.83% |
| ablation_training | completed | directed_ring | baseline-lr3x-bs32 | 28,294 | 59.12% | 57.36% ± 12.40% | 69.38% |
| ablation_training | completed | bidirectional_ring | baseline-lr1x-bs32 | 28,294 | 66.80% | 65.19% ± 13.13% | 98.51% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 60.22% | 30.71% | 59.11% | 31.56% | – | – | – |
| ablation_training | ablation_training | 59.12% | 37.50% | 57.36% | 37.26% | -1.10 | -1.10 | – |
| ablation_training | ablation_training | 66.80% | 49.32% | 65.19% | 47.30% | +7.68 | +6.57 | – |

Agent decisions:

1. ablation_training chosen by policy_direct_random: Random configuration 1/2: model=small, topology=directed_ring, aggregation=uniform, sync_mode=sync, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_direct_random: Random configuration 2/2: model=small, topology=bidirectional_ring, aggregation=metropolis, sync_mode=async, lr_factor=1.0, batch_size=32.
1. finish_workflow chosen by policy_direct_random: 2 of 2 configurations trained (direct_random).

Model left on every worker: ablation_training (worker2), global val 90.08%, test 84.90%, installed.

### Seed 17 (run `fad30175-f752-468f-bf6d-168b6304ca66`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,294 | 50.87% | 49.37% ± 14.25% | 81.82% |
| ablation_training | completed | exponential | large-cnn3-lr3x-bs32 | 129,510 | 61.18% | 57.72% ± 10.71% | 75.56% |
| ablation_training | completed | bidirectional_ring | large-cnn3-lr3x-bs32 | 129,510 | 40.35% | 38.63% ± 10.09% | 80.49% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 50.87% | 34.24% | 49.37% | 33.53% | – | – | – |
| ablation_training | ablation_training | 61.18% | 40.76% | 57.72% | 40.89% | +10.31 | +10.31 | – |
| ablation_training | ablation_training | 40.35% | 23.23% | 38.63% | 20.67% | -20.82 | -10.51 | – |

Agent decisions:

1. ablation_training chosen by policy_direct_random: Random configuration 1/2: model=large, topology=exponential, aggregation=uniform, sync_mode=sync, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_direct_random: Random configuration 2/2: model=large, topology=bidirectional_ring, aggregation=trimmed_mean, sync_mode=sync, lr_factor=3.0, batch_size=32.
1. finish_workflow chosen by policy_direct_random: 2 of 2 configurations trained (direct_random).

Model left on every worker: ablation_training (worker2), global val 81.66%, test 74.96%, installed.

### Seed 42 (run `e191b78a-bc1b-47b6-90fc-4a24a5c141a0`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,294 | 60.36% | 59.07% ± 9.74% | 85.40% |
| ablation_training | completed | directed_ring | baseline-lr0.3x-bs32 | 28,294 | 61.46% | 59.52% ± 10.64% | 83.81% |
| ablation_training | completed | exponential | baseline-lr3x-bs32 | 28,294 | 54.72% | 54.59% ± 6.00% | 82.02% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 60.36% | 42.80% | 59.07% | 38.51% | – | – | – |
| ablation_training | ablation_training | 61.46% | 41.71% | 59.52% | 43.37% | +1.10 | +1.10 | – |
| ablation_training | ablation_training | 54.72% | 44.57% | 54.59% | 44.86% | -6.74 | -5.64 | – |

Agent decisions:

1. ablation_training chosen by policy_direct_random: Random configuration 1/2: model=small, topology=directed_ring, aggregation=metropolis, sync_mode=async, lr_factor=0.3, batch_size=32.
1. ablation_training chosen by policy_direct_random: Random configuration 2/2: model=small, topology=exponential, aggregation=metropolis, sync_mode=async, lr_factor=3.0, batch_size=32.
1. finish_workflow chosen by policy_direct_random: 2 of 2 configurations trained (direct_random).

Model left on every worker: ablation_training (worker6), global val 79.08%, test 75.40%, installed.
