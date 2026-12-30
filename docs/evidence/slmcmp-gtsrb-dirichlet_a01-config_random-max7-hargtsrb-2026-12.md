# Agentic end-to-end supervisor runs: GTSRB, 3 seeds

Generated 2026-12-30 01:58 UTC by `scripts/paper_campaign.py`.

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
| decision_policy | config_random |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 46.44% ± 3.17 |
| Best model test accuracy | 47.33% ± 3.86 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 57.67% ± 4.82 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 48.30% | ablation_training | chain | 33,643 | 50.94% ± 9.00% | n/a | 0 / 0 / 0 | 0.45 h |
| 17 | completed | 49.06% | Baseline | directed_ring | 33,643 | 49.06% ± 2.87% | n/a | 0 / 0 / 0 | 0.48 h |
| 42 | completed | 41.98% | Baseline | directed_ring | 33,643 | 41.98% ± 6.61% | n/a | 0 / 0 / 0 | 0.44 h |

### Seed 2026 (run `3feebbf9-5a19-4b2d-bbe7-80cbe88cc9b5`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 33,643 | 51.13% | 48.30% ± 8.79% | 56.86% |
| ablation_training | completed | chain | baseline-lr3x-bs32 | 33,643 | 43.20% | 40.21% ± 10.11% | 87.84% |
| ablation_training | completed | chain | baseline-lr1x-bs32 | 33,643 | 54.39% | 50.94% ± 9.00% | 75.96% |
| ablation_training | completed | chain | baseline-lr1x-bs32 | 33,643 | 39.66% | 37.51% ± 7.79% | 72.21% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 51.13% | 31.29% | 48.30% | 29.34% | – | – | – |
| ablation_training | ablation_training | 43.20% | 30.25% | 40.21% | 26.52% | -7.93 | -7.93 | – |
| ablation_training | ablation_training | 54.39% | 38.23% | 50.94% | 34.92% | +11.18 | +3.25 | – |
| ablation_training | ablation_training | 39.66% | 27.31% | 37.51% | 25.48% | -14.73 | -11.48 | – |

Agent decisions:

1. ablation_training chosen by policy_config_random: Random configuration trial 1/3: topology=chain, aggregation=trimmed_mean, sync_mode=sync, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_config_random: Random configuration trial 2/3: topology=chain, aggregation=uniform, sync_mode=sync, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_config_random: Random configuration trial 3/3: topology=chain, aggregation=uniform, sync_mode=async, lr_factor=1.0, batch_size=32.
1. finish_workflow chosen by policy_config_random: 3 of 3 configurations trained (config_random).

Model left on every worker: ablation_training (worker7), global val 68.27%, test 64.45%, installed.

### Seed 17 (run `d083b44e-50e0-4245-ace1-d66cb65e8c1e`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 33,643 | 50.91% | 49.06% ± 2.87% | 66.60% |
| ablation_training | completed | bidirectional_ring | baseline-lr3x-bs32 | 33,643 | 48.95% | 46.87% ± 4.25% | 74.65% |
| ablation_training | completed | star | baseline-lr1x-bs32 | 33,643 | 40.75% | 38.17% ± 7.13% | 89.66% |
| ablation_training | completed | chain | baseline-lr1x-bs32 | 33,643 | 46.42% | 43.35% ± 5.97% | 78.67% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 50.91% | 47.36% | 49.06% | 44.93% | – | – | – |
| ablation_training | ablation_training | 48.95% | 42.82% | 46.87% | 41.28% | -1.96 | -1.96 | – |
| ablation_training | ablation_training | 40.75% | 30.68% | 38.17% | 27.51% | -8.20 | -10.16 | – |
| ablation_training | ablation_training | 46.42% | 34.69% | 43.35% | 32.19% | +5.67 | -4.50 | – |

Agent decisions:

1. ablation_training chosen by policy_config_random: Random configuration trial 1/3: topology=bidirectional_ring, aggregation=uniform, sync_mode=semi_sync, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_config_random: Random configuration trial 2/3: topology=star, aggregation=metropolis, sync_mode=sync, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_config_random: Random configuration trial 3/3: topology=chain, aggregation=metropolis, sync_mode=semi_sync, lr_factor=1.0, batch_size=32.
1. finish_workflow chosen by policy_config_random: 3 of 3 configurations trained (config_random).

Model left on every worker: Baseline (worker5), global val 56.47%, test 53.71%, installed.

### Seed 42 (run `7e7aebe0-942b-4095-9b6c-ba9dcfbfa485`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 33,643 | 43.84% | 41.98% ± 6.61% | 61.77% |
| ablation_training | completed | chain | baseline-lr3x-bs32 | 33,643 | 41.34% | 39.33% ± 7.01% | 75.95% |
| ablation_training | completed | directed_ring | baseline-lr0.3x-bs32 | 33,643 | 34.32% | 32.43% ± 5.56% | 62.87% |
| ablation_training | completed | star | baseline-lr1x-bs32 | 33,643 | 40.43% | 37.95% ± 4.03% | 72.91% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 43.84% | 34.81% | 41.98% | 32.54% | – | – | – |
| ablation_training | ablation_training | 41.34% | 27.77% | 39.33% | 25.51% | -2.50 | -2.50 | – |
| ablation_training | ablation_training | 34.32% | 24.53% | 32.43% | 22.82% | -7.02 | -9.52 | – |
| ablation_training | ablation_training | 40.43% | 33.72% | 37.95% | 31.57% | +6.11 | -3.41 | – |

Agent decisions:

1. ablation_training chosen by policy_config_random: Random configuration trial 1/3: topology=chain, aggregation=metropolis, sync_mode=sync, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_config_random: Random configuration trial 2/3: topology=directed_ring, aggregation=fedavg, sync_mode=async, lr_factor=0.3, batch_size=32.
1. ablation_training chosen by policy_config_random: Random configuration trial 3/3: topology=star, aggregation=trimmed_mean, sync_mode=sync, lr_factor=1.0, batch_size=32.
1. finish_workflow chosen by policy_config_random: 3 of 3 configurations trained (config_random).

Model left on every worker: Baseline (worker6), global val 56.57%, test 54.84%, installed.
