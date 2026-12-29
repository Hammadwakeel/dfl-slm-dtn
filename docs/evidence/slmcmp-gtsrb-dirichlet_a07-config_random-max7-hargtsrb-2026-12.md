# Agentic end-to-end supervisor runs: GTSRB, 3 seeds

Generated 2026-12-29 19:44 UTC by `scripts/paper_campaign.py`.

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
| dataset_split | dirichlet_a07 |
| rounds | 15 |
| local_epochs | 5 |
| measure_each_step | True |
| decision_policy | config_random |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 85.98% ± 0.28 |
| Best model test accuracy | 88.11% ± 2.86 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 90.39% ± 1.35 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 85.83% | Baseline | directed_ring | 33,643 | 85.83% ± 2.47% | n/a | 0 / 0 / 0 | 0.40 h |
| 17 | completed | 85.74% | ablation_training | mesh | 33,643 | 92.14% ± 0.10% | n/a | 0 / 0 / 0 | 0.36 h |
| 42 | completed | 86.37% | Baseline | directed_ring | 33,643 | 86.37% ± 1.63% | n/a | 0 / 0 / 0 | 0.36 h |

### Seed 2026 (run `43ca33c5-3c9c-40a5-94ef-644bb86674b1`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 33,643 | 90.56% | 85.83% ± 2.47% | 93.16% |
| ablation_training | completed | mesh | baseline-lr0.3x-bs32 | 33,643 | 89.07% | 81.02% ± 3.70% | 89.85% |
| ablation_training | completed | chain | baseline-lr3x-bs32 | 33,643 | 90.01% | 84.37% ± 2.76% | 94.36% |
| ablation_training | completed | star | baseline-lr0.3x-bs32 | 33,643 | 83.14% | 76.26% ± 2.91% | 89.71% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 90.56% | 85.51% | 85.83% | 81.76% | – | – | – |
| ablation_training | ablation_training | 89.07% | 77.40% | 81.02% | 71.63% | -1.49 | -1.49 | – |
| ablation_training | ablation_training | 90.01% | 84.52% | 84.37% | 80.42% | +0.94 | -0.55 | – |
| ablation_training | ablation_training | 83.14% | 78.86% | 76.26% | 72.75% | -6.87 | -7.42 | – |

Agent decisions:

1. ablation_training chosen by policy_config_random: Random configuration trial 1/3: topology=mesh, aggregation=trimmed_mean, sync_mode=async, lr_factor=0.3, batch_size=32.
1. ablation_training chosen by policy_config_random: Random configuration trial 2/3: topology=chain, aggregation=fedavg, sync_mode=semi_sync, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_config_random: Random configuration trial 3/3: topology=star, aggregation=fedavg, sync_mode=async, lr_factor=0.3, batch_size=32.
1. finish_workflow chosen by policy_config_random: 3 of 3 configurations trained (config_random).

Model left on every worker: Baseline (worker2), global val 94.26%, test 89.24%, installed.

### Seed 17 (run `c324ffe0-cb91-4727-9190-48b28b05c262`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 33,643 | 90.28% | 85.74% ± 3.31% | 93.21% |
| ablation_training | completed | mesh | baseline-lr3x-bs32 | 33,643 | 97.48% | 92.14% ± 0.10% | 97.16% |
| ablation_training | completed | star | baseline-lr1x-bs32 | 33,643 | 92.17% | 87.02% ± 2.33% | 94.01% |
| ablation_training | completed | chain | baseline-lr3x-bs32 | 33,643 | 86.11% | 80.56% ± 4.71% | 92.60% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 90.28% | 83.83% | 85.74% | 79.89% | – | – | – |
| ablation_training | ablation_training | 97.48% | 97.19% | 92.14% | 91.98% | +7.20 | +7.20 | – |
| ablation_training | ablation_training | 92.17% | 88.85% | 87.02% | 83.73% | -5.31 | +1.89 | – |
| ablation_training | ablation_training | 86.11% | 75.16% | 80.56% | 70.77% | -6.06 | -4.17 | – |

Agent decisions:

1. ablation_training chosen by policy_config_random: Random configuration trial 1/3: topology=mesh, aggregation=metropolis, sync_mode=async, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_config_random: Random configuration trial 2/3: topology=star, aggregation=trimmed_mean, sync_mode=sync, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_config_random: Random configuration trial 3/3: topology=chain, aggregation=metropolis, sync_mode=sync, lr_factor=3.0, batch_size=32.
1. finish_workflow chosen by policy_config_random: 3 of 3 configurations trained (config_random).

Model left on every worker: ablation_training (worker4), global val 97.78%, test 92.29%, installed.

### Seed 42 (run `8a304bfa-e2ba-42ad-8653-7bb6d9daa566`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 33,643 | 91.13% | 86.37% ± 1.63% | 95.20% |
| ablation_training | completed | directed_ring | baseline-lr3x-bs32 | 33,643 | 86.70% | 81.61% ± 3.02% | 93.57% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs32 | 33,643 | 87.79% | 82.63% ± 5.40% | 93.75% |
| ablation_training | completed | star | baseline-lr1x-bs32 | 33,643 | 79.07% | 74.14% ± 4.75% | 92.30% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 91.13% | 88.85% | 86.37% | 84.52% | – | – | – |
| ablation_training | ablation_training | 86.70% | 80.34% | 81.61% | 75.58% | -4.43 | -4.43 | – |
| ablation_training | ablation_training | 87.79% | 75.49% | 82.63% | 70.40% | +1.09 | -3.34 | – |
| ablation_training | ablation_training | 79.07% | 67.99% | 74.14% | 62.95% | -8.71 | -12.05 | – |

Agent decisions:

1. ablation_training chosen by policy_config_random: Random configuration trial 1/3: topology=directed_ring, aggregation=uniform, sync_mode=async, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_config_random: Random configuration trial 2/3: topology=directed_ring, aggregation=uniform, sync_mode=async, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_config_random: Random configuration trial 3/3: topology=star, aggregation=metropolis, sync_mode=semi_sync, lr_factor=1.0, batch_size=32.
1. finish_workflow chosen by policy_config_random: 3 of 3 configurations trained (config_random).

Model left on every worker: Baseline (worker4), global val 94.01%, test 89.63%, installed.
