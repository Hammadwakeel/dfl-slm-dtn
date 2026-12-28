# Agentic end-to-end supervisor runs: GTSRB, 3 seeds

Generated 2026-12-28 08:55 UTC by `scripts/paper_campaign.py`.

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
| dataset_split | dirichlet_a05 |
| rounds | 15 |
| local_epochs | 5 |
| measure_each_step | True |
| decision_policy | config_random |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 82.51% ± 0.95 |
| Best model test accuracy | 89.36% ± 4.04 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 90.30% ± 2.75 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 83.78% | Baseline | directed_ring | 33,643 | 83.78% ± 2.43% | n/a | 0 / 0 / 0 | 0.37 h |
| 17 | completed | 81.49% | ablation_training | mesh | 33,643 | 91.12% ± 0.00% | n/a | 0 / 0 / 0 | 0.40 h |
| 42 | completed | 82.26% | ablation_training | mesh | 33,643 | 93.19% ± 0.00% | n/a | 0 / 0 / 0 | 0.40 h |

### Seed 2026 (run `150f0d1a-f7a7-4554-86a3-984907877aeb`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 33,643 | 89.11% | 83.78% ± 2.43% | 92.61% |
| ablation_training | completed | chain | baseline-lr3x-bs32 | 33,643 | 85.47% | 80.06% ± 2.99% | 92.20% |
| ablation_training | completed | star | baseline-lr3x-bs32 | 33,643 | 87.40% | 81.79% ± 3.33% | 92.75% |
| ablation_training | completed | star | baseline-lr1x-bs32 | 33,643 | 73.72% | 68.10% ± 7.18% | 89.00% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 89.11% | 83.73% | 83.78% | 78.55% | – | – | – |
| ablation_training | ablation_training | 85.47% | 82.27% | 80.06% | 76.52% | -3.64 | -3.64 | – |
| ablation_training | ablation_training | 87.40% | 80.77% | 81.79% | 75.61% | +1.93 | -1.71 | – |
| ablation_training | ablation_training | 73.72% | 60.65% | 68.10% | 56.29% | -13.68 | -15.39 | – |

Agent decisions:

1. ablation_training chosen by policy_config_random: Random configuration trial 1/3: topology=chain, aggregation=metropolis, sync_mode=sync, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_config_random: Random configuration trial 2/3: topology=star, aggregation=uniform, sync_mode=semi_sync, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_config_random: Random configuration trial 3/3: topology=star, aggregation=metropolis, sync_mode=sync, lr_factor=1.0, batch_size=32.
1. finish_workflow chosen by policy_config_random: 3 of 3 configurations trained (config_random).

Model left on every worker: Baseline (worker1), global val 91.76%, test 86.60%, installed.

### Seed 17 (run `036c7679-cb84-4f77-affa-d56a851a1fd3`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 33,643 | 86.55% | 81.49% ± 2.64% | 90.90% |
| ablation_training | completed | mesh | baseline-lr3x-bs32 | 33,643 | 96.66% | 91.12% ± 0.00% | 97.16% |
| ablation_training | completed | chain | baseline-lr3x-bs32 | 33,643 | 80.66% | 75.39% ± 3.45% | 93.44% |
| ablation_training | completed | bidirectional_ring | baseline-lr0.3x-bs32 | 33,643 | 71.07% | 65.40% ± 4.83% | 83.27% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 86.55% | 80.01% | 81.49% | 76.86% | – | – | – |
| ablation_training | ablation_training | 96.66% | 96.66% | 91.12% | 91.12% | +10.11 | +10.11 | – |
| ablation_training | ablation_training | 80.66% | 72.61% | 75.39% | 69.79% | -16.00 | -5.89 | – |
| ablation_training | ablation_training | 71.07% | 62.71% | 65.40% | 56.71% | -9.59 | -15.49 | – |

Agent decisions:

1. ablation_training chosen by policy_config_random: Random configuration trial 1/3: topology=mesh, aggregation=uniform, sync_mode=sync, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_config_random: Random configuration trial 2/3: topology=chain, aggregation=trimmed_mean, sync_mode=sync, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_config_random: Random configuration trial 3/3: topology=bidirectional_ring, aggregation=uniform, sync_mode=async, lr_factor=0.3, batch_size=32.
1. finish_workflow chosen by policy_config_random: 3 of 3 configurations trained (config_random).

Model left on every worker: ablation_training (worker1), global val 96.66%, test 91.12%, installed.

### Seed 42 (run `4501aa73-7937-4910-ae55-e53408757334`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 33,643 | 86.53% | 82.26% ± 3.37% | 92.83% |
| ablation_training | completed | chain | baseline-lr1x-bs32 | 33,643 | 84.67% | 80.05% ± 4.85% | 95.22% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 33,643 | 97.50% | 93.19% ± 0.00% | 97.79% |
| ablation_training | completed | chain | baseline-lr0.3x-bs32 | 33,643 | 81.34% | 74.78% ± 4.87% | 92.74% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 86.53% | 80.62% | 82.26% | 76.71% | – | – | – |
| ablation_training | ablation_training | 84.67% | 74.04% | 80.05% | 71.23% | -1.86 | -1.86 | – |
| ablation_training | ablation_training | 97.50% | 97.50% | 93.19% | 93.19% | +12.83 | +10.97 | – |
| ablation_training | ablation_training | 81.34% | 74.14% | 74.78% | 67.53% | -16.16 | -5.19 | – |

Agent decisions:

1. ablation_training chosen by policy_config_random: Random configuration trial 1/3: topology=chain, aggregation=metropolis, sync_mode=sync, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_config_random: Random configuration trial 2/3: topology=mesh, aggregation=uniform, sync_mode=sync, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_config_random: Random configuration trial 3/3: topology=chain, aggregation=fedavg, sync_mode=semi_sync, lr_factor=0.3, batch_size=32.
1. finish_workflow chosen by policy_config_random: 3 of 3 configurations trained (config_random).

Model left on every worker: ablation_training (worker1), global val 97.50%, test 93.19%, installed.
