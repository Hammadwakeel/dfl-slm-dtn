# Agentic end-to-end supervisor runs: FASHION_MNIST, 3 seeds

Generated 2026-12-26 23:09 UTC by `scripts/paper_campaign.py`.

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
| dataset_split | dirichlet_a07 |
| rounds | 10 |
| local_epochs | 5 |
| measure_each_step | True |
| decision_policy | config_random |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 80.52% ± 0.45 |
| Best model test accuracy | 83.33% ± 3.69 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 85.59% ± 2.19 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 80.71% | ablation_training | mesh | 28,810 | 88.53% ± 0.00% | n/a | 0 / 0 / 0 | 0.32 h |
| 17 | completed | 79.90% | ablation_training | directed_ring | 28,810 | 80.49% ± 1.92% | n/a | 0 / 0 / 0 | 0.35 h |
| 42 | completed | 80.96% | Baseline | directed_ring | 28,810 | 80.96% ± 3.36% | n/a | 0 / 0 / 0 | 0.37 h |

### Seed 2026 (run `0af08a55-117a-4dc6-9de8-72110701044d`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 81.14% | 80.71% ± 2.54% | 85.29% |
| ablation_training | completed | mesh | baseline-lr3x-bs32 | 28,810 | 89.05% | 88.53% ± 0.00% | 89.19% |
| ablation_training | completed | bidirectional_ring | baseline-lr0.3x-bs32 | 28,810 | 77.30% | 76.86% ± 6.48% | 88.77% |
| ablation_training | completed | mesh | baseline-lr3x-bs32 | 28,810 | 87.43% | 86.94% ± 0.00% | 87.52% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 81.14% | 77.07% | 80.71% | 76.89% | – | – | – |
| ablation_training | ablation_training | 89.05% | 89.05% | 88.53% | 88.53% | +7.91 | +7.91 | – |
| ablation_training | ablation_training | 77.30% | 62.15% | 76.86% | 61.52% | -11.75 | -3.85 | – |
| ablation_training | ablation_training | 87.43% | 87.43% | 86.94% | 86.94% | +10.14 | +6.29 | – |

Agent decisions:

1. ablation_training chosen by policy_config_random: Random configuration trial 1/3: topology=mesh, aggregation=uniform, sync_mode=semi_sync, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_config_random: Random configuration trial 2/3: topology=bidirectional_ring, aggregation=trimmed_mean, sync_mode=async, lr_factor=0.3, batch_size=32.
1. ablation_training chosen by policy_config_random: Random configuration trial 3/3: topology=mesh, aggregation=metropolis, sync_mode=semi_sync, lr_factor=3.0, batch_size=32.
1. finish_workflow chosen by policy_config_random: 3 of 3 configurations trained (config_random).

Model left on every worker: ablation_training (worker1), global val 89.05%, test 88.53%, not installed: Could not reach worker6 to check training status: <urlopen error timed out>.

### Seed 17 (run `3c89e17c-783b-4f6d-ac53-840f25695d85`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 80.74% | 79.90% ± 3.72% | 82.65% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs64 | 28,810 | 81.54% | 80.49% ± 1.92% | 83.68% |
| ablation_training | completed | star | baseline-lr1x-bs32 | 28,810 | 70.17% | 69.39% ± 6.51% | 85.82% |
| ablation_training | completed | bidirectional_ring | baseline-lr3x-bs64 | 28,810 | 71.25% | 70.46% ± 9.01% | 76.79% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 80.74% | 74.17% | 79.90% | 73.77% | – | – | – |
| ablation_training | ablation_training | 81.54% | 78.65% | 80.49% | 78.04% | +0.80 | +0.80 | – |
| ablation_training | ablation_training | 70.17% | 58.27% | 69.39% | 57.27% | -11.36 | -10.56 | – |
| ablation_training | ablation_training | 71.25% | 51.02% | 70.46% | 51.16% | +1.07 | -9.49 | – |

Agent decisions:

1. ablation_training chosen by policy_config_random: Random configuration trial 1/3: topology=directed_ring, aggregation=uniform, sync_mode=sync, lr_factor=1.0, batch_size=64.
1. ablation_training chosen by policy_config_random: Random configuration trial 2/3: topology=star, aggregation=metropolis, sync_mode=semi_sync, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_config_random: Random configuration trial 3/3: topology=bidirectional_ring, aggregation=uniform, sync_mode=async, lr_factor=3.0, batch_size=64.
1. finish_workflow chosen by policy_config_random: 3 of 3 configurations trained (config_random).

Model left on every worker: ablation_training (worker2), global val 84.33%, test 83.29%, installed.

### Seed 42 (run `e82d49f3-fb4c-4662-906c-e42140106501`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 81.26% | 80.96% ± 3.36% | 86.05% |
| ablation_training | completed | bidirectional_ring | baseline-lr0.3x-bs64 | 28,810 | 76.60% | 76.40% ± 4.03% | 87.47% |
| ablation_training | completed | chain | baseline-lr0.3x-bs64 | 28,810 | 78.17% | 77.81% ± 4.95% | 84.13% |
| ablation_training | completed | star | baseline-lr3x-bs32 | 28,810 | 80.18% | 80.06% ± 2.74% | 84.06% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 81.26% | 75.05% | 80.96% | 75.40% | – | – | – |
| ablation_training | ablation_training | 76.60% | 70.88% | 76.40% | 70.77% | -4.66 | -4.66 | – |
| ablation_training | ablation_training | 78.17% | 66.60% | 77.81% | 66.11% | +1.57 | -3.09 | – |
| ablation_training | ablation_training | 80.18% | 76.65% | 80.06% | 77.04% | +2.01 | -1.08 | – |

Agent decisions:

1. ablation_training chosen by policy_config_random: Random configuration trial 1/3: topology=bidirectional_ring, aggregation=trimmed_mean, sync_mode=sync, lr_factor=0.3, batch_size=64.
1. ablation_training chosen by policy_config_random: Random configuration trial 2/3: topology=chain, aggregation=uniform, sync_mode=async, lr_factor=0.3, batch_size=64.
1. ablation_training chosen by policy_config_random: Random configuration trial 3/3: topology=star, aggregation=trimmed_mean, sync_mode=sync, lr_factor=3.0, batch_size=32.
1. finish_workflow chosen by policy_config_random: 3 of 3 configurations trained (config_random).

Model left on every worker: Baseline (worker8), global val 85.20%, test 84.95%, installed.
