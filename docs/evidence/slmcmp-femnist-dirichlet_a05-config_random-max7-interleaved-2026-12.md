# Agentic end-to-end supervisor runs: FEMNIST, 3 seeds

Generated 2026-12-09 08:00 UTC by `scripts/paper_campaign.py`.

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
| decision_policy | config_random |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 68.37% ± 1.23 |
| Best model test accuracy | 69.49% ± 1.81 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 73.27% ± 3.51 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 66.74% | ablation_training | chain | 35,518 | 66.93% ± 1.29% | n/a | 0 / 0 / 0 | 0.39 h |
| 17 | completed | 69.70% | ablation_training | directed_ring | 35,518 | 70.69% ± 2.05% | n/a | 0 / 0 / 0 | 0.40 h |
| 42 | completed | 68.69% | ablation_training | star | 35,518 | 70.84% ± 2.79% | n/a | 0 / 0 / 0 | 0.42 h |

### Seed 2026 (run `c8249c57-c394-49e2-ad5e-70f8970621d4`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 67.02% | 66.74% ± 2.46% | 75.04% |
| ablation_training | completed | bidirectional_ring | baseline-lr3x-bs64 | 35,518 | 62.49% | 61.80% ± 3.12% | 78.76% |
| ablation_training | completed | chain | baseline-lr3x-bs64 | 35,518 | 67.15% | 66.94% ± 1.64% | 76.35% |
| ablation_training | completed | chain | baseline-lr1x-bs64 | 35,518 | 67.55% | 66.93% ± 1.29% | 74.18% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 67.02% | 61.89% | 66.74% | 61.22% | – | – | – |
| ablation_training | ablation_training | 62.49% | 58.31% | 61.80% | 57.40% | -4.52 | -4.52 | – |
| ablation_training | ablation_training | 67.15% | 63.68% | 66.94% | 63.06% | +4.66 | +0.14 | – |
| ablation_training | ablation_training | 67.55% | 64.71% | 66.93% | 63.97% | +0.40 | +0.54 | – |

Agent decisions:

1. ablation_training chosen by policy_config_random: Random configuration trial 1/3: topology=bidirectional_ring, aggregation=trimmed_mean, sync_mode=sync, lr_factor=3.0, batch_size=64.
1. ablation_training chosen by policy_config_random: Random configuration trial 2/3: topology=chain, aggregation=metropolis, sync_mode=semi_sync, lr_factor=3.0, batch_size=64.
1. ablation_training chosen by policy_config_random: Random configuration trial 3/3: topology=chain, aggregation=uniform, sync_mode=sync, lr_factor=1.0, batch_size=64.
1. finish_workflow chosen by policy_config_random: 3 of 3 configurations trained (config_random).

Model left on every worker: ablation_training (worker4), global val 69.56%, test 68.70%, installed.

### Seed 17 (run `3f7f4cf2-eae8-4194-afc9-08c5480a9b2f`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 70.08% | 69.70% ± 2.65% | 74.63% |
| ablation_training | completed | chain | baseline-lr1x-bs32 | 35,518 | 68.03% | 67.95% ± 2.28% | 73.75% |
| ablation_training | completed | star | baseline-lr3x-bs64 | 35,518 | 65.31% | 65.02% ± 3.42% | 75.73% |
| ablation_training | completed | directed_ring | baseline-lr0.3x-bs64 | 35,518 | 70.61% | 70.69% ± 2.05% | 77.71% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 70.08% | 65.34% | 69.70% | 65.05% | – | – | – |
| ablation_training | ablation_training | 68.03% | 63.89% | 67.95% | 63.52% | -2.06 | -2.06 | – |
| ablation_training | ablation_training | 65.31% | 60.93% | 65.02% | 61.16% | -2.71 | -4.77 | – |
| ablation_training | ablation_training | 70.61% | 67.41% | 70.69% | 67.38% | +5.30 | +0.53 | – |

Agent decisions:

1. ablation_training chosen by policy_config_random: Random configuration trial 1/3: topology=chain, aggregation=metropolis, sync_mode=sync, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_config_random: Random configuration trial 2/3: topology=star, aggregation=trimmed_mean, sync_mode=async, lr_factor=3.0, batch_size=64.
1. ablation_training chosen by policy_config_random: Random configuration trial 3/3: topology=directed_ring, aggregation=metropolis, sync_mode=semi_sync, lr_factor=0.3, batch_size=64.
1. finish_workflow chosen by policy_config_random: 3 of 3 configurations trained (config_random).

Model left on every worker: ablation_training (worker6), global val 74.00%, test 73.90%, installed.

### Seed 42 (run `5c1d7b14-3f41-4c5f-9b07-b7a534f79bfc`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 69.12% | 68.69% ± 3.53% | 77.32% |
| ablation_training | completed | star | baseline-lr1x-bs32 | 35,518 | 50.93% | 50.88% ± 17.63% | 68.54% |
| ablation_training | completed | star | baseline-lr1x-bs64 | 35,518 | 51.36% | 51.06% ± 15.49% | 70.45% |
| ablation_training | completed | star | baseline-lr1x-bs64 | 35,518 | 70.85% | 70.84% ± 2.79% | 79.59% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 69.12% | 60.63% | 68.69% | 60.62% | – | – | – |
| ablation_training | ablation_training | 50.93% | 5.35% | 50.88% | 5.36% | -18.19 | -18.19 | – |
| ablation_training | ablation_training | 51.36% | 11.14% | 51.06% | 11.26% | +0.43 | -17.76 | – |
| ablation_training | ablation_training | 70.85% | 67.78% | 70.84% | 67.63% | +19.49 | +1.73 | – |

Agent decisions:

1. ablation_training chosen by policy_config_random: Random configuration trial 1/3: topology=star, aggregation=metropolis, sync_mode=async, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_config_random: Random configuration trial 2/3: topology=star, aggregation=metropolis, sync_mode=async, lr_factor=1.0, batch_size=64.
1. ablation_training chosen by policy_config_random: Random configuration trial 3/3: topology=star, aggregation=uniform, sync_mode=semi_sync, lr_factor=1.0, batch_size=64.
1. finish_workflow chosen by policy_config_random: 3 of 3 configurations trained (config_random).

Model left on every worker: ablation_training (worker1), global val 76.90%, test 77.23%, installed.
