# Agentic end-to-end supervisor runs: MNIST, 3 seeds

Generated 2026-12-07 22:09 UTC by `scripts/paper_campaign.py`.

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
| decision_policy | config_random |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 94.17% ± 1.71 |
| Best model test accuracy | 95.54% ± 2.79 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 97.81% ± 0.77 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 96.23% | ablation_training | mesh | 32,794 | 98.87% ± 0.00% | n/a | 0 / 0 / 0 | 0.32 h |
| 17 | completed | 92.03% | Baseline | directed_ring | 32,794 | 92.03% ± 3.66% | n/a | 0 / 0 / 0 | 0.33 h |
| 42 | completed | 94.26% | ablation_training | chain | 32,794 | 95.71% ± 1.46% | n/a | 0 / 0 / 0 | 0.43 h |

### Seed 2026 (run `7f7689ea-cad9-4d46-9e09-fc0560346ea0`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 95.74% | 96.23% ± 1.31% | 98.12% |
| ablation_training | completed | star | baseline-lr1x-bs64 | 32,794 | 89.81% | 90.55% ± 8.20% | 97.81% |
| ablation_training | completed | mesh | baseline-lr3x-bs32 | 32,794 | 98.48% | 98.87% ± 0.00% | 98.52% |
| ablation_training | completed | star | baseline-lr3x-bs64 | 32,794 | 84.90% | 85.42% ± 9.02% | 95.34% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 95.74% | 93.27% | 96.23% | 93.66% | – | – | – |
| ablation_training | ablation_training | 89.81% | 73.40% | 90.55% | 74.36% | -5.93 | -5.93 | – |
| ablation_training | ablation_training | 98.48% | 98.48% | 98.87% | 98.87% | +8.67 | +2.74 | – |
| ablation_training | ablation_training | 84.90% | 66.08% | 85.42% | 66.92% | -13.59 | -10.85 | – |

Agent decisions:

1. ablation_training chosen by policy_config_random: Random configuration trial 1/3: topology=star, aggregation=uniform, sync_mode=async, lr_factor=1.0, batch_size=64.
1. ablation_training chosen by policy_config_random: Random configuration trial 2/3: topology=mesh, aggregation=fedavg, sync_mode=semi_sync, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_config_random: Random configuration trial 3/3: topology=star, aggregation=metropolis, sync_mode=semi_sync, lr_factor=3.0, batch_size=64.
1. finish_workflow chosen by policy_config_random: 3 of 3 configurations trained (config_random).

Model left on every worker: ablation_training (worker1), global val 98.48%, test 98.87%, installed.

### Seed 17 (run `985596d5-181a-432a-8719-c7b5ccf09736`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 91.86% | 92.03% ± 3.66% | 97.44% |
| ablation_training | completed | bidirectional_ring | baseline-lr0.3x-bs64 | 32,794 | 83.96% | 84.10% ± 8.85% | 97.75% |
| ablation_training | completed | star | baseline-lr1x-bs32 | 32,794 | 85.09% | 85.36% ± 5.39% | 94.39% |
| ablation_training | completed | star | baseline-lr0.3x-bs64 | 32,794 | 79.99% | 79.92% ± 7.91% | 96.71% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 91.86% | 87.30% | 92.03% | 86.77% | – | – | – |
| ablation_training | ablation_training | 83.96% | 65.01% | 84.10% | 65.65% | -7.89 | -7.89 | – |
| ablation_training | ablation_training | 85.09% | 74.81% | 85.36% | 75.73% | +1.13 | -6.77 | – |
| ablation_training | ablation_training | 79.99% | 66.23% | 79.92% | 65.80% | -5.10 | -11.86 | – |

Agent decisions:

1. ablation_training chosen by policy_config_random: Random configuration trial 1/3: topology=bidirectional_ring, aggregation=trimmed_mean, sync_mode=semi_sync, lr_factor=0.3, batch_size=64.
1. ablation_training chosen by policy_config_random: Random configuration trial 2/3: topology=star, aggregation=uniform, sync_mode=async, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_config_random: Random configuration trial 3/3: topology=star, aggregation=metropolis, sync_mode=async, lr_factor=0.3, batch_size=64.
1. finish_workflow chosen by policy_config_random: 3 of 3 configurations trained (config_random).

Model left on every worker: Baseline (worker5), global val 97.17%, test 97.04%, installed.

### Seed 42 (run `1ec23441-f456-4106-925d-2be934848e48`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 94.16% | 94.26% ± 4.66% | 94.87% |
| ablation_training | completed | chain | baseline-lr0.3x-bs32 | 32,794 | 95.44% | 95.71% ± 1.46% | 96.74% |
| ablation_training | completed | chain | baseline-lr3x-bs32 | 32,794 | 88.81% | 89.21% ± 8.52% | 94.07% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs32 | 32,794 | 95.34% | 95.59% ± 2.12% | 96.45% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 94.16% | 83.13% | 94.26% | 83.32% | – | – | – |
| ablation_training | ablation_training | 95.44% | 93.57% | 95.71% | 93.72% | +1.29 | +1.29 | – |
| ablation_training | ablation_training | 88.81% | 74.18% | 89.21% | 74.74% | -6.63 | -5.34 | – |
| ablation_training | ablation_training | 95.34% | 90.33% | 95.59% | 90.69% | +6.53 | +1.18 | – |

Agent decisions:

1. ablation_training chosen by policy_config_random: Random configuration trial 1/3: topology=chain, aggregation=uniform, sync_mode=semi_sync, lr_factor=0.3, batch_size=32.
1. ablation_training chosen by policy_config_random: Random configuration trial 2/3: topology=chain, aggregation=uniform, sync_mode=async, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_config_random: Random configuration trial 3/3: topology=directed_ring, aggregation=metropolis, sync_mode=sync, lr_factor=1.0, batch_size=32.
1. finish_workflow chosen by policy_config_random: 3 of 3 configurations trained (config_random).

Model left on every worker: ablation_training (worker6), global val 97.32%, test 97.52%, installed.
