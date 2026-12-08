# Agentic end-to-end supervisor runs: FASHION_MNIST, 3 seeds

Generated 2026-12-08 16:56 UTC by `scripts/paper_campaign.py`.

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
| decision_policy | config_random |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 78.70% ± 2.23 |
| Best model test accuracy | 86.20% ± 1.93 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 86.80% ± 1.15 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 79.78% | ablation_training | mesh | 28,810 | 88.20% ± 0.00% | n/a | 0 / 0 / 0 | 0.38 h |
| 17 | completed | 80.73% | ablation_training | chain | 28,810 | 83.59% ± 1.02% | n/a | 0 / 0 / 0 | 0.25 h |
| 42 | completed | 75.59% | ablation_training | mesh | 28,810 | 86.82% ± 0.00% | n/a | 0 / 0 / 0 | 0.31 h |

### Seed 2026 (run `29db20df-15ab-4a1f-88db-361a3491480e`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 80.07% | 79.78% ± 1.79% | 87.58% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 28,810 | 88.45% | 88.20% ± 0.00% | 88.69% |
| ablation_training | completed | mesh | baseline-lr3x-bs32 | 28,810 | 81.64% | 81.16% ± 4.65% | 83.46% |
| ablation_training | completed | bidirectional_ring | baseline-lr0.3x-bs32 | 28,810 | 75.55% | 75.24% ± 9.13% | 85.43% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 80.07% | 77.48% | 79.78% | 77.11% | – | – | – |
| ablation_training | ablation_training | 88.45% | 88.45% | 88.20% | 88.20% | +8.38 | +8.38 | – |
| ablation_training | ablation_training | 81.64% | 71.58% | 81.16% | 71.63% | -6.81 | +1.57 | – |
| ablation_training | ablation_training | 75.55% | 53.35% | 75.24% | 52.95% | -6.09 | -4.52 | – |

Agent decisions:

1. ablation_training chosen by policy_config_random: Random configuration trial 1/3: topology=mesh, aggregation=trimmed_mean, sync_mode=sync, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_config_random: Random configuration trial 2/3: topology=mesh, aggregation=uniform, sync_mode=async, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_config_random: Random configuration trial 3/3: topology=bidirectional_ring, aggregation=uniform, sync_mode=async, lr_factor=0.3, batch_size=32.
1. finish_workflow chosen by policy_config_random: 3 of 3 configurations trained (config_random).

Model left on every worker: ablation_training (worker1), global val 88.45%, test 88.20%, installed.

### Seed 17 (run `9c796320-b47e-4586-a3fb-02485064fc49`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 81.75% | 80.73% ± 2.78% | 84.16% |
| ablation_training | completed | bidirectional_ring | baseline-lr3x-bs32 | 28,810 | 73.94% | 73.48% ± 6.92% | 84.43% |
| ablation_training | completed | chain | baseline-lr1x-bs64 | 28,810 | 84.38% | 83.59% ± 1.02% | 86.97% |
| ablation_training | completed | chain | baseline-lr0.3x-bs64 | 28,810 | 81.46% | 80.93% ± 1.81% | 86.17% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 81.75% | 75.98% | 80.73% | 74.66% | – | – | – |
| ablation_training | ablation_training | 73.94% | 63.32% | 73.48% | 62.74% | -7.80 | -7.80 | – |
| ablation_training | ablation_training | 84.38% | 82.47% | 83.59% | 82.09% | +10.44 | +2.64 | – |
| ablation_training | ablation_training | 81.46% | 78.67% | 80.93% | 78.75% | -2.92 | -0.28 | – |

Agent decisions:

1. ablation_training chosen by policy_config_random: Random configuration trial 1/3: topology=bidirectional_ring, aggregation=trimmed_mean, sync_mode=async, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_config_random: Random configuration trial 2/3: topology=chain, aggregation=metropolis, sync_mode=sync, lr_factor=1.0, batch_size=64.
1. ablation_training chosen by policy_config_random: Random configuration trial 3/3: topology=chain, aggregation=metropolis, sync_mode=async, lr_factor=0.3, batch_size=64.
1. finish_workflow chosen by policy_config_random: 3 of 3 configurations trained (config_random).

Model left on every worker: ablation_training (worker2), global val 86.03%, test 85.38%, installed.

### Seed 42 (run `7da36eae-6790-4246-9c97-cf52b3117e9c`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 75.81% | 75.59% ± 5.25% | 85.40% |
| ablation_training | completed | star | baseline-lr3x-bs32 | 28,810 | 77.67% | 77.22% ± 4.85% | 85.83% |
| ablation_training | completed | bidirectional_ring | baseline-lr1x-bs64 | 28,810 | 78.27% | 77.96% ± 3.94% | 86.33% |
| ablation_training | completed | mesh | baseline-lr3x-bs64 | 28,810 | 87.13% | 86.82% ± 0.00% | 87.69% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 75.81% | 67.42% | 75.59% | 67.05% | – | – | – |
| ablation_training | ablation_training | 77.67% | 70.15% | 77.22% | 70.57% | +1.86 | +1.86 | – |
| ablation_training | ablation_training | 78.27% | 71.82% | 77.96% | 71.27% | +0.60 | +2.46 | – |
| ablation_training | ablation_training | 87.13% | 87.13% | 86.82% | 86.82% | +8.87 | +11.33 | – |

Agent decisions:

1. ablation_training chosen by policy_config_random: Random configuration trial 1/3: topology=star, aggregation=fedavg, sync_mode=sync, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_config_random: Random configuration trial 2/3: topology=bidirectional_ring, aggregation=metropolis, sync_mode=async, lr_factor=1.0, batch_size=64.
1. ablation_training chosen by policy_config_random: Random configuration trial 3/3: topology=mesh, aggregation=uniform, sync_mode=sync, lr_factor=3.0, batch_size=64.
1. finish_workflow chosen by policy_config_random: 3 of 3 configurations trained (config_random).

Model left on every worker: ablation_training (worker1), global val 87.13%, test 86.82%, installed.
