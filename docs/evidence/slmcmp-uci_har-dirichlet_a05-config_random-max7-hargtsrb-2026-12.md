# Agentic end-to-end supervisor runs: UCI_HAR, 3 seeds

Generated 2026-12-27 20:40 UTC by `scripts/paper_campaign.py`.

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
| dataset_split | dirichlet_a05 |
| rounds | 10 |
| local_epochs | 5 |
| measure_each_step | True |
| decision_policy | config_random |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 86.19% ± 1.50 |
| Best model test accuracy | 89.72% ± 0.90 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 90.00% ± 1.10 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 85.18% | ablation_training | mesh | 28,294 | 88.56% ± 0.00% | n/a | 0 / 0 / 0 | 0.13 h |
| 17 | completed | 85.07% | ablation_training | mesh | 28,294 | 90.77% ± 0.23% | n/a | 0 / 0 / 0 | 0.13 h |
| 42 | completed | 88.31% | ablation_training | chain | 28,294 | 89.84% ± 2.49% | n/a | 0 / 0 / 0 | 0.15 h |

### Seed 2026 (run `bf7941d9-b28b-4553-8397-36f3d57d8464`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,294 | 88.96% | 85.18% ± 7.23% | 92.44% |
| ablation_training | completed | mesh | baseline-lr0.3x-bs32 | 28,294 | 92.12% | 88.19% ± 0.00% | 93.23% |
| ablation_training | completed | mesh | baseline-lr3x-bs64 | 28,294 | 92.53% | 88.56% ± 0.00% | 93.75% |
| ablation_training | completed | star | baseline-lr1x-bs32 | 28,294 | 86.62% | 82.08% ± 6.09% | 97.34% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 88.96% | 69.57% | 85.18% | 68.65% | – | – | – |
| ablation_training | ablation_training | 92.12% | 92.12% | 88.19% | 88.19% | +3.16 | +3.16 | – |
| ablation_training | ablation_training | 92.53% | 92.53% | 88.56% | 88.56% | +0.41 | +3.57 | – |
| ablation_training | ablation_training | 86.62% | 77.85% | 82.08% | 72.96% | -5.91 | -2.34 | – |

Agent decisions:

1. ablation_training chosen by policy_config_random: Random configuration trial 1/3: topology=mesh, aggregation=fedavg, sync_mode=sync, lr_factor=0.3, batch_size=32.
1. ablation_training chosen by policy_config_random: Random configuration trial 2/3: topology=mesh, aggregation=metropolis, sync_mode=async, lr_factor=3.0, batch_size=64.
1. ablation_training chosen by policy_config_random: Random configuration trial 3/3: topology=star, aggregation=metropolis, sync_mode=sync, lr_factor=1.0, batch_size=32.
1. finish_workflow chosen by policy_config_random: 3 of 3 configurations trained (config_random).

Model left on every worker: ablation_training (worker1), global val 92.53%, test 88.56%, installed.

### Seed 17 (run `871ea6d5-0303-4284-86ab-6b57051b1467`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,294 | 89.20% | 85.07% ± 5.21% | 93.26% |
| ablation_training | completed | mesh | baseline-lr0.3x-bs32 | 28,294 | 95.53% | 90.77% ± 0.23% | 95.15% |
| ablation_training | completed | bidirectional_ring | baseline-lr1x-bs64 | 28,294 | 92.78% | 87.55% ± 5.00% | 94.92% |
| ablation_training | completed | chain | baseline-lr0.3x-bs64 | 28,294 | 90.69% | 84.45% ± 4.99% | 95.42% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 89.20% | 74.73% | 85.07% | 72.92% | – | – | – |
| ablation_training | ablation_training | 95.53% | 95.52% | 90.77% | 90.19% | +6.33 | +6.33 | – |
| ablation_training | ablation_training | 92.78% | 84.51% | 87.55% | 78.18% | -2.75 | +3.58 | – |
| ablation_training | ablation_training | 90.69% | 81.66% | 84.45% | 75.81% | -2.09 | +1.49 | – |

Agent decisions:

1. ablation_training chosen by policy_config_random: Random configuration trial 1/3: topology=mesh, aggregation=trimmed_mean, sync_mode=async, lr_factor=0.3, batch_size=32.
1. ablation_training chosen by policy_config_random: Random configuration trial 2/3: topology=bidirectional_ring, aggregation=metropolis, sync_mode=async, lr_factor=1.0, batch_size=64.
1. ablation_training chosen by policy_config_random: Random configuration trial 3/3: topology=chain, aggregation=uniform, sync_mode=semi_sync, lr_factor=0.3, batch_size=64.
1. finish_workflow chosen by policy_config_random: 3 of 3 configurations trained (config_random).

Model left on every worker: ablation_training (worker8), global val 95.65%, test 90.19%, installed.

### Seed 42 (run `b09844ab-a20b-4956-80d8-df18f288c52e`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,294 | 91.90% | 88.31% ± 2.84% | 94.77% |
| ablation_training | completed | star | baseline-lr3x-bs64 | 28,294 | 82.90% | 80.29% ± 7.41% | 93.53% |
| ablation_training | completed | directed_ring | baseline-lr0.3x-bs32 | 28,294 | 92.48% | 88.74% ± 2.71% | 95.28% |
| ablation_training | completed | chain | baseline-lr0.3x-bs32 | 28,294 | 92.95% | 89.84% ± 2.49% | 95.04% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 91.90% | 88.04% | 88.31% | 83.10% | – | – | – |
| ablation_training | ablation_training | 82.90% | 65.76% | 80.29% | 61.79% | -9.00 | -9.00 | – |
| ablation_training | ablation_training | 92.48% | 88.59% | 88.74% | 83.14% | +9.58 | +0.58 | – |
| ablation_training | ablation_training | 92.95% | 87.64% | 89.84% | 83.71% | +0.48 | +1.05 | – |

Agent decisions:

1. ablation_training chosen by policy_config_random: Random configuration trial 1/3: topology=star, aggregation=trimmed_mean, sync_mode=async, lr_factor=3.0, batch_size=64.
1. ablation_training chosen by policy_config_random: Random configuration trial 2/3: topology=directed_ring, aggregation=uniform, sync_mode=sync, lr_factor=0.3, batch_size=32.
1. ablation_training chosen by policy_config_random: Random configuration trial 3/3: topology=chain, aggregation=fedavg, sync_mode=semi_sync, lr_factor=0.3, batch_size=32.
1. finish_workflow chosen by policy_config_random: 3 of 3 configurations trained (config_random).

Model left on every worker: ablation_training (worker2), global val 95.52%, test 91.25%, installed.
