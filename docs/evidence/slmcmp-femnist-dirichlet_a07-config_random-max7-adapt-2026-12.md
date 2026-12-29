# Agentic end-to-end supervisor runs: FEMNIST, 3 seeds

Generated 2026-12-27 06:50 UTC by `scripts/paper_campaign.py`.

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
| dataset_split | dirichlet_a07 |
| rounds | 15 |
| local_epochs | 5 |
| measure_each_step | True |
| decision_policy | config_random |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 72.64% ± 0.27 |
| Best model test accuracy | 76.76% ± 3.95 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 78.42% ± 3.17 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 72.33% | ablation_training | bidirectional_ring | 35,518 | 73.09% ± 1.41% | n/a | 0 / 0 / 0 | 0.37 h |
| 17 | completed | 72.61% | ablation_training | mesh | 35,518 | 82.25% ± 0.00% | n/a | 0 / 0 / 0 | 0.39 h |
| 42 | completed | 72.98% | ablation_training | star | 35,518 | 74.95% ± 1.96% | n/a | 0 / 0 / 0 | 0.42 h |

### Seed 2026 (run `44859df9-4956-49c6-b5a4-5ae8431b242f`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 72.46% | 72.33% ± 1.63% | 77.98% |
| ablation_training | completed | bidirectional_ring | baseline-lr1x-bs64 | 35,518 | 72.96% | 72.38% ± 2.20% | 76.77% |
| ablation_training | completed | bidirectional_ring | baseline-lr0.3x-bs64 | 35,518 | 73.08% | 73.09% ± 1.41% | 76.21% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs64 | 35,518 | 72.30% | 72.16% ± 2.40% | 77.25% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 72.46% | 69.68% | 72.33% | 69.96% | – | – | – |
| ablation_training | ablation_training | 72.96% | 70.50% | 72.38% | 69.64% | +0.50 | +0.50 | – |
| ablation_training | ablation_training | 73.08% | 70.48% | 73.09% | 71.19% | +0.12 | +0.61 | – |
| ablation_training | ablation_training | 72.30% | 67.93% | 72.16% | 67.82% | -0.78 | -0.16 | – |

Agent decisions:

1. ablation_training chosen by policy_config_random: Random configuration trial 1/3: topology=bidirectional_ring, aggregation=fedavg, sync_mode=semi_sync, lr_factor=1.0, batch_size=64.
1. ablation_training chosen by policy_config_random: Random configuration trial 2/3: topology=bidirectional_ring, aggregation=fedavg, sync_mode=sync, lr_factor=0.3, batch_size=64.
1. ablation_training chosen by policy_config_random: Random configuration trial 3/3: topology=directed_ring, aggregation=uniform, sync_mode=semi_sync, lr_factor=1.0, batch_size=64.
1. finish_workflow chosen by policy_config_random: 3 of 3 configurations trained (config_random).

Model left on every worker: ablation_training (worker1), global val 74.76%, test 74.49%, installed.

### Seed 17 (run `f76257b0-68e0-4e4f-8deb-53932283d699`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 72.66% | 72.61% ± 3.67% | 79.21% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 35,518 | 81.35% | 81.79% ± 0.00% | 81.48% |
| ablation_training | completed | star | baseline-lr3x-bs64 | 35,518 | 71.63% | 71.52% ± 5.62% | 79.20% |
| ablation_training | completed | mesh | baseline-lr3x-bs64 | 35,518 | 81.95% | 82.25% ± 0.00% | 82.32% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 72.66% | 66.99% | 72.61% | 66.06% | – | – | – |
| ablation_training | ablation_training | 81.35% | 81.35% | 81.79% | 81.79% | +8.69 | +8.69 | – |
| ablation_training | ablation_training | 71.63% | 59.66% | 71.52% | 59.82% | -9.71 | -1.03 | – |
| ablation_training | ablation_training | 81.95% | 81.95% | 82.25% | 82.25% | +10.31 | +9.29 | – |

Agent decisions:

1. ablation_training chosen by policy_config_random: Random configuration trial 1/3: topology=mesh, aggregation=uniform, sync_mode=semi_sync, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_config_random: Random configuration trial 2/3: topology=star, aggregation=fedavg, sync_mode=async, lr_factor=3.0, batch_size=64.
1. ablation_training chosen by policy_config_random: Random configuration trial 3/3: topology=mesh, aggregation=metropolis, sync_mode=sync, lr_factor=3.0, batch_size=64.
1. finish_workflow chosen by policy_config_random: 3 of 3 configurations trained (config_random).

Model left on every worker: ablation_training (worker1), global val 81.95%, test 82.25%, installed.

### Seed 42 (run `b3bb5473-1c3f-4545-a35a-fdbc2cd0d92c`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 73.44% | 72.98% ± 1.92% | 77.03% |
| ablation_training | completed | star | baseline-lr3x-bs32 | 35,518 | 74.90% | 74.95% ± 1.96% | 81.48% |
| ablation_training | completed | bidirectional_ring | baseline-lr1x-bs64 | 35,518 | 62.46% | 62.26% ± 3.82% | 75.43% |
| ablation_training | completed | star | baseline-lr0.3x-bs32 | 35,518 | 57.29% | 57.37% ± 10.50% | 71.39% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 73.44% | 70.06% | 72.98% | 69.75% | – | – | – |
| ablation_training | ablation_training | 74.90% | 71.91% | 74.95% | 71.49% | +1.45 | +1.45 | – |
| ablation_training | ablation_training | 62.46% | 57.91% | 62.26% | 57.81% | -12.43 | -10.98 | – |
| ablation_training | ablation_training | 57.29% | 30.77% | 57.37% | 30.48% | -5.17 | -16.15 | – |

Agent decisions:

1. ablation_training chosen by policy_config_random: Random configuration trial 1/3: topology=star, aggregation=uniform, sync_mode=async, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_config_random: Random configuration trial 2/3: topology=bidirectional_ring, aggregation=trimmed_mean, sync_mode=semi_sync, lr_factor=1.0, batch_size=64.
1. ablation_training chosen by policy_config_random: Random configuration trial 3/3: topology=star, aggregation=metropolis, sync_mode=async, lr_factor=0.3, batch_size=32.
1. finish_workflow chosen by policy_config_random: 3 of 3 configurations trained (config_random).

Model left on every worker: ablation_training (worker1), global val 78.50%, test 78.53%, installed.
