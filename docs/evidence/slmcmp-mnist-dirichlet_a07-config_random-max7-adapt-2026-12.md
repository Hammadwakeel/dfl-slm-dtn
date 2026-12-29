# Agentic end-to-end supervisor runs: MNIST, 3 seeds

Generated 2026-12-26 15:45 UTC by `scripts/paper_campaign.py`.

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
| dataset_split | dirichlet_a07 |
| rounds | 5 |
| local_epochs | 3 |
| measure_each_step | True |
| decision_policy | config_random |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 95.64% ± 1.58 |
| Best model test accuracy | 98.59% ± 0.14 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 98.59% ± 0.14 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 96.41% | ablation_training | mesh | 32,794 | 98.74% ± 0.00% | n/a | 0 / 0 / 0 | 0.36 h |
| 17 | completed | 93.44% | ablation_training | mesh | 32,794 | 98.63% ± 0.00% | n/a | 0 / 0 / 0 | 0.35 h |
| 42 | completed | 97.08% | ablation_training | mesh | 32,794 | 98.40% ± 0.00% | n/a | 0 / 0 / 0 | 0.35 h |

### Seed 2026 (run `5b0b8bac-6db1-47ec-aec3-4a426210eb7c`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 96.02% | 96.41% ± 2.02% | 96.61% |
| ablation_training | completed | bidirectional_ring | baseline-lr1x-bs32 | 32,794 | 96.40% | 96.81% ± 1.57% | 96.86% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 32,794 | 98.50% | 98.74% ± 0.00% | 98.92% |
| ablation_training | completed | star | baseline-lr0.3x-bs64 | 32,794 | 91.63% | 92.41% ± 3.93% | 97.43% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 96.02% | 91.95% | 96.41% | 92.28% | – | – | – |
| ablation_training | ablation_training | 96.40% | 94.15% | 96.81% | 94.24% | +0.38 | +0.38 | – |
| ablation_training | ablation_training | 98.50% | 98.50% | 98.74% | 98.74% | +2.10 | +2.48 | – |
| ablation_training | ablation_training | 91.63% | 85.33% | 92.41% | 85.91% | -6.87 | -4.39 | – |

Agent decisions:

1. ablation_training chosen by policy_config_random: Random configuration trial 1/3: topology=bidirectional_ring, aggregation=fedavg, sync_mode=semi_sync, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_config_random: Random configuration trial 2/3: topology=mesh, aggregation=trimmed_mean, sync_mode=semi_sync, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_config_random: Random configuration trial 3/3: topology=star, aggregation=metropolis, sync_mode=sync, lr_factor=0.3, batch_size=64.
1. finish_workflow chosen by policy_config_random: 3 of 3 configurations trained (config_random).

Model left on every worker: ablation_training (worker1), global val 98.50%, test 98.74%, installed.

### Seed 17 (run `69253cc3-d433-4a83-ad05-f3707b2ea5d2`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 93.24% | 93.44% ± 4.27% | 97.38% |
| ablation_training | completed | directed_ring | baseline-lr0.3x-bs64 | 32,794 | 94.37% | 94.34% ± 3.41% | 97.44% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 32,794 | 98.73% | 98.63% ± 0.00% | 98.66% |
| ablation_training | completed | chain | baseline-lr0.3x-bs32 | 32,794 | 94.53% | 94.41% ± 3.56% | 97.82% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 93.24% | 86.30% | 93.44% | 86.61% | – | – | – |
| ablation_training | ablation_training | 94.37% | 88.63% | 94.34% | 88.53% | +1.13 | +1.13 | – |
| ablation_training | ablation_training | 98.73% | 98.73% | 98.63% | 98.63% | +4.36 | +5.49 | – |
| ablation_training | ablation_training | 94.53% | 85.55% | 94.41% | 85.53% | -4.20 | +1.29 | – |

Agent decisions:

1. ablation_training chosen by policy_config_random: Random configuration trial 1/3: topology=directed_ring, aggregation=fedavg, sync_mode=semi_sync, lr_factor=0.3, batch_size=64.
1. ablation_training chosen by policy_config_random: Random configuration trial 2/3: topology=mesh, aggregation=fedavg, sync_mode=semi_sync, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_config_random: Random configuration trial 3/3: topology=chain, aggregation=metropolis, sync_mode=semi_sync, lr_factor=0.3, batch_size=32.
1. finish_workflow chosen by policy_config_random: 3 of 3 configurations trained (config_random).

Model left on every worker: ablation_training (worker1), global val 98.73%, test 98.63%, installed.

### Seed 42 (run `9bd0f0a9-9cc6-494a-908e-c4af3dfffc83`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 96.88% | 97.08% ± 0.74% | 97.43% |
| ablation_training | completed | chain | baseline-lr1x-bs32 | 32,794 | 96.07% | 96.32% ± 1.69% | 97.49% |
| ablation_training | completed | mesh | baseline-lr1x-bs64 | 32,794 | 98.43% | 98.40% ± 0.00% | 98.37% |
| ablation_training | completed | bidirectional_ring | baseline-lr1x-bs32 | 32,794 | 97.33% | 97.46% ± 0.41% | 97.67% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 96.88% | 95.57% | 97.08% | 95.85% | – | – | – |
| ablation_training | ablation_training | 96.07% | 92.22% | 96.32% | 92.43% | -0.81 | -0.81 | – |
| ablation_training | ablation_training | 98.43% | 98.43% | 98.40% | 98.40% | +2.36 | +1.55 | – |
| ablation_training | ablation_training | 97.33% | 96.72% | 97.46% | 96.93% | -1.11 | +0.44 | – |

Agent decisions:

1. ablation_training chosen by policy_config_random: Random configuration trial 1/3: topology=chain, aggregation=metropolis, sync_mode=semi_sync, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_config_random: Random configuration trial 2/3: topology=mesh, aggregation=uniform, sync_mode=semi_sync, lr_factor=1.0, batch_size=64.
1. ablation_training chosen by policy_config_random: Random configuration trial 3/3: topology=bidirectional_ring, aggregation=uniform, sync_mode=sync, lr_factor=1.0, batch_size=32.
1. finish_workflow chosen by policy_config_random: 3 of 3 configurations trained (config_random).

Model left on every worker: ablation_training (worker1), global val 98.43%, test 98.40%, installed.
