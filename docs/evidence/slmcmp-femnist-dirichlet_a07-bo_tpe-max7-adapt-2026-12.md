# Agentic end-to-end supervisor runs: FEMNIST, 3 seeds

Generated 2026-12-27 14:26 UTC by `scripts/paper_campaign.py`.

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
| decision_policy | bo_tpe |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 72.58% ± 0.71 |
| Best model test accuracy | 75.53% ± 4.71 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 78.30% ± 2.81 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 71.68% | ablation_training | chain | 35,518 | 71.77% ± 2.27% | n/a | 0 / 0 / 0 | 0.43 h |
| 17 | completed | 72.65% | Baseline | directed_ring | 35,518 | 72.65% ± 4.30% | n/a | 0 / 0 / 0 | 0.38 h |
| 42 | completed | 73.41% | ablation_training | mesh | 35,518 | 82.17% ± 0.00% | n/a | 0 / 0 / 0 | 0.38 h |

### Seed 2026 (run `9c33f69a-9b4a-468a-b9fd-bb9e414f46f6`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 72.05% | 71.68% ± 2.16% | 78.02% |
| ablation_training | completed | star | baseline-lr1x-bs64 | 35,518 | 70.30% | 69.46% ± 2.56% | 77.90% |
| ablation_training | completed | directed_ring | baseline-lr3x-bs32 | 35,518 | 70.05% | 69.78% ± 2.91% | 77.64% |
| ablation_training | completed | chain | baseline-lr1x-bs32 | 35,518 | 72.52% | 71.77% ± 2.27% | 75.59% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 72.05% | 67.44% | 71.68% | 66.78% | – | – | – |
| ablation_training | ablation_training | 70.30% | 66.71% | 69.46% | 66.81% | -1.76 | -1.76 | – |
| ablation_training | ablation_training | 70.05% | 64.64% | 69.78% | 63.97% | -0.24 | -2.00 | – |
| ablation_training | ablation_training | 72.52% | 68.59% | 71.77% | 67.77% | +2.47 | +0.47 | – |

Agent decisions:

1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 1/3: topology=star, aggregation=trimmed_mean, sync_mode=semi_sync, lr_factor=1.0, batch_size=64.
1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 2/3: topology=directed_ring, aggregation=uniform, sync_mode=async, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 3/3: topology=chain, aggregation=fedavg, sync_mode=semi_sync, lr_factor=1.0, batch_size=32.
1. finish_workflow chosen by policy_bo_tpe: 3 of 3 configurations trained (bo_tpe).

Model left on every worker: ablation_training (worker2), global val 76.18%, test 75.55%, installed.

### Seed 17 (run `37174826-fca9-45a5-9779-c195ab45053f`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 72.89% | 72.65% ± 4.30% | 78.35% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs64 | 35,518 | 71.44% | 71.00% ± 4.10% | 77.45% |
| ablation_training | completed | bidirectional_ring | baseline-lr1x-bs32 | 35,518 | 72.32% | 72.08% ± 4.10% | 76.64% |
| ablation_training | completed | directed_ring | baseline-lr0.3x-bs32 | 35,518 | 72.51% | 72.12% ± 3.02% | 77.85% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 72.89% | 64.43% | 72.65% | 64.89% | – | – | – |
| ablation_training | ablation_training | 71.44% | 63.33% | 71.00% | 62.40% | -1.45 | -1.45 | – |
| ablation_training | ablation_training | 72.32% | 67.73% | 72.08% | 67.40% | +0.88 | -0.57 | – |
| ablation_training | ablation_training | 72.51% | 67.63% | 72.12% | 67.16% | +0.19 | -0.38 | – |

Agent decisions:

1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 1/3: topology=directed_ring, aggregation=fedavg, sync_mode=semi_sync, lr_factor=1.0, batch_size=64.
1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 2/3: topology=bidirectional_ring, aggregation=fedavg, sync_mode=semi_sync, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 3/3: topology=directed_ring, aggregation=metropolis, sync_mode=semi_sync, lr_factor=0.3, batch_size=32.
1. finish_workflow chosen by policy_bo_tpe: 3 of 3 configurations trained (bo_tpe).

Model left on every worker: Baseline (worker4), global val 77.01%, test 77.20%, installed.

### Seed 42 (run `77b9f633-78cd-4f8e-83d6-654819427bb7`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 73.77% | 73.41% ± 1.15% | 77.01% |
| ablation_training | completed | star | baseline-lr1x-bs32 | 35,518 | 73.55% | 73.35% ± 2.51% | 78.78% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs32 | 35,518 | 72.44% | 72.11% ± 4.29% | 76.55% |
| ablation_training | completed | mesh | baseline-lr3x-bs64 | 35,518 | 82.58% | 82.17% ± 0.00% | 82.18% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 73.77% | 72.06% | 73.41% | 70.87% | – | – | – |
| ablation_training | ablation_training | 73.55% | 70.45% | 73.35% | 69.80% | -0.23 | -0.23 | – |
| ablation_training | ablation_training | 72.44% | 64.71% | 72.11% | 64.01% | -1.11 | -1.34 | – |
| ablation_training | ablation_training | 82.58% | 82.58% | 82.17% | 82.17% | +10.15 | +8.81 | – |

Agent decisions:

1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 1/3: topology=star, aggregation=fedavg, sync_mode=async, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 2/3: topology=directed_ring, aggregation=trimmed_mean, sync_mode=semi_sync, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 3/3: topology=mesh, aggregation=fedavg, sync_mode=semi_sync, lr_factor=3.0, batch_size=64.
1. finish_workflow chosen by policy_bo_tpe: 3 of 3 configurations trained (bo_tpe).

Model left on every worker: ablation_training (worker1), global val 82.58%, test 82.17%, installed.
