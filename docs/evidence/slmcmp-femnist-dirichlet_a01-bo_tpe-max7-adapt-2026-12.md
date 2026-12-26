# Agentic end-to-end supervisor runs: FEMNIST, 3 seeds

Generated 2026-12-26 07:45 UTC by `scripts/paper_campaign.py`.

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
| dataset_split | dirichlet_a01 |
| rounds | 15 |
| local_epochs | 5 |
| measure_each_step | True |
| decision_policy | bo_tpe |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 37.96% ± 3.44 |
| Best model test accuracy | 56.44% ± 11.06 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 57.48% ± 9.63 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 41.18% | Baseline | directed_ring | 35,518 | 41.18% ± 2.22% | n/a | 0 / 0 / 0 | 0.51 h |
| 17 | completed | 33.19% | ablation_training | mesh | 35,518 | 67.05% ± 0.00% | n/a | 0 / 0 / 0 | 0.58 h |
| 42 | completed | 39.52% | ablation_training | mesh | 35,518 | 61.10% ± 0.00% | n/a | 0 / 0 / 0 | 0.57 h |

### Seed 2026 (run `a751c308-55dd-462b-887b-031ea1877ab9`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 41.28% | 41.18% ± 2.22% | 59.51% |
| ablation_training | completed | directed_ring | baseline-lr0.3x-bs32 | 35,518 | 40.68% | 40.70% ± 2.26% | 56.79% |
| ablation_training | completed | bidirectional_ring | baseline-lr1x-bs64 | 35,518 | 38.64% | 38.67% ± 4.77% | 63.85% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs32 | 35,518 | 39.84% | 39.80% ± 2.48% | 54.71% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 41.28% | 38.82% | 41.18% | 38.31% | – | – | – |
| ablation_training | ablation_training | 40.68% | 36.47% | 40.70% | 36.49% | -0.60 | -0.60 | – |
| ablation_training | ablation_training | 38.64% | 30.44% | 38.67% | 30.73% | -2.04 | -2.65 | – |
| ablation_training | ablation_training | 39.84% | 35.07% | 39.80% | 35.48% | +1.20 | -1.45 | – |

Agent decisions:

1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 1/3: topology=directed_ring, aggregation=fedavg, sync_mode=semi_sync, lr_factor=0.3, batch_size=32.
1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 2/3: topology=bidirectional_ring, aggregation=metropolis, sync_mode=sync, lr_factor=1.0, batch_size=64.
1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 3/3: topology=directed_ring, aggregation=trimmed_mean, sync_mode=semi_sync, lr_factor=1.0, batch_size=32.
1. finish_workflow chosen by policy_bo_tpe: 3 of 3 configurations trained (bo_tpe).

Model left on every worker: Baseline (worker6), global val 44.64%, test 44.29%, installed.

### Seed 17 (run `3a7da67f-de7a-41b1-b652-7d8df8f60b5b`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 33.48% | 33.19% ± 5.35% | 35.16% |
| ablation_training | completed | chain | baseline-lr1x-bs32 | 35,518 | 30.59% | 30.72% ± 5.22% | 73.10% |
| ablation_training | completed | mesh | baseline-lr3x-bs32 | 35,518 | 68.13% | 67.05% ± 0.00% | 67.11% |
| ablation_training | completed | mesh | baseline-lr0.3x-bs64 | 35,518 | 62.13% | 61.68% ± 0.00% | 60.11% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 33.48% | 26.37% | 33.19% | 25.57% | – | – | – |
| ablation_training | ablation_training | 30.59% | 23.84% | 30.72% | 24.15% | -2.89 | -2.89 | – |
| ablation_training | ablation_training | 68.13% | 68.13% | 67.05% | 67.05% | +37.54 | +34.65 | – |
| ablation_training | ablation_training | 62.13% | 62.13% | 61.68% | 61.68% | -6.00 | +28.65 | – |

Agent decisions:

1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 1/3: topology=chain, aggregation=trimmed_mean, sync_mode=sync, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 2/3: topology=mesh, aggregation=uniform, sync_mode=semi_sync, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 3/3: topology=mesh, aggregation=uniform, sync_mode=sync, lr_factor=0.3, batch_size=64.
1. finish_workflow chosen by policy_bo_tpe: 3 of 3 configurations trained (bo_tpe).

Model left on every worker: ablation_training (worker1), global val 68.13%, test 67.05%, installed.

### Seed 42 (run `7f474d2a-c5e3-4135-90cf-abc9a2e294ed`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 39.43% | 39.52% ± 4.27% | 55.91% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs32 | 35,518 | 31.34% | 31.07% ± 7.57% | 62.11% |
| ablation_training | completed | mesh | baseline-lr0.3x-bs32 | 35,518 | 61.51% | 61.10% ± 0.00% | 58.98% |
| ablation_training | completed | mesh | baseline-lr0.3x-bs64 | 35,518 | 61.24% | 60.53% ± 0.00% | 57.76% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 39.43% | 33.09% | 39.52% | 33.02% | – | – | – |
| ablation_training | ablation_training | 31.34% | 21.74% | 31.07% | 21.45% | -8.09 | -8.09 | – |
| ablation_training | ablation_training | 61.51% | 61.51% | 61.10% | 61.10% | +30.17 | +22.08 | – |
| ablation_training | ablation_training | 61.24% | 61.24% | 60.53% | 60.53% | -0.27 | +21.81 | – |

Agent decisions:

1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 1/3: topology=directed_ring, aggregation=fedavg, sync_mode=async, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 2/3: topology=mesh, aggregation=trimmed_mean, sync_mode=semi_sync, lr_factor=0.3, batch_size=32.
1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 3/3: topology=mesh, aggregation=trimmed_mean, sync_mode=semi_sync, lr_factor=0.3, batch_size=64.
1. finish_workflow chosen by policy_bo_tpe: 3 of 3 configurations trained (bo_tpe).

Model left on every worker: ablation_training (worker1), global val 61.51%, test 61.10%, installed.
