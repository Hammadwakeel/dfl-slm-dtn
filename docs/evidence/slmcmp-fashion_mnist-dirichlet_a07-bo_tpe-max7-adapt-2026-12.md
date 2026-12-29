# Agentic end-to-end supervisor runs: FASHION_MNIST, 3 seeds

Generated 2026-12-26 22:49 UTC by `scripts/paper_campaign.py`.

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
| decision_policy | bo_tpe |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 80.07% ± 1.79 |
| Best model test accuracy | 88.12% ± 1.00 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 88.12% ± 1.00 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 81.22% | ablation_training | mesh | 28,810 | 89.52% ± 0.00% | n/a | 0 / 0 / 0 | 0.27 h |
| 17 | completed | 77.55% | ablation_training | mesh | 28,810 | 87.25% ± 0.00% | n/a | 0 / 0 / 0 | 0.38 h |
| 42 | completed | 81.44% | ablation_training | mesh | 28,810 | 87.59% ± 0.00% | n/a | 0 / 0 / 0 | 0.37 h |

### Seed 2026 (run `ef70395f-f966-462e-9309-ca83c6deb26d`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 81.66% | 81.22% ± 2.21% | 86.21% |
| ablation_training | completed | mesh | baseline-lr1x-bs64 | 28,810 | 88.42% | 88.46% ± 0.00% | 88.93% |
| ablation_training | completed | mesh | baseline-lr3x-bs64 | 28,810 | 88.88% | 88.20% ± 0.00% | 88.94% |
| ablation_training | completed | mesh | baseline-lr3x-bs64 | 28,810 | 89.73% | 89.52% ± 0.00% | 89.82% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 81.66% | 77.58% | 81.22% | 76.92% | – | – | – |
| ablation_training | ablation_training | 88.42% | 88.42% | 88.46% | 88.46% | +6.75 | +6.75 | – |
| ablation_training | ablation_training | 88.88% | 88.88% | 88.20% | 88.20% | +0.47 | +7.22 | – |
| ablation_training | ablation_training | 89.73% | 89.73% | 89.52% | 89.52% | +0.85 | +8.07 | – |

Agent decisions:

1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 1/3: topology=mesh, aggregation=trimmed_mean, sync_mode=sync, lr_factor=1.0, batch_size=64.
1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 2/3: topology=mesh, aggregation=trimmed_mean, sync_mode=sync, lr_factor=3.0, batch_size=64.
1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 3/3: topology=mesh, aggregation=fedavg, sync_mode=sync, lr_factor=3.0, batch_size=64.
1. finish_workflow chosen by policy_bo_tpe: 3 of 3 configurations trained (bo_tpe).

Model left on every worker: ablation_training (worker1), global val 89.73%, test 89.52%, installed.

### Seed 17 (run `36164d20-1d8a-4ec2-9b0c-e63b3e2e2061`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 78.57% | 77.55% ± 4.07% | 82.68% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 28,810 | 88.13% | 87.03% ± 0.00% | 87.51% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 28,810 | 86.84% | 85.87% ± 0.51% | 87.90% |
| ablation_training | completed | mesh | baseline-lr3x-bs32 | 28,810 | 88.32% | 87.25% ± 0.00% | 87.81% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 78.57% | 73.08% | 77.55% | 72.57% | – | – | – |
| ablation_training | ablation_training | 88.13% | 88.13% | 87.03% | 87.03% | +9.56 | +9.56 | – |
| ablation_training | ablation_training | 86.84% | 86.00% | 85.87% | 85.38% | -1.29 | +8.27 | – |
| ablation_training | ablation_training | 88.32% | 88.32% | 87.25% | 87.25% | +1.48 | +9.74 | – |

Agent decisions:

1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 1/3: topology=mesh, aggregation=fedavg, sync_mode=semi_sync, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 2/3: topology=mesh, aggregation=fedavg, sync_mode=async, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 3/3: topology=mesh, aggregation=fedavg, sync_mode=semi_sync, lr_factor=3.0, batch_size=32.
1. finish_workflow chosen by policy_bo_tpe: 3 of 3 configurations trained (bo_tpe).

Model left on every worker: ablation_training (worker1), global val 88.32%, test 87.25%, installed.

### Seed 42 (run `32dfb019-3d6a-4884-b18c-c51c2501dc5f`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 81.73% | 81.44% ± 3.70% | 85.84% |
| ablation_training | completed | chain | baseline-lr1x-bs64 | 28,810 | 79.69% | 79.25% ± 3.97% | 84.97% |
| ablation_training | completed | directed_ring | baseline-lr0.3x-bs32 | 28,810 | 82.57% | 82.50% ± 1.57% | 86.62% |
| ablation_training | completed | mesh | baseline-lr0.3x-bs32 | 28,810 | 88.20% | 87.59% ± 0.00% | 88.54% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 81.73% | 73.55% | 81.44% | 73.07% | – | – | – |
| ablation_training | ablation_training | 79.69% | 72.25% | 79.25% | 72.05% | -2.05 | -2.05 | – |
| ablation_training | ablation_training | 82.57% | 80.93% | 82.50% | 80.36% | +2.89 | +0.84 | – |
| ablation_training | ablation_training | 88.20% | 88.20% | 87.59% | 87.59% | +5.63 | +6.47 | – |

Agent decisions:

1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 1/3: topology=chain, aggregation=fedavg, sync_mode=async, lr_factor=1.0, batch_size=64.
1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 2/3: topology=directed_ring, aggregation=fedavg, sync_mode=semi_sync, lr_factor=0.3, batch_size=32.
1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 3/3: topology=mesh, aggregation=fedavg, sync_mode=semi_sync, lr_factor=0.3, batch_size=32.
1. finish_workflow chosen by policy_bo_tpe: 3 of 3 configurations trained (bo_tpe).

Model left on every worker: ablation_training (worker1), global val 88.20%, test 87.59%, installed.
