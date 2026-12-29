# Agentic end-to-end supervisor runs: GTSRB, 3 seeds

Generated 2026-12-28 08:32 UTC by `scripts/paper_campaign.py`.

Each seed is one independent run of the autonomous supervisor on the real
8-Jetson cluster. The on-device SLM (Qwen3.5 4B on the master Jetson) chooses
every improvement step from the allowed tools; fixed rules only start the
baseline, compress a model that met the target and stop the run. Accuracy is
the coordinator's global evaluation of every worker's model on the official
test split (mean over the 8 workers); decisions use the global validation split.

## Goal

| Setting | Value |
|---|---|
| dataset | gtsrb |
| target_accuracy | 0.995 |
| max_experiments | 7 |
| time_budget_minutes | 720 |
| dataset_split | dirichlet_a05 |
| rounds | 15 |
| local_epochs | 5 |
| measure_each_step | True |
| decision_policy | bo_tpe |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 82.53% ± 1.24 |
| Best model test accuracy | 87.38% ± 3.92 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 89.33% ± 3.02 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 83.64% | ablation_training | star | 33,643 | 85.88% ± 2.07% | n/a | 0 / 0 / 0 | 0.39 h |
| 17 | completed | 80.79% | ablation_training | mesh | 33,643 | 92.75% ± 0.00% | n/a | 0 / 0 / 0 | 0.41 h |
| 42 | completed | 83.15% | ablation_training | bidirectional_ring | 33,643 | 83.51% ± 2.59% | n/a | 0 / 0 / 0 | 0.37 h |

### Seed 2026 (run `4c2bb7a9-fad1-497f-805f-ba0685973073`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 33,643 | 88.64% | 83.64% ± 2.73% | 91.98% |
| ablation_training | completed | star | baseline-lr1x-bs32 | 33,643 | 91.38% | 85.88% ± 2.07% | 95.17% |
| ablation_training | completed | star | baseline-lr1x-bs32 | 33,643 | 90.06% | 84.19% ± 2.88% | 94.20% |
| ablation_training | completed | star | baseline-lr0.3x-bs32 | 33,643 | 82.52% | 76.40% ± 2.54% | 88.92% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 88.64% | 83.52% | 83.64% | 79.18% | – | – | – |
| ablation_training | ablation_training | 91.38% | 88.29% | 85.88% | 82.76% | +2.74 | +2.74 | – |
| ablation_training | ablation_training | 90.06% | 87.20% | 84.19% | 81.58% | -1.32 | +1.42 | – |
| ablation_training | ablation_training | 82.52% | 77.71% | 76.40% | 73.33% | -7.54 | -6.11 | – |

Agent decisions:

1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 1/3: topology=star, aggregation=fedavg, sync_mode=semi_sync, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 2/3: topology=star, aggregation=trimmed_mean, sync_mode=semi_sync, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 3/3: topology=star, aggregation=fedavg, sync_mode=semi_sync, lr_factor=0.3, batch_size=32.
1. finish_workflow chosen by policy_bo_tpe: 3 of 3 configurations trained (bo_tpe).

Model left on every worker: ablation_training (worker1), global val 95.36%, test 89.84%, installed.

### Seed 17 (run `17cff2bf-112c-4e5c-a0f7-e8b276868c5d`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 33,643 | 85.62% | 80.79% ± 2.76% | 90.54% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 33,643 | 96.61% | 92.75% ± 0.00% | 97.41% |
| ablation_training | completed | mesh | baseline-lr0.3x-bs32 | 33,643 | 91.74% | 84.43% ± 0.00% | 92.81% |
| ablation_training | completed | star | baseline-lr1x-bs32 | 33,643 | 68.95% | 64.68% ± 11.33% | 88.08% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 85.62% | 79.16% | 80.79% | 75.51% | – | – | – |
| ablation_training | ablation_training | 96.61% | 96.61% | 92.75% | 92.75% | +10.99 | +10.99 | – |
| ablation_training | ablation_training | 91.74% | 91.74% | 84.43% | 84.43% | -4.87 | +6.11 | – |
| ablation_training | ablation_training | 68.95% | 41.55% | 64.68% | 41.27% | -22.78 | -16.67 | – |

Agent decisions:

1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 1/3: topology=mesh, aggregation=fedavg, sync_mode=sync, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 2/3: topology=mesh, aggregation=trimmed_mean, sync_mode=sync, lr_factor=0.3, batch_size=32.
1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 3/3: topology=star, aggregation=metropolis, sync_mode=async, lr_factor=1.0, batch_size=32.
1. finish_workflow chosen by policy_bo_tpe: 3 of 3 configurations trained (bo_tpe).

Model left on every worker: ablation_training (worker1), global val 96.61%, test 92.75%, installed.

### Seed 42 (run `f9c29b92-2ec9-49f9-af89-9e9a37252668`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 33,643 | 87.61% | 83.15% ± 4.09% | 93.46% |
| ablation_training | completed | bidirectional_ring | baseline-lr1x-bs32 | 33,643 | 88.27% | 83.51% ± 2.59% | 95.83% |
| ablation_training | completed | star | baseline-lr3x-bs32 | 33,643 | 67.07% | 62.89% ± 10.39% | 87.18% |
| ablation_training | completed | bidirectional_ring | baseline-lr0.3x-bs32 | 33,643 | 84.16% | 77.08% ± 1.72% | 92.65% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 87.61% | 81.20% | 83.15% | 76.75% | – | – | – |
| ablation_training | ablation_training | 88.27% | 84.77% | 83.51% | 79.92% | +0.65 | +0.65 | – |
| ablation_training | ablation_training | 67.07% | 40.55% | 62.89% | 39.91% | -21.19 | -20.54 | – |
| ablation_training | ablation_training | 84.16% | 82.30% | 77.08% | 74.30% | +17.08 | -3.46 | – |

Agent decisions:

1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 1/3: topology=bidirectional_ring, aggregation=metropolis, sync_mode=semi_sync, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 2/3: topology=star, aggregation=metropolis, sync_mode=async, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 3/3: topology=bidirectional_ring, aggregation=uniform, sync_mode=sync, lr_factor=0.3, batch_size=32.
1. finish_workflow chosen by policy_bo_tpe: 3 of 3 configurations trained (bo_tpe).

Model left on every worker: ablation_training (worker8), global val 91.63%, test 85.41%, installed.
