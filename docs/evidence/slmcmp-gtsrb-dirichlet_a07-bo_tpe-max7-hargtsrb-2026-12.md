# Agentic end-to-end supervisor runs: GTSRB, 3 seeds

Generated 2026-12-29 19:19 UTC by `scripts/paper_campaign.py`.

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
| dataset_split | dirichlet_a07 |
| rounds | 15 |
| local_epochs | 5 |
| measure_each_step | True |
| decision_policy | bo_tpe |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 86.08% ± 0.50 |
| Best model test accuracy | 92.70% ± 0.87 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 92.70% ± 0.87 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 86.54% | ablation_training | mesh | 33,643 | 93.56% ± 0.00% | n/a | 0 / 0 / 0 | 0.38 h |
| 17 | completed | 86.32% | ablation_training | mesh | 33,643 | 93.03% ± 0.00% | n/a | 0 / 0 / 0 | 0.34 h |
| 42 | completed | 85.39% | ablation_training | mesh | 33,643 | 91.51% ± 0.00% | n/a | 0 / 0 / 0 | 0.34 h |

### Seed 2026 (run `be881e3e-a1a3-4b88-9c63-ea4e65233ad9`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 33,643 | 91.30% | 86.54% ± 1.89% | 94.14% |
| ablation_training | completed | star | baseline-lr0.3x-bs32 | 33,643 | 83.26% | 76.54% ± 2.75% | 90.17% |
| ablation_training | completed | mesh | baseline-lr3x-bs32 | 33,643 | 98.55% | 93.56% ± 0.00% | 98.58% |
| ablation_training | completed | bidirectional_ring | baseline-lr3x-bs32 | 33,643 | 82.62% | 77.09% ± 2.05% | 93.11% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 91.30% | 87.12% | 86.54% | 83.29% | – | – | – |
| ablation_training | ablation_training | 83.26% | 79.19% | 76.54% | 72.54% | -8.04 | -8.04 | – |
| ablation_training | ablation_training | 98.55% | 98.55% | 93.56% | 93.56% | +15.29 | +7.25 | – |
| ablation_training | ablation_training | 82.62% | 80.03% | 77.09% | 73.88% | -15.93 | -8.68 | – |

Agent decisions:

1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 1/3: topology=star, aggregation=fedavg, sync_mode=async, lr_factor=0.3, batch_size=32.
1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 2/3: topology=mesh, aggregation=trimmed_mean, sync_mode=semi_sync, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 3/3: topology=bidirectional_ring, aggregation=trimmed_mean, sync_mode=sync, lr_factor=3.0, batch_size=32.
1. finish_workflow chosen by policy_bo_tpe: 3 of 3 configurations trained (bo_tpe).

Model left on every worker: ablation_training (worker1), global val 98.55%, test 93.56%, installed.

### Seed 17 (run `09da4a60-111b-469a-b483-9235593cc22a`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 33,643 | 91.18% | 86.32% ± 2.69% | 94.18% |
| ablation_training | completed | chain | baseline-lr1x-bs32 | 33,643 | 85.78% | 80.43% ± 2.02% | 95.33% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs32 | 33,643 | 89.38% | 84.91% ± 3.16% | 92.49% |
| ablation_training | completed | mesh | baseline-lr3x-bs32 | 33,643 | 98.04% | 93.03% ± 0.00% | 98.09% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 91.18% | 86.81% | 86.32% | 82.16% | – | – | – |
| ablation_training | ablation_training | 85.78% | 83.04% | 80.43% | 76.91% | -5.39 | -5.39 | – |
| ablation_training | ablation_training | 89.38% | 85.51% | 84.91% | 79.92% | +3.60 | -1.79 | – |
| ablation_training | ablation_training | 98.04% | 98.04% | 93.03% | 93.03% | +8.65 | +6.86 | – |

Agent decisions:

1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 1/3: topology=chain, aggregation=trimmed_mean, sync_mode=async, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 2/3: topology=directed_ring, aggregation=fedavg, sync_mode=async, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 3/3: topology=mesh, aggregation=uniform, sync_mode=semi_sync, lr_factor=3.0, batch_size=32.
1. finish_workflow chosen by policy_bo_tpe: 3 of 3 configurations trained (bo_tpe).

Model left on every worker: ablation_training (worker1), global val 98.04%, test 93.03%, installed.

### Seed 42 (run `1f147ff9-f84f-4649-ba87-afe311fcae9e`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 33,643 | 90.84% | 85.39% ± 1.62% | 95.01% |
| ablation_training | completed | chain | baseline-lr1x-bs32 | 33,643 | 90.71% | 86.48% ± 1.42% | 95.32% |
| ablation_training | completed | bidirectional_ring | baseline-lr0.3x-bs32 | 33,643 | 82.77% | 76.96% ± 4.07% | 90.30% |
| ablation_training | completed | mesh | baseline-lr3x-bs32 | 33,643 | 97.30% | 91.51% ± 0.00% | 98.05% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 90.84% | 88.57% | 85.39% | 83.33% | – | – | – |
| ablation_training | ablation_training | 90.71% | 88.80% | 86.48% | 83.28% | -0.13 | -0.13 | – |
| ablation_training | ablation_training | 82.77% | 72.02% | 76.96% | 67.05% | -7.94 | -8.07 | – |
| ablation_training | ablation_training | 97.30% | 97.30% | 91.51% | 91.51% | +14.53 | +6.46 | – |

Agent decisions:

1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 1/3: topology=chain, aggregation=fedavg, sync_mode=semi_sync, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 2/3: topology=bidirectional_ring, aggregation=metropolis, sync_mode=async, lr_factor=0.3, batch_size=32.
1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 3/3: topology=mesh, aggregation=uniform, sync_mode=sync, lr_factor=3.0, batch_size=32.
1. finish_workflow chosen by policy_bo_tpe: 3 of 3 configurations trained (bo_tpe).

Model left on every worker: ablation_training (worker1), global val 97.30%, test 91.51%, installed.
