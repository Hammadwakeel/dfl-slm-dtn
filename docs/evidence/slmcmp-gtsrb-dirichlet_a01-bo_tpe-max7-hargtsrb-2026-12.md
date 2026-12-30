# Agentic end-to-end supervisor runs: GTSRB, 3 seeds

Generated 2026-12-30 01:31 UTC by `scripts/paper_campaign.py`.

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
| dataset_split | dirichlet_a01 |
| rounds | 15 |
| local_epochs | 5 |
| measure_each_step | True |
| decision_policy | bo_tpe |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 47.08% ± 2.65 |
| Best model test accuracy | 65.38% ± 11.80 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 67.67% ± 8.85 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 47.96% | ablation_training | mesh | 33,643 | 78.37% ± 0.00% | n/a | 0 / 0 / 0 | 0.47 h |
| 17 | completed | 49.80% | Baseline | directed_ring | 33,643 | 49.80% ± 3.32% | n/a | 0 / 0 / 0 | 0.48 h |
| 42 | completed | 43.49% | ablation_training | mesh | 33,643 | 67.97% ± 0.00% | n/a | 0 / 0 / 0 | 0.44 h |

### Seed 2026 (run `d446e2c9-0ade-48b0-8d59-351c41ae818d`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 33,643 | 51.13% | 47.96% ± 9.31% | 56.06% |
| ablation_training | completed | chain | baseline-lr1x-bs32 | 33,643 | 44.27% | 41.53% ± 11.42% | 82.36% |
| ablation_training | completed | mesh | baseline-lr3x-bs32 | 33,643 | 83.83% | 78.37% ± 0.00% | 81.08% |
| ablation_training | completed | mesh | baseline-lr0.3x-bs32 | 33,643 | 74.96% | 66.37% ± 0.00% | 71.30% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 51.13% | 33.00% | 47.96% | 28.79% | – | – | – |
| ablation_training | ablation_training | 44.27% | 22.19% | 41.53% | 20.86% | -6.86 | -6.86 | – |
| ablation_training | ablation_training | 83.83% | 83.83% | 78.37% | 78.37% | +39.56 | +32.70 | – |
| ablation_training | ablation_training | 74.96% | 74.96% | 66.37% | 66.37% | -8.88 | +23.83 | – |

Agent decisions:

1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 1/3: topology=chain, aggregation=fedavg, sync_mode=async, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 2/3: topology=mesh, aggregation=metropolis, sync_mode=semi_sync, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 3/3: topology=mesh, aggregation=uniform, sync_mode=sync, lr_factor=0.3, batch_size=32.
1. finish_workflow chosen by policy_bo_tpe: 3 of 3 configurations trained (bo_tpe).

Model left on every worker: ablation_training (worker1), global val 83.83%, test 78.37%, installed.

### Seed 17 (run `ce3fa73c-cb5e-42ff-a285-c9c4781f696a`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 33,643 | 52.34% | 49.80% ± 3.32% | 63.48% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs32 | 33,643 | 44.99% | 42.08% ± 4.07% | 72.24% |
| ablation_training | completed | chain | baseline-lr0.3x-bs32 | 33,643 | 48.43% | 45.41% ± 5.88% | 76.84% |
| ablation_training | completed | directed_ring | baseline-lr3x-bs32 | 33,643 | 48.08% | 46.00% ± 4.22% | 65.18% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 52.34% | 47.51% | 49.80% | 44.77% | – | – | – |
| ablation_training | ablation_training | 44.99% | 39.05% | 42.08% | 36.29% | -7.34 | -7.34 | – |
| ablation_training | ablation_training | 48.43% | 38.61% | 45.41% | 35.55% | +3.44 | -3.90 | – |
| ablation_training | ablation_training | 48.08% | 40.75% | 46.00% | 39.63% | -0.35 | -4.25 | – |

Agent decisions:

1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 1/3: topology=directed_ring, aggregation=fedavg, sync_mode=async, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 2/3: topology=chain, aggregation=uniform, sync_mode=semi_sync, lr_factor=0.3, batch_size=32.
1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 3/3: topology=directed_ring, aggregation=metropolis, sync_mode=sync, lr_factor=3.0, batch_size=32.
1. finish_workflow chosen by policy_bo_tpe: 3 of 3 configurations trained (bo_tpe).

Model left on every worker: Baseline (worker5), global val 60.06%, test 56.69%, installed.

### Seed 42 (run `2fd59ebb-e292-4d4b-b963-4f55048fd121`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 33,643 | 44.97% | 43.49% ± 6.31% | 63.83% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 33,643 | 72.10% | 67.97% ± 0.00% | 69.89% |
| ablation_training | completed | mesh | baseline-lr0.3x-bs32 | 33,643 | 46.23% | 42.69% ± 3.51% | 54.95% |
| ablation_training | completed | bidirectional_ring | baseline-lr1x-bs32 | 33,643 | 44.54% | 41.83% ± 3.26% | 74.15% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 44.97% | 34.05% | 43.49% | 32.20% | – | – | – |
| ablation_training | ablation_training | 72.10% | 72.10% | 67.97% | 67.97% | +27.13 | +27.13 | – |
| ablation_training | ablation_training | 46.23% | 41.09% | 42.69% | 38.71% | -25.87 | +1.26 | – |
| ablation_training | ablation_training | 44.54% | 37.11% | 41.83% | 35.57% | -1.69 | -0.43 | – |

Agent decisions:

1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 1/3: topology=mesh, aggregation=fedavg, sync_mode=sync, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 2/3: topology=mesh, aggregation=uniform, sync_mode=async, lr_factor=0.3, batch_size=32.
1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 3/3: topology=bidirectional_ring, aggregation=metropolis, sync_mode=sync, lr_factor=1.0, batch_size=32.
1. finish_workflow chosen by policy_bo_tpe: 3 of 3 configurations trained (bo_tpe).

Model left on every worker: ablation_training (worker1), global val 72.10%, test 67.97%, installed.
