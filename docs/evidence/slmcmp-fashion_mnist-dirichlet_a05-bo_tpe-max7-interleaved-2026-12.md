# Agentic end-to-end supervisor runs: FASHION_MNIST, 3 seeds

Generated 2026-12-08 16:32 UTC by `scripts/paper_campaign.py`.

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
| decision_policy | bo_tpe |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 78.75% ± 0.78 |
| Best model test accuracy | 81.47% ± 1.79 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 84.44% ± 1.41 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 79.17% | ablation_training | star | 28,810 | 79.71% ± 1.92% | n/a | 0 / 0 / 0 | 0.37 h |
| 17 | completed | 79.42% | ablation_training | chain | 28,810 | 83.92% ± 1.51% | n/a | 0 / 0 / 0 | 0.31 h |
| 42 | completed | 77.65% | ablation_training | star | 28,810 | 80.78% ± 4.17% | n/a | 0 / 0 / 0 | 0.30 h |

### Seed 2026 (run `ccdff4d7-1a80-452f-9782-b5d79ae5c842`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 79.69% | 79.17% ± 1.49% | 86.91% |
| ablation_training | completed | star | baseline-lr1x-bs32 | 28,810 | 79.92% | 79.71% ± 1.92% | 87.91% |
| ablation_training | completed | star | baseline-lr0.3x-bs64 | 28,810 | 73.63% | 73.28% ± 8.44% | 89.72% |
| ablation_training | completed | star | baseline-lr3x-bs32 | 28,810 | 68.77% | 68.30% ± 13.38% | 80.06% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 79.69% | 77.75% | 79.17% | 77.35% | – | – | – |
| ablation_training | ablation_training | 79.92% | 77.02% | 79.71% | 76.77% | +0.23 | +0.23 | – |
| ablation_training | ablation_training | 73.63% | 52.27% | 73.28% | 52.03% | -6.29 | -6.06 | – |
| ablation_training | ablation_training | 68.77% | 34.03% | 68.30% | 33.43% | -4.86 | -10.92 | – |

Agent decisions:

1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 1/3: topology=star, aggregation=fedavg, sync_mode=semi_sync, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 2/3: topology=star, aggregation=metropolis, sync_mode=async, lr_factor=0.3, batch_size=64.
1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 3/3: topology=star, aggregation=fedavg, sync_mode=semi_sync, lr_factor=3.0, batch_size=32.
1. finish_workflow chosen by policy_bo_tpe: 3 of 3 configurations trained (bo_tpe).

Model left on every worker: ablation_training (worker3), global val 82.95%, test 82.70%, installed.

### Seed 17 (run `d299d466-7f3f-4548-811b-03d68ca8e76c`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 79.96% | 79.42% ± 2.03% | 81.99% |
| ablation_training | completed | chain | baseline-lr1x-bs32 | 28,810 | 84.64% | 83.92% ± 1.51% | 85.50% |
| ablation_training | completed | chain | baseline-lr3x-bs64 | 28,810 | 76.68% | 76.20% ± 2.81% | 81.11% |
| ablation_training | completed | chain | baseline-lr1x-bs32 | 28,810 | 84.29% | 83.66% ± 1.30% | 85.94% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 79.96% | 77.85% | 79.42% | 77.75% | – | – | – |
| ablation_training | ablation_training | 84.64% | 82.28% | 83.92% | 82.05% | +4.68 | +4.68 | – |
| ablation_training | ablation_training | 76.68% | 72.10% | 76.20% | 71.99% | -7.96 | -3.28 | – |
| ablation_training | ablation_training | 84.29% | 82.55% | 83.66% | 81.46% | +7.60 | +4.33 | – |

Agent decisions:

1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 1/3: topology=chain, aggregation=uniform, sync_mode=semi_sync, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 2/3: topology=chain, aggregation=uniform, sync_mode=async, lr_factor=3.0, batch_size=64.
1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 3/3: topology=chain, aggregation=uniform, sync_mode=sync, lr_factor=1.0, batch_size=32.
1. finish_workflow chosen by policy_bo_tpe: 3 of 3 configurations trained (bo_tpe).

Model left on every worker: ablation_training (worker7), global val 87.07%, test 86.15%, installed.

### Seed 42 (run `12f42d6f-45f8-4109-bce6-27046aeebbca`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 77.66% | 77.65% ± 3.88% | 86.90% |
| ablation_training | completed | directed_ring | baseline-lr0.3x-bs32 | 28,810 | 78.47% | 78.22% ± 4.56% | 87.71% |
| ablation_training | completed | star | baseline-lr0.3x-bs32 | 28,810 | 81.10% | 80.78% ± 4.17% | 89.47% |
| ablation_training | completed | star | baseline-lr3x-bs32 | 28,810 | 76.22% | 76.14% ± 5.25% | 83.45% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 77.66% | 70.37% | 77.65% | 70.51% | – | – | – |
| ablation_training | ablation_training | 78.47% | 69.82% | 78.22% | 69.49% | +0.81 | +0.81 | – |
| ablation_training | ablation_training | 81.10% | 71.80% | 80.78% | 71.32% | +2.62 | +3.44 | – |
| ablation_training | ablation_training | 76.22% | 68.43% | 76.14% | 68.51% | -4.88 | -1.44 | – |

Agent decisions:

1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 1/3: topology=directed_ring, aggregation=trimmed_mean, sync_mode=semi_sync, lr_factor=0.3, batch_size=32.
1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 2/3: topology=star, aggregation=trimmed_mean, sync_mode=semi_sync, lr_factor=0.3, batch_size=32.
1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 3/3: topology=star, aggregation=trimmed_mean, sync_mode=semi_sync, lr_factor=3.0, batch_size=32.
1. finish_workflow chosen by policy_bo_tpe: 3 of 3 configurations trained (bo_tpe).

Model left on every worker: ablation_training (worker1), global val 84.77%, test 84.46%, installed.
