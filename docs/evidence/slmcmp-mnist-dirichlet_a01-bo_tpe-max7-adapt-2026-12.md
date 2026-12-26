# Agentic end-to-end supervisor runs: MNIST, 3 seeds

Generated 2026-12-25 12:57 UTC by `scripts/paper_campaign.py`.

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
| dataset_split | dirichlet_a01 |
| rounds | 5 |
| local_epochs | 3 |
| measure_each_step | True |
| decision_policy | bo_tpe |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 53.11% ± 5.32 |
| Best model test accuracy | 75.65% ± 12.25 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 78.05% ± 9.27 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 58.28% | ablation_training | mesh | 32,794 | 89.76% ± 0.00% | n/a | 0 / 0 / 0 | 0.26 h |
| 17 | completed | 45.78% | ablation_training | mesh | 32,794 | 77.30% ± 0.00% | n/a | 0 / 0 / 0 | 0.38 h |
| 42 | completed | 55.26% | ablation_training | chain | 32,794 | 59.89% ± 4.60% | n/a | 0 / 0 / 0 | 0.50 h |

### Seed 2026 (run `56be045a-392c-442c-ab1a-96fb6babbe5a`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 57.68% | 58.28% ± 6.51% | 74.49% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs64 | 32,794 | 60.92% | 61.43% ± 5.79% | 77.38% |
| ablation_training | completed | mesh | baseline-lr0.3x-bs64 | 32,794 | 88.71% | 89.76% ± 0.00% | 90.81% |
| ablation_training | completed | star | baseline-lr0.3x-bs64 | 32,794 | 72.79% | 73.09% ± 6.55% | 93.88% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 57.68% | 45.39% | 58.28% | 45.69% | – | – | – |
| ablation_training | ablation_training | 60.92% | 53.21% | 61.43% | 54.19% | +3.24 | +3.24 | – |
| ablation_training | ablation_training | 88.71% | 88.71% | 89.76% | 89.76% | +27.80 | +31.03 | – |
| ablation_training | ablation_training | 72.79% | 61.21% | 73.09% | 60.36% | -15.92 | +15.11 | – |

Agent decisions:

1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 1/3: topology=directed_ring, aggregation=fedavg, sync_mode=semi_sync, lr_factor=1.0, batch_size=64.
1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 2/3: topology=mesh, aggregation=uniform, sync_mode=sync, lr_factor=0.3, batch_size=64.
1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 3/3: topology=star, aggregation=uniform, sync_mode=sync, lr_factor=0.3, batch_size=64.
1. finish_workflow chosen by policy_bo_tpe: 3 of 3 configurations trained (bo_tpe).

Model left on every worker: ablation_training (worker1), global val 88.71%, test 89.76%, installed.

### Seed 17 (run `32828b4a-86e4-4274-acdd-dd76b7788e17`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 45.73% | 45.78% ± 6.42% | 64.94% |
| ablation_training | completed | mesh | baseline-lr3x-bs32 | 32,794 | 77.55% | 77.30% ± 0.00% | 76.77% |
| ablation_training | completed | mesh | baseline-lr3x-bs64 | 32,794 | 69.78% | 69.48% ± 0.00% | 70.99% |
| ablation_training | completed | mesh | baseline-lr3x-bs32 | 32,794 | 76.56% | 76.05% ± 0.00% | 76.31% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 45.73% | 37.51% | 45.78% | 37.29% | – | – | – |
| ablation_training | ablation_training | 77.55% | 77.55% | 77.30% | 77.30% | +31.82 | +31.82 | – |
| ablation_training | ablation_training | 69.78% | 69.78% | 69.48% | 69.48% | -7.77 | +24.05 | – |
| ablation_training | ablation_training | 76.56% | 76.56% | 76.05% | 76.05% | +6.78 | +30.84 | – |

Agent decisions:

1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 1/3: topology=mesh, aggregation=fedavg, sync_mode=semi_sync, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 2/3: topology=mesh, aggregation=metropolis, sync_mode=semi_sync, lr_factor=3.0, batch_size=64.
1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 3/3: topology=mesh, aggregation=fedavg, sync_mode=sync, lr_factor=3.0, batch_size=32.
1. finish_workflow chosen by policy_bo_tpe: 3 of 3 configurations trained (bo_tpe).

Model left on every worker: ablation_training (worker1), global val 77.55%, test 77.30%, installed.

### Seed 42 (run `535e1fe9-cbb3-41c7-b6ea-ce951117cd7e`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 55.04% | 55.26% ± 5.97% | 78.75% |
| ablation_training | completed | directed_ring | baseline-lr3x-bs64 | 32,794 | 37.34% | 37.45% ± 17.30% | 65.92% |
| ablation_training | completed | chain | baseline-lr1x-bs32 | 32,794 | 56.19% | 56.45% ± 6.12% | 66.02% |
| ablation_training | completed | chain | baseline-lr1x-bs32 | 32,794 | 59.76% | 59.89% ± 4.60% | 82.71% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 55.04% | 39.77% | 55.26% | 39.69% | – | – | – |
| ablation_training | ablation_training | 37.34% | 11.52% | 37.45% | 11.58% | -17.70 | -17.70 | – |
| ablation_training | ablation_training | 56.19% | 40.29% | 56.45% | 41.38% | +18.86 | +1.16 | – |
| ablation_training | ablation_training | 59.76% | 49.89% | 59.89% | 49.84% | +3.57 | +4.72 | – |

Agent decisions:

1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 1/3: topology=directed_ring, aggregation=metropolis, sync_mode=async, lr_factor=3.0, batch_size=64.
1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 2/3: topology=chain, aggregation=fedavg, sync_mode=semi_sync, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 3/3: topology=chain, aggregation=uniform, sync_mode=semi_sync, lr_factor=1.0, batch_size=32.
1. finish_workflow chosen by policy_bo_tpe: 3 of 3 configurations trained (bo_tpe).

Model left on every worker: ablation_training (worker3), global val 65.79%, test 67.09%, installed.
