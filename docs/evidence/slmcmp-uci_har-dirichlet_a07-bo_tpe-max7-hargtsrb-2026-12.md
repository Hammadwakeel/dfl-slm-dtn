# Agentic end-to-end supervisor runs: UCI_HAR, 3 seeds

Generated 2026-12-28 17:23 UTC by `scripts/paper_campaign.py`.

Each seed is one independent run of the autonomous supervisor on the real
8-Jetson cluster. The on-device SLM (Qwen3.5 4B on the master Jetson) chooses
every improvement step from the allowed tools; fixed rules only start the
baseline, compress a model that met the target and stop the run. Accuracy is
the coordinator's global evaluation of every worker's model on the official
test split (mean over the 8 workers); decisions use the global validation split.

## Goal

| Setting | Value |
|---|---|
| dataset | uci_har |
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
| Baseline test accuracy | 88.52% ± 1.26 |
| Best model test accuracy | 91.33% ± 0.75 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 91.97% ± 0.46 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 89.90% | ablation_training | mesh | 28,294 | 92.26% ± 0.00% | n/a | 0 / 0 / 0 | 0.15 h |
| 17 | completed | 86.85% | ablation_training | mesh | 28,294 | 91.31% ± 0.00% | n/a | 0 / 0 / 0 | 0.14 h |
| 42 | completed | 88.82% | ablation_training | chain | 28,294 | 90.42% ± 1.38% | n/a | 0 / 0 / 0 | 0.10 h |

### Seed 2026 (run `c1fafb64-3f21-4105-964e-1b4865d61131`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,294 | 94.19% | 89.90% ± 1.91% | 96.32% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 28,294 | 95.65% | 92.53% ± 0.00% | 95.41% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 28,294 | 95.79% | 92.40% ± 0.00% | 95.30% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 28,294 | 95.92% | 92.26% ± 0.00% | 95.36% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 94.19% | 89.13% | 89.90% | 85.54% | – | – | – |
| ablation_training | ablation_training | 95.65% | 95.65% | 92.53% | 92.53% | +1.46 | +1.46 | – |
| ablation_training | ablation_training | 95.79% | 95.79% | 92.40% | 92.40% | +0.14 | +1.60 | – |
| ablation_training | ablation_training | 95.92% | 95.92% | 92.26% | 92.26% | +0.14 | +1.73 | – |

Agent decisions:

1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 1/3: topology=mesh, aggregation=fedavg, sync_mode=semi_sync, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 2/3: topology=mesh, aggregation=trimmed_mean, sync_mode=semi_sync, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 3/3: topology=mesh, aggregation=trimmed_mean, sync_mode=async, lr_factor=1.0, batch_size=32.
1. finish_workflow chosen by policy_bo_tpe: 3 of 3 configurations trained (bo_tpe).

Model left on every worker: ablation_training (worker1), global val 95.92%, test 92.26%, installed.

### Seed 17 (run `6035839b-842a-4bd9-910d-64c4dc86d87a`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,294 | 91.29% | 86.85% ± 3.22% | 96.06% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 28,294 | 95.92% | 91.31% ± 0.00% | 96.25% |
| ablation_training | completed | mesh | baseline-lr3x-bs32 | 28,294 | 95.65% | 92.16% ± 0.00% | 95.42% |
| ablation_training | completed | mesh | baseline-lr1x-bs64 | 28,294 | 95.38% | 89.82% ± 0.00% | 94.84% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 91.29% | 85.05% | 86.85% | 82.69% | – | – | – |
| ablation_training | ablation_training | 95.92% | 95.92% | 91.31% | 91.31% | +4.64 | +4.64 | – |
| ablation_training | ablation_training | 95.65% | 95.65% | 92.16% | 92.16% | -0.27 | +4.36 | – |
| ablation_training | ablation_training | 95.38% | 95.38% | 89.82% | 89.82% | -0.27 | +4.09 | – |

Agent decisions:

1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 1/3: topology=mesh, aggregation=fedavg, sync_mode=async, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 2/3: topology=mesh, aggregation=fedavg, sync_mode=async, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 3/3: topology=mesh, aggregation=fedavg, sync_mode=async, lr_factor=1.0, batch_size=64.
1. finish_workflow chosen by policy_bo_tpe: 3 of 3 configurations trained (bo_tpe).

Model left on every worker: ablation_training (worker1), global val 95.92%, test 91.31%, installed.

### Seed 42 (run `cf9fa621-aa93-400a-8bb7-5b93a22a2146`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,294 | 92.15% | 88.82% ± 3.84% | 96.06% |
| ablation_training | completed | chain | baseline-lr0.3x-bs32 | 28,294 | 94.68% | 90.42% ± 1.38% | 96.01% |
| ablation_training | completed | bidirectional_ring | baseline-lr3x-bs32 | 28,294 | 92.95% | 88.90% ± 2.59% | 94.15% |
| ablation_training | completed | star | baseline-lr0.3x-bs32 | 28,294 | 94.31% | 91.32% ± 1.34% | 95.41% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 92.15% | 87.50% | 88.82% | 82.42% | – | – | – |
| ablation_training | ablation_training | 94.68% | 92.66% | 90.42% | 88.80% | +2.53 | +2.53 | – |
| ablation_training | ablation_training | 92.95% | 88.59% | 88.90% | 83.47% | -1.73 | +0.80 | – |
| ablation_training | ablation_training | 94.31% | 93.21% | 91.32% | 88.97% | +1.36 | +2.16 | – |

Agent decisions:

1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 1/3: topology=chain, aggregation=fedavg, sync_mode=async, lr_factor=0.3, batch_size=32.
1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 2/3: topology=bidirectional_ring, aggregation=metropolis, sync_mode=async, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 3/3: topology=star, aggregation=fedavg, sync_mode=async, lr_factor=0.3, batch_size=32.
1. finish_workflow chosen by policy_bo_tpe: 3 of 3 configurations trained (bo_tpe).

Model left on every worker: ablation_training (worker5), global val 95.79%, test 92.33%, installed.
