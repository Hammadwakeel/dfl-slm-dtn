# Agentic end-to-end supervisor runs: UCI_HAR, 3 seeds

Generated 2026-12-27 20:32 UTC by `scripts/paper_campaign.py`.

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
| dataset_split | dirichlet_a05 |
| rounds | 10 |
| local_epochs | 5 |
| measure_each_step | True |
| decision_policy | bo_tpe |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 86.46% ± 1.59 |
| Best model test accuracy | 88.21% ± 2.41 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 90.77% ± 0.78 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 85.94% | ablation_training | mesh | 28,294 | 89.72% ± 0.00% | n/a | 0 / 0 / 0 | 0.15 h |
| 17 | completed | 84.82% | Baseline | directed_ring | 28,294 | 84.82% ± 6.38% | n/a | 0 / 0 / 0 | 0.14 h |
| 42 | completed | 88.62% | ablation_training | chain | 28,294 | 90.10% ± 1.07% | n/a | 0 / 0 / 0 | 0.12 h |

### Seed 2026 (run `0e259753-e349-4a6c-adb3-49936becc32c`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,294 | 89.67% | 85.94% ± 6.81% | 92.89% |
| ablation_training | completed | star | baseline-lr3x-bs32 | 28,294 | 82.59% | 77.44% ± 7.48% | 96.39% |
| ablation_training | completed | chain | baseline-lr1x-bs64 | 28,294 | 84.53% | 80.38% ± 7.29% | 93.49% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 28,294 | 94.43% | 89.72% ± 0.00% | 95.12% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 89.67% | 73.78% | 85.94% | 69.70% | – | – | – |
| ablation_training | ablation_training | 82.59% | 69.57% | 77.44% | 66.03% | -7.08 | -7.08 | – |
| ablation_training | ablation_training | 84.53% | 73.51% | 80.38% | 69.77% | +1.94 | -5.15 | – |
| ablation_training | ablation_training | 94.43% | 94.43% | 89.72% | 89.72% | +9.90 | +4.76 | – |

Agent decisions:

1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 1/3: topology=star, aggregation=metropolis, sync_mode=async, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 2/3: topology=chain, aggregation=trimmed_mean, sync_mode=sync, lr_factor=1.0, batch_size=64.
1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 3/3: topology=mesh, aggregation=fedavg, sync_mode=semi_sync, lr_factor=1.0, batch_size=32.
1. finish_workflow chosen by policy_bo_tpe: 3 of 3 configurations trained (bo_tpe).

Model left on every worker: ablation_training (worker1), global val 94.43%, test 89.72%, installed.

### Seed 17 (run `50f96b93-38e7-448f-b3ff-a0be9bde56ad`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,294 | 90.44% | 84.82% ± 6.38% | 94.06% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs32 | 28,294 | 88.08% | 82.61% ± 2.80% | 92.85% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs32 | 28,294 | 90.01% | 85.46% ± 6.02% | 93.28% |
| ablation_training | completed | directed_ring | baseline-lr3x-bs64 | 28,294 | 90.15% | 85.76% ± 5.33% | 92.96% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 90.44% | 76.36% | 84.82% | 72.58% | – | – | – |
| ablation_training | ablation_training | 88.08% | 79.08% | 82.61% | 77.74% | -2.36 | -2.36 | – |
| ablation_training | ablation_training | 90.01% | 72.01% | 85.46% | 70.89% | +1.94 | -0.42 | – |
| ablation_training | ablation_training | 90.15% | 77.85% | 85.76% | 76.15% | +0.14 | -0.29 | – |

Agent decisions:

1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 1/3: topology=directed_ring, aggregation=trimmed_mean, sync_mode=semi_sync, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 2/3: topology=directed_ring, aggregation=fedavg, sync_mode=sync, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 3/3: topology=directed_ring, aggregation=fedavg, sync_mode=semi_sync, lr_factor=3.0, batch_size=64.
1. finish_workflow chosen by policy_bo_tpe: 3 of 3 configurations trained (bo_tpe).

Model left on every worker: Baseline (worker4), global val 96.33%, test 91.58%, installed.

### Seed 42 (run `05a24d26-b7fc-47d5-917a-aedcc18e61ba`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,294 | 92.10% | 88.62% ± 3.38% | 95.98% |
| ablation_training | completed | directed_ring | baseline-lr3x-bs64 | 28,294 | 91.12% | 87.42% ± 3.11% | 95.32% |
| ablation_training | completed | chain | baseline-lr1x-bs32 | 28,294 | 92.77% | 89.77% ± 1.81% | 93.37% |
| ablation_training | completed | chain | baseline-lr1x-bs32 | 28,294 | 93.53% | 90.10% ± 1.07% | 94.59% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 92.10% | 85.33% | 88.62% | 81.00% | – | – | – |
| ablation_training | ablation_training | 91.12% | 82.47% | 87.42% | 80.45% | -0.99 | -0.99 | – |
| ablation_training | ablation_training | 92.77% | 90.35% | 89.77% | 85.95% | +1.65 | +0.66 | – |
| ablation_training | ablation_training | 93.53% | 91.98% | 90.10% | 87.95% | +0.76 | +1.43 | – |

Agent decisions:

1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 1/3: topology=directed_ring, aggregation=trimmed_mean, sync_mode=sync, lr_factor=3.0, batch_size=64.
1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 2/3: topology=chain, aggregation=fedavg, sync_mode=semi_sync, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 3/3: topology=chain, aggregation=fedavg, sync_mode=async, lr_factor=1.0, batch_size=32.
1. finish_workflow chosen by policy_bo_tpe: 3 of 3 configurations trained (bo_tpe).

Model left on every worker: ablation_training (worker2), global val 94.97%, test 91.01%, installed.
