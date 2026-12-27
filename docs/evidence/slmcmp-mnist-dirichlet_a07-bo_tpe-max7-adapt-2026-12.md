# Agentic end-to-end supervisor runs: MNIST, 3 seeds

Generated 2026-12-26 15:23 UTC by `scripts/paper_campaign.py`.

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
| dataset_split | dirichlet_a07 |
| rounds | 5 |
| local_epochs | 3 |
| measure_each_step | True |
| decision_policy | bo_tpe |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 94.78% ± 1.45 |
| Best model test accuracy | 97.23% ± 1.25 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 98.15% ± 0.48 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 95.17% | ablation_training | bidirectional_ring | 32,794 | 95.62% ± 1.36% | n/a | 0 / 0 / 0 | 0.36 h |
| 17 | completed | 92.84% | ablation_training | mesh | 32,794 | 98.66% ± 0.00% | n/a | 0 / 0 / 0 | 0.35 h |
| 42 | completed | 96.33% | ablation_training | chain | 32,794 | 97.40% ± 0.83% | n/a | 0 / 0 / 0 | 0.33 h |

### Seed 2026 (run `3a67694f-1d85-4ea9-8e20-29f2670c2f25`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 94.62% | 95.17% ± 4.09% | 95.33% |
| ablation_training | completed | chain | baseline-lr3x-bs64 | 32,794 | 94.06% | 94.76% ± 2.89% | 94.53% |
| ablation_training | completed | bidirectional_ring | baseline-lr0.3x-bs32 | 32,794 | 94.72% | 95.54% ± 0.89% | 97.78% |
| ablation_training | completed | bidirectional_ring | baseline-lr0.3x-bs32 | 32,794 | 94.84% | 95.62% ± 1.36% | 97.76% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 94.62% | 87.13% | 95.17% | 87.70% | – | – | – |
| ablation_training | ablation_training | 94.06% | 88.43% | 94.76% | 88.82% | -0.56 | -0.56 | – |
| ablation_training | ablation_training | 94.72% | 93.05% | 95.54% | 93.79% | +0.66 | +0.09 | – |
| ablation_training | ablation_training | 94.84% | 92.68% | 95.62% | 93.01% | +0.12 | +0.22 | – |

Agent decisions:

1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 1/3: topology=chain, aggregation=fedavg, sync_mode=async, lr_factor=3.0, batch_size=64.
1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 2/3: topology=bidirectional_ring, aggregation=trimmed_mean, sync_mode=sync, lr_factor=0.3, batch_size=32.
1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 3/3: topology=bidirectional_ring, aggregation=trimmed_mean, sync_mode=semi_sync, lr_factor=0.3, batch_size=32.
1. finish_workflow chosen by policy_bo_tpe: 3 of 3 configurations trained (bo_tpe).

Model left on every worker: ablation_training (worker1), global val 97.03%, test 97.50%, installed.

### Seed 17 (run `a70b3ca5-b3ac-41d2-80cc-e5e648e935fe`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 92.88% | 92.84% ± 4.96% | 97.27% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 32,794 | 98.63% | 98.72% ± 0.00% | 98.67% |
| ablation_training | completed | mesh | baseline-lr0.3x-bs64 | 32,794 | 97.87% | 97.90% ± 0.00% | 97.96% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 32,794 | 98.70% | 98.66% ± 0.00% | 98.72% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 92.88% | 86.65% | 92.84% | 86.78% | – | – | – |
| ablation_training | ablation_training | 98.63% | 98.63% | 98.72% | 98.72% | +5.76 | +5.76 | – |
| ablation_training | ablation_training | 97.87% | 97.87% | 97.90% | 97.90% | -0.77 | +4.99 | – |
| ablation_training | ablation_training | 98.70% | 98.70% | 98.66% | 98.66% | +0.83 | +5.82 | – |

Agent decisions:

1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 1/3: topology=mesh, aggregation=fedavg, sync_mode=semi_sync, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 2/3: topology=mesh, aggregation=metropolis, sync_mode=sync, lr_factor=0.3, batch_size=64.
1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 3/3: topology=mesh, aggregation=trimmed_mean, sync_mode=semi_sync, lr_factor=1.0, batch_size=32.
1. finish_workflow chosen by policy_bo_tpe: 3 of 3 configurations trained (bo_tpe).

Model left on every worker: ablation_training (worker1), global val 98.70%, test 98.66%, installed.

### Seed 42 (run `358ebc20-31cc-46b5-91bb-bb0ede39360f`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 96.11% | 96.33% ± 1.91% | 97.23% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs32 | 32,794 | 96.59% | 96.70% ± 1.04% | 97.53% |
| ablation_training | completed | star | baseline-lr3x-bs64 | 32,794 | 96.45% | 96.51% ± 0.83% | 97.07% |
| ablation_training | completed | chain | baseline-lr1x-bs32 | 32,794 | 97.28% | 97.40% ± 0.83% | 97.55% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 96.11% | 90.73% | 96.33% | 91.50% | – | – | – |
| ablation_training | ablation_training | 96.59% | 93.93% | 96.70% | 94.57% | +0.48 | +0.48 | – |
| ablation_training | ablation_training | 96.45% | 95.55% | 96.51% | 95.70% | -0.14 | +0.34 | – |
| ablation_training | ablation_training | 97.28% | 96.12% | 97.40% | 95.96% | +0.84 | +1.18 | – |

Agent decisions:

1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 1/3: topology=directed_ring, aggregation=fedavg, sync_mode=sync, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 2/3: topology=star, aggregation=trimmed_mean, sync_mode=sync, lr_factor=3.0, batch_size=64.
1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 3/3: topology=chain, aggregation=fedavg, sync_mode=sync, lr_factor=1.0, batch_size=32.
1. finish_workflow chosen by policy_bo_tpe: 3 of 3 configurations trained (bo_tpe).

Model left on every worker: ablation_training (worker6), global val 98.12%, test 98.28%, installed.
