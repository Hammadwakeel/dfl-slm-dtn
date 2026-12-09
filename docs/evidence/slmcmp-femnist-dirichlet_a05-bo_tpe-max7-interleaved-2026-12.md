# Agentic end-to-end supervisor runs: FEMNIST, 3 seeds

Generated 2026-12-09 07:36 UTC by `scripts/paper_campaign.py`.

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
| dataset_split | dirichlet_a05 |
| rounds | 15 |
| local_epochs | 5 |
| measure_each_step | True |
| decision_policy | bo_tpe |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 68.85% ± 1.26 |
| Best model test accuracy | 75.10% ± 5.08 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 75.90% ± 3.95 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 67.92% | Baseline | directed_ring | 35,518 | 67.92% ± 1.47% | n/a | 0 / 0 / 0 | 0.48 h |
| 17 | completed | 70.62% | ablation_training | mesh | 35,518 | 78.64% ± 0.00% | n/a | 0 / 0 / 0 | 0.45 h |
| 42 | completed | 68.01% | ablation_training | mesh | 35,518 | 78.75% ± 0.00% | n/a | 0 / 0 / 0 | 0.43 h |

### Seed 2026 (run `f7120727-40ce-49ee-917d-b0455fdb8d43`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 68.23% | 67.92% ± 1.47% | 76.89% |
| ablation_training | completed | directed_ring | baseline-lr0.3x-bs32 | 35,518 | 67.86% | 67.61% ± 2.06% | 75.73% |
| ablation_training | completed | chain | baseline-lr1x-bs32 | 35,518 | 63.22% | 62.66% ± 6.46% | 76.86% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs64 | 35,518 | 66.82% | 66.18% ± 2.89% | 75.13% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 68.23% | 65.74% | 67.92% | 65.49% | – | – | – |
| ablation_training | ablation_training | 67.86% | 62.91% | 67.61% | 63.44% | -0.37 | -0.37 | – |
| ablation_training | ablation_training | 63.22% | 47.41% | 62.66% | 46.59% | -4.64 | -5.01 | – |
| ablation_training | ablation_training | 66.82% | 60.98% | 66.18% | 60.54% | +3.59 | -1.41 | – |

Agent decisions:

1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 1/3: topology=directed_ring, aggregation=fedavg, sync_mode=semi_sync, lr_factor=0.3, batch_size=32.
1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 2/3: topology=chain, aggregation=trimmed_mean, sync_mode=sync, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 3/3: topology=directed_ring, aggregation=fedavg, sync_mode=semi_sync, lr_factor=1.0, batch_size=64.
1. finish_workflow chosen by policy_bo_tpe: 3 of 3 configurations trained (bo_tpe).

Model left on every worker: Baseline (worker5), global val 70.56%, test 70.32%, installed.

### Seed 17 (run `2ae1cf28-e2c9-474b-96eb-66023bdd51d3`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 70.84% | 70.62% ± 2.22% | 75.55% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs32 | 35,518 | 70.40% | 70.05% ± 2.31% | 76.24% |
| ablation_training | completed | mesh | baseline-lr0.3x-bs64 | 35,518 | 77.81% | 78.23% ± 0.00% | 77.42% |
| ablation_training | completed | mesh | baseline-lr0.3x-bs64 | 35,518 | 78.23% | 78.64% ± 0.00% | 78.15% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 70.84% | 67.68% | 70.62% | 67.08% | – | – | – |
| ablation_training | ablation_training | 70.40% | 64.94% | 70.05% | 64.64% | -0.45 | -0.45 | – |
| ablation_training | ablation_training | 77.81% | 77.81% | 78.23% | 78.23% | +7.42 | +6.97 | – |
| ablation_training | ablation_training | 78.23% | 78.23% | 78.64% | 78.64% | +0.42 | +7.39 | – |

Agent decisions:

1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 1/3: topology=directed_ring, aggregation=fedavg, sync_mode=sync, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 2/3: topology=mesh, aggregation=fedavg, sync_mode=semi_sync, lr_factor=0.3, batch_size=64.
1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 3/3: topology=mesh, aggregation=metropolis, sync_mode=semi_sync, lr_factor=0.3, batch_size=64.
1. finish_workflow chosen by policy_bo_tpe: 3 of 3 configurations trained (bo_tpe).

Model left on every worker: ablation_training (worker1), global val 78.23%, test 78.64%, installed.

### Seed 42 (run `fad040f1-a3a8-4cb3-aa9f-30a099610c21`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 68.31% | 68.01% ± 3.84% | 77.21% |
| ablation_training | completed | star | baseline-lr0.3x-bs32 | 35,518 | 72.34% | 71.69% ± 1.78% | 79.35% |
| ablation_training | completed | star | baseline-lr0.3x-bs64 | 35,518 | 71.57% | 70.89% ± 2.20% | 79.53% |
| ablation_training | completed | mesh | baseline-lr0.3x-bs32 | 35,518 | 79.83% | 78.75% ± 0.00% | 77.81% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 68.31% | 61.58% | 68.01% | 60.92% | – | – | – |
| ablation_training | ablation_training | 72.34% | 70.58% | 71.69% | 70.11% | +4.03 | +4.03 | – |
| ablation_training | ablation_training | 71.57% | 69.64% | 70.89% | 68.59% | -0.77 | +3.26 | – |
| ablation_training | ablation_training | 79.83% | 79.83% | 78.75% | 78.75% | +8.26 | +11.52 | – |

Agent decisions:

1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 1/3: topology=star, aggregation=fedavg, sync_mode=semi_sync, lr_factor=0.3, batch_size=32.
1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 2/3: topology=star, aggregation=fedavg, sync_mode=semi_sync, lr_factor=0.3, batch_size=64.
1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 3/3: topology=mesh, aggregation=trimmed_mean, sync_mode=sync, lr_factor=0.3, batch_size=32.
1. finish_workflow chosen by policy_bo_tpe: 3 of 3 configurations trained (bo_tpe).

Model left on every worker: ablation_training (worker1), global val 79.83%, test 78.75%, installed.
