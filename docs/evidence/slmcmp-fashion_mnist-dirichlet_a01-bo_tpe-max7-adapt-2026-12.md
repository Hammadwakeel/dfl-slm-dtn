# Agentic end-to-end supervisor runs: FASHION_MNIST, 3 seeds

Generated 2026-12-25 21:07 UTC by `scripts/paper_campaign.py`.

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
| dataset_split | dirichlet_a01 |
| rounds | 10 |
| local_epochs | 5 |
| measure_each_step | True |
| decision_policy | bo_tpe |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 40.28% ± 7.61 |
| Best model test accuracy | 43.53% ± 7.30 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 59.78% ± 1.65 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 30.08% | ablation_training | directed_ring | 28,810 | 35.21% ± 14.11% | n/a | 0 / 0 / 0 | 0.44 h |
| 17 | completed | 42.40% | Baseline | directed_ring | 28,810 | 42.40% ± 10.44% | n/a | 0 / 0 / 0 | 0.40 h |
| 42 | completed | 48.37% | ablation_training | star | 28,810 | 52.97% ± 4.05% | n/a | 0 / 0 / 0 | 0.42 h |

### Seed 2026 (run `ccc4315f-a195-46ce-bfe6-fc820a1b95a8`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 30.21% | 30.08% ± 10.90% | 51.58% |
| ablation_training | completed | directed_ring | baseline-lr3x-bs32 | 28,810 | 31.52% | 31.51% ± 12.49% | 61.02% |
| ablation_training | completed | bidirectional_ring | baseline-lr3x-bs32 | 28,810 | 18.46% | 18.53% ± 6.01% | 36.18% |
| ablation_training | completed | directed_ring | baseline-lr0.3x-bs64 | 28,810 | 35.47% | 35.21% ± 14.11% | 87.21% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 30.21% | 14.20% | 30.08% | 14.01% | – | – | – |
| ablation_training | ablation_training | 31.52% | 14.38% | 31.51% | 14.64% | +1.31 | +1.31 | – |
| ablation_training | ablation_training | 18.46% | 10.03% | 18.53% | 10.02% | -13.06 | -11.75 | – |
| ablation_training | ablation_training | 35.47% | 17.38% | 35.21% | 17.01% | +17.01 | +5.26 | – |

Agent decisions:

1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 1/3: topology=directed_ring, aggregation=metropolis, sync_mode=semi_sync, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 2/3: topology=bidirectional_ring, aggregation=uniform, sync_mode=sync, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 3/3: topology=directed_ring, aggregation=trimmed_mean, sync_mode=async, lr_factor=0.3, batch_size=64.
1. finish_workflow chosen by policy_bo_tpe: 3 of 3 configurations trained (bo_tpe).

Model left on every worker: ablation_training (worker3), global val 62.02%, test 62.12%, installed.

### Seed 17 (run `f5929dbe-22f5-4523-8a83-43dd2cc6302c`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 42.52% | 42.40% ± 10.44% | 71.74% |
| ablation_training | completed | directed_ring | baseline-lr3x-bs64 | 28,810 | 40.90% | 40.58% ± 7.94% | 70.40% |
| ablation_training | completed | star | baseline-lr1x-bs32 | 28,810 | 40.53% | 39.76% ± 4.86% | 54.18% |
| ablation_training | completed | mesh | baseline-lr3x-bs32 | 28,810 | 28.20% | 28.10% ± 5.32% | 42.06% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 42.52% | 27.25% | 42.40% | 26.69% | – | – | – |
| ablation_training | ablation_training | 40.90% | 29.40% | 40.58% | 28.90% | -1.63 | -1.63 | – |
| ablation_training | ablation_training | 40.53% | 35.47% | 39.76% | 34.90% | -0.37 | -2.00 | – |
| ablation_training | ablation_training | 28.20% | 22.95% | 28.10% | 22.88% | -12.32 | -14.32 | – |

Agent decisions:

1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 1/3: topology=directed_ring, aggregation=trimmed_mean, sync_mode=sync, lr_factor=3.0, batch_size=64.
1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 2/3: topology=star, aggregation=fedavg, sync_mode=semi_sync, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 3/3: topology=mesh, aggregation=uniform, sync_mode=async, lr_factor=3.0, batch_size=32.
1. finish_workflow chosen by policy_bo_tpe: 3 of 3 configurations trained (bo_tpe).

Model left on every worker: Baseline (worker8), global val 58.70%, test 58.59%, installed.

### Seed 42 (run `7d862350-b8ce-4657-91db-7c7e74c6051d`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 48.54% | 48.37% ± 5.32% | 51.74% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs64 | 28,810 | 45.86% | 45.67% ± 6.36% | 55.22% |
| ablation_training | completed | directed_ring | baseline-lr3x-bs32 | 28,810 | 37.62% | 37.21% ± 12.45% | 37.54% |
| ablation_training | completed | star | baseline-lr1x-bs32 | 28,810 | 53.38% | 52.97% ± 4.05% | 59.52% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 48.54% | 39.18% | 48.37% | 39.41% | – | – | – |
| ablation_training | ablation_training | 45.86% | 37.12% | 45.67% | 37.07% | -2.68 | -2.68 | – |
| ablation_training | ablation_training | 37.62% | 14.95% | 37.21% | 14.49% | -8.24 | -10.92 | – |
| ablation_training | ablation_training | 53.38% | 49.13% | 52.97% | 48.35% | +15.76 | +4.84 | – |

Agent decisions:

1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 1/3: topology=directed_ring, aggregation=fedavg, sync_mode=semi_sync, lr_factor=1.0, batch_size=64.
1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 2/3: topology=directed_ring, aggregation=fedavg, sync_mode=semi_sync, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 3/3: topology=star, aggregation=uniform, sync_mode=semi_sync, lr_factor=1.0, batch_size=32.
1. finish_workflow chosen by policy_bo_tpe: 3 of 3 configurations trained (bo_tpe).

Model left on every worker: ablation_training (worker2), global val 59.00%, test 58.63%, installed.
