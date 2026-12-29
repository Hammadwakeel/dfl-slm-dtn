# Agentic end-to-end supervisor runs: UCI_HAR, 3 seeds

Generated 2026-12-29 00:15 UTC by `scripts/paper_campaign.py`.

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
| dataset_split | dirichlet_a01 |
| rounds | 10 |
| local_epochs | 5 |
| measure_each_step | True |
| decision_policy | bo_tpe |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 55.21% ± 4.43 |
| Best model test accuracy | 66.55% ± 15.09 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 76.03% ± 10.25 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 58.28% | ablation_training | mesh | 28,294 | 85.79% ± 9.46% | n/a | 0 / 0 / 0 | 0.14 h |
| 17 | completed | 48.94% | Baseline | directed_ring | 28,294 | 48.94% ± 16.16% | n/a | 0 / 0 / 0 | 0.12 h |
| 42 | completed | 58.41% | ablation_training | mesh | 28,294 | 64.91% ± 0.00% | n/a | 0 / 0 / 0 | 0.12 h |

### Seed 2026 (run `541a6046-72c6-4f9c-937d-ea09de1254b4`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,294 | 59.27% | 58.28% ± 18.94% | 77.57% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 28,294 | 83.97% | 79.78% ± 0.00% | 74.12% |
| ablation_training | completed | mesh | baseline-lr0.3x-bs32 | 28,294 | 89.27% | 85.79% ± 9.46% | 94.13% |
| ablation_training | completed | star | baseline-lr0.3x-bs32 | 28,294 | 79.14% | 76.08% ± 9.13% | 82.69% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 59.27% | 30.16% | 58.28% | 31.25% | – | – | – |
| ablation_training | ablation_training | 83.97% | 83.97% | 79.78% | 79.78% | +24.69 | +24.69 | – |
| ablation_training | ablation_training | 89.27% | 60.87% | 85.79% | 60.81% | +5.30 | +29.99 | – |
| ablation_training | ablation_training | 79.14% | 62.50% | 76.08% | 59.18% | -10.12 | +19.87 | – |

Agent decisions:

1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 1/3: topology=mesh, aggregation=fedavg, sync_mode=semi_sync, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 2/3: topology=mesh, aggregation=trimmed_mean, sync_mode=async, lr_factor=0.3, batch_size=32.
1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 3/3: topology=star, aggregation=trimmed_mean, sync_mode=async, lr_factor=0.3, batch_size=32.
1. finish_workflow chosen by policy_bo_tpe: 3 of 3 configurations trained (bo_tpe).

Model left on every worker: ablation_training (worker1), global val 93.48%, test 89.65%, installed.

### Seed 17 (run `2ecf6d8b-b6a8-4d15-93a5-62cf74bb2222`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,294 | 50.71% | 48.94% ± 16.16% | 80.53% |
| ablation_training | completed | star | baseline-lr3x-bs32 | 28,294 | 43.92% | 43.20% ± 14.34% | 67.34% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs32 | 28,294 | 50.20% | 48.59% ± 16.00% | 77.85% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs32 | 28,294 | 50.49% | 49.11% ± 13.50% | 85.26% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 50.71% | 34.24% | 48.94% | 32.61% | – | – | – |
| ablation_training | ablation_training | 43.92% | 34.24% | 43.20% | 33.36% | -6.79 | -6.79 | – |
| ablation_training | ablation_training | 50.20% | 34.24% | 48.59% | 33.46% | +6.28 | -0.51 | – |
| ablation_training | ablation_training | 50.49% | 34.24% | 49.11% | 33.49% | +0.29 | -0.22 | – |

Agent decisions:

1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 1/3: topology=star, aggregation=fedavg, sync_mode=semi_sync, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 2/3: topology=directed_ring, aggregation=trimmed_mean, sync_mode=semi_sync, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 3/3: topology=directed_ring, aggregation=fedavg, sync_mode=sync, lr_factor=1.0, batch_size=32.
1. finish_workflow chosen by policy_bo_tpe: 3 of 3 configurations trained (bo_tpe).

Model left on every worker: Baseline (worker7), global val 77.85%, test 73.53%, installed.

### Seed 42 (run `be5d7b9f-8fb8-450c-b70a-9214ab0257d6`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,294 | 59.46% | 58.41% ± 9.39% | 83.70% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs32 | 28,294 | 65.76% | 63.39% ± 10.00% | 91.12% |
| ablation_training | completed | mesh | baseline-lr0.3x-bs64 | 28,294 | 67.66% | 64.91% ± 0.00% | 63.71% |
| ablation_training | completed | mesh | baseline-lr3x-bs64 | 28,294 | 61.68% | 59.55% ± 0.00% | 60.46% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 59.46% | 42.26% | 58.41% | 38.89% | – | – | – |
| ablation_training | ablation_training | 65.76% | 43.21% | 63.39% | 40.48% | +6.30 | +6.30 | – |
| ablation_training | ablation_training | 67.66% | 67.66% | 64.91% | 64.91% | +1.90 | +8.20 | – |
| ablation_training | ablation_training | 61.68% | 61.68% | 59.55% | 59.55% | -5.98 | +2.22 | – |

Agent decisions:

1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 1/3: topology=directed_ring, aggregation=metropolis, sync_mode=semi_sync, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 2/3: topology=mesh, aggregation=metropolis, sync_mode=sync, lr_factor=0.3, batch_size=64.
1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 3/3: topology=mesh, aggregation=metropolis, sync_mode=sync, lr_factor=3.0, batch_size=64.
1. finish_workflow chosen by policy_bo_tpe: 3 of 3 configurations trained (bo_tpe).

Model left on every worker: ablation_training (worker1), global val 67.66%, test 64.91%, installed.
