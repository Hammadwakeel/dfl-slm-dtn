# Agentic end-to-end supervisor runs: FEMNIST, 3 seeds

Generated 2026-12-10 15:31 UTC by `scripts/paper_campaign.py`.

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
| decision_policy | direct_random |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 69.35% ± 1.14 |
| Best model test accuracy | 77.82% ± 3.68 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 78.78% ± 3.67 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 67.76% | ablation_training | directed_ring | 133,150 | 72.63% ± 1.05% | n/a | 0 / 0 / 0 | 0.37 h |
| 17 | completed | 69.88% | ablation_training | mesh | 35,518 | 80.23% ± 1.39% | n/a | 0 / 0 / 0 | 0.37 h |
| 42 | completed | 70.39% | ablation_training | exponential | 133,150 | 80.61% ± 0.66% | n/a | 0 / 0 / 0 | 0.33 h |

### Seed 2026 (run `8e556798-5da2-4689-b6fc-ff40f59450b3`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 68.01% | 67.76% ± 1.36% | 76.19% |
| ablation_training | completed | chain | baseline-lr1x-bs32 | 35,518 | 67.16% | 66.58% ± 2.01% | 72.73% |
| ablation_training | completed | directed_ring | large-cnn3-lr3x-bs32 | 133,150 | 73.00% | 72.63% ± 1.05% | 79.85% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 68.01% | 66.06% | 67.76% | 65.69% | – | – | – |
| ablation_training | ablation_training | 67.16% | 64.36% | 66.58% | 63.38% | -0.84 | -0.84 | – |
| ablation_training | ablation_training | 73.00% | 70.26% | 72.63% | 70.58% | +5.84 | +5.00 | – |

Agent decisions:

1. ablation_training chosen by policy_direct_random: Random configuration 1/2: model=small, topology=chain, aggregation=fedavg, sync_mode=semi_sync, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_direct_random: Random configuration 2/2: model=large, topology=directed_ring, aggregation=trimmed_mean, sync_mode=sync, lr_factor=3.0, batch_size=32.
1. finish_workflow chosen by policy_direct_random: 2 of 2 configurations trained (direct_random).

Model left on every worker: ablation_training (worker3), global val 74.28%, test 73.59%, installed.

### Seed 17 (run `88709c72-42c3-4c7d-9398-589837a4d53a`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 70.41% | 69.88% ± 2.76% | 75.68% |
| ablation_training | completed | mesh | baseline-lr3x-bs32 | 35,518 | 80.57% | 80.23% ± 1.39% | 81.23% |
| ablation_training | completed | star | large-cnn3-lr1x-bs32 | 133,150 | 73.80% | 73.73% ± 3.18% | 79.50% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 70.41% | 64.88% | 69.88% | 64.56% | – | – | – |
| ablation_training | ablation_training | 80.57% | 77.05% | 80.23% | 76.64% | +10.16 | +10.16 | – |
| ablation_training | ablation_training | 73.80% | 69.46% | 73.73% | 69.84% | -6.77 | +3.39 | – |

Agent decisions:

1. ablation_training chosen by policy_direct_random: Random configuration 1/2: model=small, topology=mesh, aggregation=fedavg, sync_mode=async, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_direct_random: Random configuration 2/2: model=large, topology=star, aggregation=uniform, sync_mode=semi_sync, lr_factor=1.0, batch_size=32.
1. finish_workflow chosen by policy_direct_random: 2 of 2 configurations trained (direct_random).

Model left on every worker: ablation_training (worker1), global val 81.70%, test 81.23%, installed.

### Seed 42 (run `99f30a5e-cad3-4c35-9b96-7cfa3436c897`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 70.52% | 70.39% ± 3.88% | 79.69% |
| ablation_training | completed | exponential | large-cnn3-lr0.3x-bs32 | 133,150 | 80.52% | 80.61% ± 0.66% | 82.35% |
| ablation_training | completed | star | baseline-lr1x-bs64 | 35,518 | 66.46% | 66.23% ± 7.81% | 80.49% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 70.52% | 62.43% | 70.39% | 61.99% | – | – | – |
| ablation_training | ablation_training | 80.52% | 79.08% | 80.61% | 79.19% | +9.99 | +9.99 | – |
| ablation_training | ablation_training | 66.46% | 51.33% | 66.23% | 50.52% | -14.05 | -4.06 | – |

Agent decisions:

1. ablation_training chosen by policy_direct_random: Random configuration 1/2: model=large, topology=exponential, aggregation=metropolis, sync_mode=semi_sync, lr_factor=0.3, batch_size=32.
1. ablation_training chosen by policy_direct_random: Random configuration 2/2: model=small, topology=star, aggregation=trimmed_mean, sync_mode=async, lr_factor=1.0, batch_size=64.
1. finish_workflow chosen by policy_direct_random: 2 of 2 configurations trained (direct_random).

Model left on every worker: ablation_training (worker6), global val 81.76%, test 81.53%, installed.
