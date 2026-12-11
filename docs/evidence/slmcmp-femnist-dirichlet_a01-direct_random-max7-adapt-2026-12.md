# Agentic end-to-end supervisor runs: FEMNIST, 3 seeds

Generated 2026-12-11 09:31 UTC by `scripts/paper_campaign.py`.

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
| dataset_split | dirichlet_a01 |
| rounds | 15 |
| local_epochs | 5 |
| measure_each_step | True |
| decision_policy | direct_random |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 37.29% ± 2.99 |
| Best model test accuracy | 49.23% ± 8.31 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 58.47% ± 7.86 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 39.89% | ablation_training | directed_ring | 133,150 | 39.66% ± 8.44% | n/a | 0 / 0 / 0 | 0.43 h |
| 17 | completed | 33.11% | ablation_training | bidirectional_ring | 133,150 | 48.12% ± 5.96% | n/a | 0 / 0 / 0 | 0.44 h |
| 42 | completed | 38.88% | ablation_training | mesh | 133,150 | 59.92% ± 7.37% | n/a | 0 / 0 / 0 | 0.50 h |

### Seed 2026 (run `1713de1b-4fcb-4761-819b-5c83bfe65ee7`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 39.71% | 39.89% ± 3.71% | 56.28% |
| ablation_training | completed | star | large-cnn3-lr3x-bs32 | 133,150 | 38.87% | 38.69% ± 8.19% | 90.62% |
| ablation_training | completed | directed_ring | large-cnn3-lr0.3x-bs32 | 133,150 | 39.97% | 39.66% ± 8.44% | 73.28% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 39.71% | 31.42% | 39.89% | 31.72% | – | – | – |
| ablation_training | ablation_training | 38.87% | 28.59% | 38.69% | 28.10% | -0.85 | -0.85 | – |
| ablation_training | ablation_training | 39.97% | 25.37% | 39.66% | 25.04% | +1.10 | +0.26 | – |

Agent decisions:

1. ablation_training chosen by policy_direct_random: Random configuration 1/2: model=large, topology=star, aggregation=fedavg, sync_mode=async, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_direct_random: Random configuration 2/2: model=large, topology=directed_ring, aggregation=metropolis, sync_mode=async, lr_factor=0.3, batch_size=32.
1. finish_workflow chosen by policy_direct_random: 2 of 2 configurations trained (direct_random).

Model left on every worker: ablation_training (worker6), global val 51.66%, test 51.52%, installed.

### Seed 17 (run `339a91cb-c9cf-4f93-bf0f-e8a1477c849a`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 33.47% | 33.11% ± 4.22% | 32.42% |
| ablation_training | completed | chain | baseline-lr0.3x-bs64 | 35,518 | 29.28% | 29.37% ± 4.75% | 61.29% |
| ablation_training | completed | bidirectional_ring | large-cnn3-lr1x-bs32 | 133,150 | 48.39% | 48.12% ± 5.96% | 74.52% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 33.47% | 29.37% | 33.11% | 29.23% | – | – | – |
| ablation_training | ablation_training | 29.28% | 20.52% | 29.37% | 20.37% | -4.18 | -4.18 | – |
| ablation_training | ablation_training | 48.39% | 38.97% | 48.12% | 38.33% | +19.11 | +14.93 | – |

Agent decisions:

1. ablation_training chosen by policy_direct_random: Random configuration 1/2: model=small, topology=chain, aggregation=uniform, sync_mode=async, lr_factor=0.3, batch_size=64.
1. ablation_training chosen by policy_direct_random: Random configuration 2/2: model=large, topology=bidirectional_ring, aggregation=fedavg, sync_mode=sync, lr_factor=1.0, batch_size=32.
1. finish_workflow chosen by policy_direct_random: 2 of 2 configurations trained (direct_random).

Model left on every worker: ablation_training (worker4), global val 54.98%, test 54.45%, installed.

### Seed 42 (run `ef389366-bcb2-4201-8602-eaa3af50ab8f`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 38.89% | 38.88% ± 5.05% | 55.93% |
| ablation_training | completed | mesh | large-cnn3-lr0.3x-bs32 | 133,150 | 60.19% | 59.92% ± 7.37% | 74.18% |
| ablation_training | completed | bidirectional_ring | baseline-lr3x-bs32 | 35,518 | 34.09% | 34.00% ± 9.72% | 85.28% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 38.89% | 32.01% | 38.88% | 32.18% | – | – | – |
| ablation_training | ablation_training | 60.19% | 45.59% | 59.92% | 45.16% | +21.30 | +21.30 | – |
| ablation_training | ablation_training | 34.09% | 22.10% | 34.00% | 21.77% | -26.10 | -4.80 | – |

Agent decisions:

1. ablation_training chosen by policy_direct_random: Random configuration 1/2: model=large, topology=mesh, aggregation=fedavg, sync_mode=async, lr_factor=0.3, batch_size=32.
1. ablation_training chosen by policy_direct_random: Random configuration 2/2: model=small, topology=bidirectional_ring, aggregation=trimmed_mean, sync_mode=sync, lr_factor=3.0, batch_size=32.
1. finish_workflow chosen by policy_direct_random: 2 of 2 configurations trained (direct_random).

Model left on every worker: ablation_training (worker2), global val 69.54%, test 69.46%, installed.
