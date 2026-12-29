# Agentic end-to-end supervisor runs: GTSRB, 3 seeds

Generated 2026-12-28 07:46 UTC by `scripts/paper_campaign.py`.

Each seed is one independent run of the autonomous supervisor on the real
8-Jetson cluster. The on-device SLM (Qwen3.5 4B on the master Jetson) chooses
every improvement step from the allowed tools; fixed rules only start the
baseline, compress a model that met the target and stop the run. Accuracy is
the coordinator's global evaluation of every worker's model on the official
test split (mean over the 8 workers); decisions use the global validation split.

## Goal

| Setting | Value |
|---|---|
| dataset | gtsrb |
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
| Baseline test accuracy | 82.19% ± 1.00 |
| Best model test accuracy | 89.39% ± 5.45 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 93.37% ± 2.83 |
| Target met (seeds) | 1 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 83.07% | ablation_training | star | 33,643 | 83.10% ± 3.30% | n/a | 0 / 0 / 0 | 0.29 h |
| 17 | completed | 80.78% | ablation_training | mesh | 132,715 | 96.39% ± 0.01% | n/a | 0 / 0 / 0 | 0.36 h |
| 42 | completed | 82.71% | ablation_training | directed_ring | 132,715 | 88.69% ± 6.31% | n/a | 0 / 0 / 0 | 0.30 h |

### Seed 2026 (run `9c6a55f1-e39a-46ef-a80f-a012246fec0b`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 33,643 | 88.59% | 83.07% ± 2.24% | 92.04% |
| ablation_training | completed | chain | baseline-lr3x-bs32 | 33,643 | 85.53% | 80.26% ± 2.15% | 91.97% |
| ablation_training | completed | star | baseline-lr3x-bs32 | 33,643 | 88.66% | 83.10% ± 3.30% | 92.78% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 88.59% | 83.93% | 83.07% | 78.48% | – | – | – |
| ablation_training | ablation_training | 85.53% | 82.71% | 80.26% | 78.41% | -3.06 | -3.06 | – |
| ablation_training | ablation_training | 88.66% | 84.34% | 83.10% | 79.07% | +3.13 | +0.07 | – |

Agent decisions:

1. ablation_training chosen by policy_direct_random: Random configuration 1/2: model=small, topology=chain, aggregation=uniform, sync_mode=sync, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_direct_random: Random configuration 2/2: model=small, topology=star, aggregation=uniform, sync_mode=sync, lr_factor=3.0, batch_size=32.
1. finish_workflow chosen by policy_direct_random: 2 of 2 configurations trained (direct_random).

Model left on every worker: ablation_training (worker1), global val 95.79%, test 89.59%, installed.

### Seed 17 (run `f1ac6a30-010b-4cb8-a755-9aac707538b2`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 33,643 | 85.41% | 80.78% ± 2.53% | 91.41% |
| ablation_training | completed | star | large-cnn3-lr0.3x-bs32 | 132,715 | 85.98% | 82.41% ± 5.85% | 98.76% |
| ablation_training | completed | mesh | large-cnn3-lr0.3x-bs32 | 132,715 | 99.52% | 96.39% ± 0.01% | 99.58% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 85.41% | 79.39% | 80.78% | 76.25% | – | – | – |
| ablation_training | ablation_training | 85.98% | 73.43% | 82.41% | 70.28% | +0.57 | +0.57 | – |
| ablation_training | ablation_training | 99.52% | 99.52% | 96.39% | 96.37% | +13.54 | +14.11 | – |

Agent decisions:

1. ablation_training chosen by policy_direct_random: Random configuration 1/2: model=large, topology=star, aggregation=metropolis, sync_mode=semi_sync, lr_factor=0.3, batch_size=32.
1. ablation_training chosen by policy_direct_random: Random configuration 2/2: model=large, topology=mesh, aggregation=metropolis, sync_mode=semi_sync, lr_factor=0.3, batch_size=32.
1. finish_workflow chosen by policy_direct_random: 2 of 2 configurations trained (direct_random).

Model left on every worker: ablation_training (worker1), global val 99.52%, test 96.39%, installed.

### Seed 42 (run `408ef3ca-d686-4e73-a03a-531a302f0457`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 33,643 | 86.98% | 82.71% ± 3.98% | 93.90% |
| ablation_training | completed | directed_ring | large-cnn3-lr3x-bs32 | 132,715 | 91.74% | 88.69% ± 6.31% | 97.89% |
| ablation_training | completed | exponential | baseline-lr0.3x-bs32 | 33,643 | 90.56% | 83.86% ± 0.81% | 93.70% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 86.98% | 81.05% | 82.71% | 76.30% | – | – | – |
| ablation_training | ablation_training | 91.74% | 80.23% | 88.69% | 75.08% | +4.75 | +4.75 | – |
| ablation_training | ablation_training | 90.56% | 90.05% | 83.86% | 82.78% | -1.18 | +3.57 | – |

Agent decisions:

1. ablation_training chosen by policy_direct_random: Random configuration 1/2: model=large, topology=directed_ring, aggregation=uniform, sync_mode=async, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_direct_random: Random configuration 2/2: model=small, topology=exponential, aggregation=trimmed_mean, sync_mode=sync, lr_factor=0.3, batch_size=32.
1. finish_workflow chosen by policy_direct_random: 2 of 2 configurations trained (direct_random).

Model left on every worker: ablation_training (worker7), global val 96.99%, test 94.14%, installed.
