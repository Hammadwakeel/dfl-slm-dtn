# Agentic end-to-end supervisor runs: CIFAR10, 3 seeds

Generated 2026-12-12 02:13 UTC by `scripts/paper_campaign.py`.

Each seed is one independent run of the autonomous supervisor on the real
8-Jetson cluster. The on-device SLM (Qwen3.5 4B on the master Jetson) chooses
every improvement step from the allowed tools; fixed rules only start the
baseline, compress a model that met the target and stop the run. Accuracy is
the coordinator's global evaluation of every worker's model on the official
test split (mean over the 8 workers); decisions use the global validation split.

## Goal

| Setting | Value |
|---|---|
| dataset | cifar10 |
| target_accuracy | 0.995 |
| max_experiments | 7 |
| time_budget_minutes | 1080 |
| dataset_split | dirichlet_a05 |
| rounds | 20 |
| local_epochs | 5 |
| measure_each_step | True |
| decision_policy | direct_random |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 68.74% ± 0.29 |
| Best model test accuracy | 70.02% ± 1.75 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 76.32% ± 1.49 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 68.46% | Baseline | directed_ring | 324,394 | 68.46% ± 3.68% | n/a | 0 / 0 / 0 | 1.88 h |
| 17 | completed | 69.13% | Baseline | directed_ring | 324,394 | 69.13% ± 5.30% | n/a | 0 / 0 / 0 | 2.27 h |
| 42 | completed | 68.62% | ablation_training | bidirectional_ring | 324,394 | 72.47% ± 4.01% | n/a | 0 / 0 / 0 | 3.03 h |

### Seed 2026 (run `dfe9de14-5b02-4628-8ae2-c9ee144e7a33`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 324,394 | 68.92% | 68.46% ± 3.68% | 74.66% |
| ablation_training | completed | chain | baseline-lr1x-bs8 | 324,394 | 61.27% | 61.22% ± 4.92% | 77.63% |
| ablation_training | completed | star | large-cnn3-lr1x-bs8 | 130,570 | 65.88% | 65.31% ± 3.78% | 76.48% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 68.92% | 63.40% | 68.46% | 62.06% | – | – | – |
| ablation_training | ablation_training | 61.27% | 50.34% | 61.22% | 50.76% | -7.65 | -7.65 | – |
| ablation_training | ablation_training | 65.88% | 58.22% | 65.31% | 58.00% | +4.61 | -3.03 | – |

Agent decisions:

1. ablation_training chosen by policy_direct_random: Random configuration 1/2: model=small, topology=chain, aggregation=trimmed_mean, sync_mode=semi_sync, lr_factor=1.0, batch_size=8.
1. ablation_training chosen by policy_direct_random: Random configuration 2/2: model=large, topology=star, aggregation=fedavg, sync_mode=sync, lr_factor=1.0, batch_size=8.
1. finish_workflow chosen by policy_direct_random: 2 of 2 configurations trained (direct_random).

Model left on every worker: Baseline (worker2), global val 74.58%, test 74.42%, installed.

### Seed 17 (run `9cd84beb-d131-463f-ba81-5740fb1b988b`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 324,394 | 69.25% | 69.13% ± 5.30% | 77.20% |
| ablation_training | completed | directed_ring | large-cnn3-lr1x-bs8 | 130,570 | 66.62% | 66.69% ± 1.29% | 74.79% |
| ablation_training | completed | chain | large-cnn3-lr3x-bs8 | 130,570 | 53.00% | 52.90% ± 6.10% | 71.53% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 69.25% | 60.20% | 69.13% | 60.28% | – | – | – |
| ablation_training | ablation_training | 66.62% | 64.94% | 66.69% | 64.07% | -2.62 | -2.62 | – |
| ablation_training | ablation_training | 53.00% | 44.20% | 52.90% | 43.88% | -13.62 | -16.25 | – |

Agent decisions:

1. ablation_training chosen by policy_direct_random: Random configuration 1/2: model=large, topology=directed_ring, aggregation=uniform, sync_mode=sync, lr_factor=1.0, batch_size=8.
1. ablation_training chosen by policy_direct_random: Random configuration 2/2: model=large, topology=chain, aggregation=trimmed_mean, sync_mode=async, lr_factor=3.0, batch_size=8.
1. finish_workflow chosen by policy_direct_random: 2 of 2 configurations trained (direct_random).

Model left on every worker: Baseline (worker7), global val 76.74%, test 76.48%, installed.

### Seed 42 (run `8d485e9f-b01b-432b-a7f4-289fa3e14c88`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 324,394 | 69.17% | 68.62% ± 4.51% | 80.66% |
| ablation_training | completed | bidirectional_ring | baseline-lr3x-bs8 | 324,394 | 73.13% | 72.47% ± 4.01% | 82.55% |
| ablation_training | completed | star | baseline-lr0.3x-bs8 | 324,394 | 56.85% | 56.38% ± 8.03% | 77.80% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 69.17% | 62.48% | 68.62% | 61.05% | – | – | – |
| ablation_training | ablation_training | 73.13% | 66.14% | 72.47% | 64.99% | +3.96 | +3.96 | – |
| ablation_training | ablation_training | 56.85% | 46.10% | 56.38% | 45.39% | -16.28 | -12.32 | – |

Agent decisions:

1. ablation_training chosen by policy_direct_random: Random configuration 1/2: model=small, topology=bidirectional_ring, aggregation=fedavg, sync_mode=semi_sync, lr_factor=3.0, batch_size=8.
1. ablation_training chosen by policy_direct_random: Random configuration 2/2: model=small, topology=star, aggregation=fedavg, sync_mode=async, lr_factor=0.3, batch_size=8.
1. finish_workflow chosen by policy_direct_random: 2 of 2 configurations trained (direct_random).

Model left on every worker: ablation_training (worker3), global val 78.50%, test 78.07%, installed.
