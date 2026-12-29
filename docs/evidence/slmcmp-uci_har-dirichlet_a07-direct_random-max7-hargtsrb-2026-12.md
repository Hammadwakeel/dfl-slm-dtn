# Agentic end-to-end supervisor runs: UCI_HAR, 3 seeds

Generated 2026-12-28 17:05 UTC by `scripts/paper_campaign.py`.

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
| decision_policy | direct_random |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 88.52% ± 1.56 |
| Best model test accuracy | 91.86% ± 0.92 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 92.01% ± 1.02 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 89.68% | ablation_training | mesh | 28,294 | 91.32% ± 0.05% | n/a | 0 / 0 / 0 | 0.13 h |
| 17 | completed | 86.31% | ablation_training | bidirectional_ring | 129,510 | 91.11% ± 0.74% | n/a | 0 / 0 / 0 | 0.11 h |
| 42 | completed | 89.57% | ablation_training | exponential | 129,510 | 93.16% ± 0.59% | n/a | 0 / 0 / 0 | 0.11 h |

### Seed 2026 (run `6d5a0f21-2b50-474e-a775-9878154f93a4`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,294 | 94.02% | 89.68% ± 1.40% | 96.57% |
| ablation_training | completed | mesh | baseline-lr0.3x-bs32 | 28,294 | 95.38% | 91.32% ± 0.05% | 95.11% |
| ablation_training | completed | bidirectional_ring | large-cnn3-lr1x-bs32 | 129,510 | 94.89% | 90.18% ± 1.38% | 95.57% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 94.02% | 89.13% | 89.68% | 87.38% | – | – | – |
| ablation_training | ablation_training | 95.38% | 95.38% | 91.32% | 91.25% | +1.36 | +1.36 | – |
| ablation_training | ablation_training | 94.89% | 91.71% | 90.18% | 87.58% | -0.49 | +0.87 | – |

Agent decisions:

1. ablation_training chosen by policy_direct_random: Random configuration 1/2: model=small, topology=mesh, aggregation=trimmed_mean, sync_mode=semi_sync, lr_factor=0.3, batch_size=32.
1. ablation_training chosen by policy_direct_random: Random configuration 2/2: model=large, topology=bidirectional_ring, aggregation=trimmed_mean, sync_mode=async, lr_factor=1.0, batch_size=32.
1. finish_workflow chosen by policy_direct_random: 2 of 2 configurations trained (direct_random).

Model left on every worker: ablation_training (worker1), global val 95.38%, test 91.31%, installed.

### Seed 17 (run `b12650a2-1a27-4d24-ad81-7d38a323d28c`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,294 | 91.19% | 86.31% ± 3.55% | 95.23% |
| ablation_training | completed | bidirectional_ring | large-cnn3-lr1x-bs32 | 129,510 | 95.43% | 91.11% ± 0.74% | 97.70% |
| ablation_training | completed | chain | baseline-lr1x-bs32 | 28,294 | 93.48% | 89.37% ± 1.56% | 95.87% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 91.19% | 85.19% | 86.31% | 80.93% | – | – | – |
| ablation_training | ablation_training | 95.43% | 93.89% | 91.11% | 89.72% | +4.25 | +4.25 | – |
| ablation_training | ablation_training | 93.48% | 91.71% | 89.37% | 86.36% | -1.95 | +2.29 | – |

Agent decisions:

1. ablation_training chosen by policy_direct_random: Random configuration 1/2: model=large, topology=bidirectional_ring, aggregation=uniform, sync_mode=async, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_direct_random: Random configuration 2/2: model=small, topology=chain, aggregation=fedavg, sync_mode=semi_sync, lr_factor=1.0, batch_size=32.
1. finish_workflow chosen by policy_direct_random: 2 of 2 configurations trained (direct_random).

Model left on every worker: ablation_training (worker2), global val 97.28%, test 91.28%, installed.

### Seed 42 (run `7263f75d-1527-4b10-9d2c-cdb5fc559c9c`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,294 | 93.26% | 89.57% ± 2.40% | 95.88% |
| ablation_training | completed | exponential | large-cnn3-lr1x-bs32 | 129,510 | 95.89% | 93.16% ± 0.59% | 96.25% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs64 | 28,294 | 90.90% | 87.16% ± 3.09% | 94.93% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 93.26% | 89.27% | 89.57% | 85.44% | – | – | – |
| ablation_training | ablation_training | 95.89% | 94.97% | 93.16% | 91.99% | +2.63 | +2.63 | – |
| ablation_training | ablation_training | 90.90% | 85.05% | 87.16% | 81.27% | -4.99 | -2.36 | – |

Agent decisions:

1. ablation_training chosen by policy_direct_random: Random configuration 1/2: model=large, topology=exponential, aggregation=trimmed_mean, sync_mode=semi_sync, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_direct_random: Random configuration 2/2: model=small, topology=directed_ring, aggregation=uniform, sync_mode=semi_sync, lr_factor=1.0, batch_size=64.
1. finish_workflow chosen by policy_direct_random: 2 of 2 configurations trained (direct_random).

Model left on every worker: ablation_training (worker6), global val 96.47%, test 93.45%, installed.
