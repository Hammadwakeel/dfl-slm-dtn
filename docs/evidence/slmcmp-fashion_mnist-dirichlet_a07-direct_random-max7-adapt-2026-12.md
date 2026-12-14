# Agentic end-to-end supervisor runs: FASHION_MNIST, 3 seeds

Generated 2026-12-14 15:13 UTC by `scripts/paper_campaign.py`.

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
| dataset_split | dirichlet_a07 |
| rounds | 10 |
| local_epochs | 5 |
| measure_each_step | True |
| decision_policy | direct_random |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 80.77% ± 0.95 |
| Best model test accuracy | 83.03% ± 1.95 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 85.59% ± 1.13 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 81.45% | ablation_training | exponential | 28,810 | 85.61% ± 1.48% | n/a | 0 / 0 / 0 | 0.23 h |
| 17 | completed | 79.43% | ablation_training | chain | 28,810 | 80.91% ± 3.08% | n/a | 0 / 0 / 0 | 0.28 h |
| 42 | completed | 81.43% | ablation_training | chain | 28,810 | 82.55% ± 1.62% | n/a | 0 / 0 / 0 | 0.30 h |

### Seed 2026 (run `51304970-3ebf-4728-9e44-6e39564d916b`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 81.72% | 81.45% ± 2.29% | 87.47% |
| ablation_training | completed | directed_ring | large-cnn3-lr3x-bs64 | 129,770 | 84.27% | 83.86% ± 5.36% | 91.22% |
| ablation_training | completed | exponential | baseline-lr3x-bs32 | 28,810 | 86.21% | 85.61% ± 1.48% | 87.31% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 81.72% | 77.32% | 81.45% | 76.82% | – | – | – |
| ablation_training | ablation_training | 84.27% | 71.32% | 83.86% | 71.33% | +2.55 | +2.55 | – |
| ablation_training | ablation_training | 86.21% | 83.00% | 85.61% | 82.30% | +1.93 | +4.49 | – |

Agent decisions:

1. ablation_training chosen by policy_direct_random: Random configuration 1/2: model=large, topology=directed_ring, aggregation=uniform, sync_mode=async, lr_factor=3.0, batch_size=64.
1. ablation_training chosen by policy_direct_random: Random configuration 2/2: model=small, topology=exponential, aggregation=metropolis, sync_mode=sync, lr_factor=3.0, batch_size=32.
1. finish_workflow chosen by policy_direct_random: 2 of 2 configurations trained (direct_random).

Model left on every worker: ablation_training (worker2), global val 87.77%, test 87.15%, installed.

### Seed 17 (run `6a358a2d-9a5e-4970-8a38-24804336bad6`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 80.20% | 79.43% ± 3.84% | 83.46% |
| ablation_training | completed | chain | baseline-lr3x-bs32 | 28,810 | 76.51% | 75.92% ± 4.42% | 77.71% |
| ablation_training | completed | chain | baseline-lr0.3x-bs32 | 28,810 | 81.62% | 80.91% ± 3.08% | 81.75% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 80.20% | 73.38% | 79.43% | 72.75% | – | – | – |
| ablation_training | ablation_training | 76.51% | 71.70% | 75.92% | 70.86% | -3.69 | -3.69 | – |
| ablation_training | ablation_training | 81.62% | 76.33% | 80.91% | 75.66% | +5.10 | +1.41 | – |

Agent decisions:

1. ablation_training chosen by policy_direct_random: Random configuration 1/2: model=small, topology=chain, aggregation=fedavg, sync_mode=sync, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_direct_random: Random configuration 2/2: model=small, topology=chain, aggregation=fedavg, sync_mode=sync, lr_factor=0.3, batch_size=32.
1. finish_workflow chosen by policy_direct_random: 2 of 2 configurations trained (direct_random).

Model left on every worker: ablation_training (worker2), global val 85.80%, test 84.52%, installed.

### Seed 42 (run `305ff1b7-0a6c-4598-bff9-2b3ea276f884`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 81.39% | 81.43% ± 2.08% | 85.58% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs64 | 28,810 | 78.59% | 78.31% ± 4.74% | 84.76% |
| ablation_training | completed | chain | baseline-lr0.3x-bs32 | 28,810 | 83.37% | 82.55% ± 1.62% | 85.03% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 81.39% | 77.67% | 81.43% | 77.69% | – | – | – |
| ablation_training | ablation_training | 78.59% | 71.62% | 78.31% | 70.78% | -2.80 | -2.80 | – |
| ablation_training | ablation_training | 83.37% | 80.83% | 82.55% | 80.31% | +4.78 | +1.98 | – |

Agent decisions:

1. ablation_training chosen by policy_direct_random: Random configuration 1/2: model=small, topology=directed_ring, aggregation=metropolis, sync_mode=async, lr_factor=1.0, batch_size=64.
1. ablation_training chosen by policy_direct_random: Random configuration 2/2: model=small, topology=chain, aggregation=fedavg, sync_mode=sync, lr_factor=0.3, batch_size=32.
1. finish_workflow chosen by policy_direct_random: 2 of 2 configurations trained (direct_random).

Model left on every worker: ablation_training (worker7), global val 86.63%, test 85.09%, installed.
