# Agentic end-to-end supervisor runs: CIFAR100, 3 seeds

Generated 2026-12-16 08:03 UTC by `scripts/paper_campaign.py`.

Each seed is one independent run of the autonomous supervisor on the real
8-Jetson cluster. The on-device SLM (Qwen3.5 4B on the master Jetson) chooses
every improvement step from the allowed tools; fixed rules only start the
baseline, compress a model that met the target and stop the run. Accuracy is
the coordinator's global evaluation of every worker's model on the official
test split (mean over the 8 workers); decisions use the global validation split.

## Goal

| Setting | Value |
|---|---|
| dataset | cifar100 |
| target_accuracy | 0.995 |
| max_experiments | 7 |
| time_budget_minutes | 1080 |
| dataset_split | dirichlet_a01 |
| rounds | 20 |
| local_epochs | 5 |
| measure_each_step | True |
| decision_policy | direct_random |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 19.07% ± 0.69 |
| Best model test accuracy | 28.73% ± 7.98 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 30.97% ± 5.89 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 20.02% | ablation_training | mesh | 347,524 | 38.34% ± 0.02% | n/a | 0 / 0 / 0 | 2.16 h |
| 17 | completed | 18.39% | ablation_training | exponential | 347,524 | 29.05% ± 1.04% | n/a | 0 / 0 / 0 | 1.90 h |
| 42 | completed | 18.81% | Baseline | directed_ring | 347,524 | 18.81% ± 2.40% | n/a | 0 / 0 / 0 | 2.35 h |

### Seed 2026 (run `35a926b9-60ef-4e7b-bdff-0bd22c513c83`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 347,524 | 19.93% | 20.02% ± 1.46% | 29.49% |
| ablation_training | completed | bidirectional_ring | baseline-lr3x-bs8 | 347,524 | 13.72% | 13.87% ± 4.24% | 24.74% |
| ablation_training | completed | mesh | baseline-lr1x-bs8 | 347,524 | 38.45% | 38.34% ± 0.02% | 38.34% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 19.93% | 17.76% | 20.02% | 18.09% | – | – | – |
| ablation_training | ablation_training | 13.72% | 7.98% | 13.87% | 7.86% | -6.20 | -6.20 | – |
| ablation_training | ablation_training | 38.45% | 38.40% | 38.34% | 38.30% | +24.73 | +18.52 | – |

Agent decisions:

1. ablation_training chosen by policy_direct_random: Random configuration 1/2: model=small, topology=bidirectional_ring, aggregation=fedavg, sync_mode=semi_sync, lr_factor=3.0, batch_size=8.
1. ablation_training chosen by policy_direct_random: Random configuration 2/2: model=small, topology=mesh, aggregation=metropolis, sync_mode=semi_sync, lr_factor=1.0, batch_size=8.
1. finish_workflow chosen by policy_direct_random: 2 of 2 configurations trained (direct_random).

Model left on every worker: ablation_training (worker1), global val 38.48%, test 38.30%, installed.

### Seed 17 (run `4a4763df-eb69-4bf2-a3cd-dcf9ca7d15fa`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 347,524 | 18.64% | 18.39% ± 1.44% | 24.03% |
| ablation_training | completed | exponential | baseline-lr0.3x-bs8 | 347,524 | 29.52% | 29.05% ± 1.04% | 35.76% |
| ablation_training | completed | directed_ring | large-cnn3-lr1x-bs8 | 136,420 | 12.39% | 12.32% ± 1.56% | 19.82% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 18.64% | 16.40% | 18.39% | 15.54% | – | – | – |
| ablation_training | ablation_training | 29.52% | 26.64% | 29.05% | 27.07% | +10.88 | +10.88 | – |
| ablation_training | ablation_training | 12.39% | 10.46% | 12.32% | 10.52% | -17.13 | -6.25 | – |

Agent decisions:

1. ablation_training chosen by policy_direct_random: Random configuration 1/2: model=small, topology=exponential, aggregation=trimmed_mean, sync_mode=semi_sync, lr_factor=0.3, batch_size=8.
1. ablation_training chosen by policy_direct_random: Random configuration 2/2: model=large, topology=directed_ring, aggregation=metropolis, sync_mode=sync, lr_factor=1.0, batch_size=8.
1. finish_workflow chosen by policy_direct_random: 2 of 2 configurations trained (direct_random).

Model left on every worker: ablation_training (worker8), global val 30.76%, test 30.71%, installed.

### Seed 42 (run `780ba831-b12c-4877-994c-62f415a71825`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 347,524 | 18.81% | 18.81% ± 2.40% | 31.85% |
| ablation_training | completed | mesh | large-cnn3-lr0.3x-bs8 | 136,420 | 13.51% | 14.23% ± 1.32% | 23.86% |
| ablation_training | completed | star | baseline-lr0.3x-bs8 | 347,524 | 16.18% | 16.18% ± 5.77% | 58.65% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 18.81% | 14.74% | 18.81% | 15.22% | – | – | – |
| ablation_training | ablation_training | 13.51% | 11.00% | 14.23% | 12.00% | -5.30 | -5.30 | – |
| ablation_training | ablation_training | 16.18% | 2.02% | 16.18% | 2.25% | +2.67 | -2.63 | – |

Agent decisions:

1. ablation_training chosen by policy_direct_random: Random configuration 1/2: model=large, topology=mesh, aggregation=trimmed_mean, sync_mode=async, lr_factor=0.3, batch_size=8.
1. ablation_training chosen by policy_direct_random: Random configuration 2/2: model=small, topology=star, aggregation=metropolis, sync_mode=sync, lr_factor=0.3, batch_size=8.
1. finish_workflow chosen by policy_direct_random: 2 of 2 configurations trained (direct_random).

Model left on every worker: Baseline (worker3), global val 24.80%, test 23.89%, installed.
