# Agentic end-to-end supervisor runs: MNIST, 3 seeds

Generated 2026-12-14 11:04 UTC by `scripts/paper_campaign.py`.

Each seed is one independent run of the autonomous supervisor on the real
8-Jetson cluster. The on-device SLM (Qwen3.5 4B on the master Jetson) chooses
every improvement step from the allowed tools; fixed rules only start the
baseline, compress a model that met the target and stop the run. Accuracy is
the coordinator's global evaluation of every worker's model on the official
test split (mean over the 8 workers); decisions use the global validation split.

## Goal

| Setting | Value |
|---|---|
| dataset | mnist |
| target_accuracy | 0.995 |
| max_experiments | 7 |
| time_budget_minutes | 360 |
| dataset_split | dirichlet_a07 |
| rounds | 5 |
| local_epochs | 3 |
| measure_each_step | True |
| decision_policy | direct_random |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 95.03% ± 1.82 |
| Best model test accuracy | 96.75% ± 2.92 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 98.57% ± 0.38 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 95.44% | ablation_training | exponential | 129,770 | 98.97% ± 0.10% | n/a | 0 / 0 / 0 | 0.22 h |
| 17 | completed | 92.62% | Baseline | directed_ring | 32,794 | 92.62% ± 5.11% | n/a | 0 / 0 / 0 | 0.25 h |
| 42 | completed | 97.02% | ablation_training | exponential | 129,770 | 98.67% ± 0.09% | n/a | 0 / 0 / 0 | 0.25 h |

### Seed 2026 (run `282a9eee-fe29-4c91-8de6-3aef12d5d499`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 95.02% | 95.44% ± 2.73% | 96.14% |
| ablation_training | completed | exponential | large-cnn3-lr1x-bs32 | 129,770 | 98.61% | 98.97% ± 0.10% | 99.06% |
| ablation_training | completed | directed_ring | large-cnn3-lr0.3x-bs32 | 129,770 | 96.23% | 96.91% ± 1.47% | 96.81% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 95.02% | 90.63% | 95.44% | 91.10% | – | – | – |
| ablation_training | ablation_training | 98.61% | 98.47% | 98.97% | 98.77% | +3.59 | +3.59 | – |
| ablation_training | ablation_training | 96.23% | 92.70% | 96.91% | 93.79% | -2.37 | +1.22 | – |

Agent decisions:

1. ablation_training chosen by policy_direct_random: Random configuration 1/2: model=large, topology=exponential, aggregation=trimmed_mean, sync_mode=sync, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_direct_random: Random configuration 2/2: model=large, topology=directed_ring, aggregation=fedavg, sync_mode=async, lr_factor=0.3, batch_size=32.
1. finish_workflow chosen by policy_direct_random: 2 of 2 configurations trained (direct_random).

Model left on every worker: ablation_training (worker7), global val 98.70%, test 98.98%, installed.

### Seed 17 (run `1c4f2619-11e4-4566-9618-84c38a8d0d62`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 92.56% | 92.62% ± 5.11% | 97.44% |
| ablation_training | completed | directed_ring | baseline-lr3x-bs32 | 32,794 | 91.22% | 91.16% ± 5.66% | 96.95% |
| ablation_training | completed | star | baseline-lr3x-bs64 | 32,794 | 90.74% | 91.04% ± 4.30% | 93.25% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 92.56% | 85.61% | 92.62% | 85.79% | – | – | – |
| ablation_training | ablation_training | 91.22% | 81.73% | 91.16% | 81.79% | -1.34 | -1.34 | – |
| ablation_training | ablation_training | 90.74% | 85.58% | 91.04% | 85.80% | -0.48 | -1.82 | – |

Agent decisions:

1. ablation_training chosen by policy_direct_random: Random configuration 1/2: model=small, topology=directed_ring, aggregation=fedavg, sync_mode=sync, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_direct_random: Random configuration 2/2: model=small, topology=star, aggregation=trimmed_mean, sync_mode=sync, lr_factor=3.0, batch_size=64.
1. finish_workflow chosen by policy_direct_random: 2 of 2 configurations trained (direct_random).

Model left on every worker: Baseline (worker8), global val 98.12%, test 98.07%, installed.

### Seed 42 (run `5cef839d-9709-40c6-b8c5-000579f5b326`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 96.87% | 97.02% ± 0.80% | 97.72% |
| ablation_training | completed | chain | baseline-lr1x-bs32 | 32,794 | 96.88% | 96.98% ± 1.39% | 96.82% |
| ablation_training | completed | exponential | large-cnn3-lr0.3x-bs32 | 129,770 | 98.60% | 98.67% ± 0.09% | 98.76% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 96.87% | 94.97% | 97.02% | 95.26% | – | – | – |
| ablation_training | ablation_training | 96.88% | 93.87% | 96.98% | 93.97% | +0.00 | +0.00 | – |
| ablation_training | ablation_training | 98.60% | 98.42% | 98.67% | 98.53% | +1.73 | +1.73 | – |

Agent decisions:

1. ablation_training chosen by policy_direct_random: Random configuration 1/2: model=small, topology=chain, aggregation=fedavg, sync_mode=sync, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_direct_random: Random configuration 2/2: model=large, topology=exponential, aggregation=metropolis, sync_mode=sync, lr_factor=0.3, batch_size=32.
1. finish_workflow chosen by policy_direct_random: 2 of 2 configurations trained (direct_random).

Model left on every worker: ablation_training (worker1), global val 98.75%, test 98.65%, installed.
