# Agentic end-to-end supervisor runs: MNIST, 3 seeds

Generated 2026-12-11 05:37 UTC by `scripts/paper_campaign.py`.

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
| dataset_split | dirichlet_a01 |
| rounds | 5 |
| local_epochs | 3 |
| measure_each_step | True |
| decision_policy | direct_random |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 54.52% ± 6.20 |
| Best model test accuracy | 72.66% ± 20.19 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 76.57% ± 15.28 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 61.45% | ablation_training | mesh | 129,770 | 95.50% ± 0.03% | n/a | 0 / 0 / 0 | 0.25 h |
| 17 | completed | 46.41% | Baseline | directed_ring | 32,794 | 46.41% ± 6.08% | n/a | 0 / 0 / 0 | 0.30 h |
| 42 | completed | 55.69% | ablation_training | mesh | 32,794 | 76.08% ± 0.03% | n/a | 0 / 0 / 0 | 0.45 h |

### Seed 2026 (run `cd51e3a3-7919-40bd-b7d1-97166d04e364`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 60.62% | 61.45% ± 10.45% | 74.74% |
| ablation_training | completed | mesh | large-cnn3-lr0.3x-bs64 | 129,770 | 94.56% | 95.50% ± 0.03% | 95.26% |
| ablation_training | completed | chain | baseline-lr3x-bs32 | 32,794 | 56.03% | 56.87% ± 9.39% | 76.51% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 60.62% | 41.94% | 61.45% | 42.79% | – | – | – |
| ablation_training | ablation_training | 94.56% | 94.53% | 95.50% | 95.47% | +33.94 | +33.94 | – |
| ablation_training | ablation_training | 56.03% | 42.94% | 56.87% | 43.07% | -38.53 | -4.58 | – |

Agent decisions:

1. ablation_training chosen by policy_direct_random: Random configuration 1/2: model=large, topology=mesh, aggregation=trimmed_mean, sync_mode=semi_sync, lr_factor=0.3, batch_size=64.
1. ablation_training chosen by policy_direct_random: Random configuration 2/2: model=small, topology=chain, aggregation=uniform, sync_mode=async, lr_factor=3.0, batch_size=32.
1. finish_workflow chosen by policy_direct_random: 2 of 2 configurations trained (direct_random).

Model left on every worker: ablation_training (worker2), global val 94.58%, test 95.51%, installed.

### Seed 17 (run `0d196e8e-8432-4a41-894c-2db1ce4d8a94`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 46.21% | 46.41% ± 6.08% | 68.89% |
| ablation_training | completed | directed_ring | baseline-lr0.3x-bs64 | 32,794 | 42.11% | 42.17% ± 4.46% | 78.87% |
| ablation_training | completed | star | baseline-lr0.3x-bs32 | 32,794 | 39.90% | 39.89% ± 5.30% | 91.87% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 46.21% | 38.11% | 46.41% | 37.93% | – | – | – |
| ablation_training | ablation_training | 42.11% | 36.84% | 42.17% | 36.82% | -4.10 | -4.10 | – |
| ablation_training | ablation_training | 39.90% | 31.12% | 39.89% | 31.00% | -2.21 | -6.32 | – |

Agent decisions:

1. ablation_training chosen by policy_direct_random: Random configuration 1/2: model=small, topology=directed_ring, aggregation=trimmed_mean, sync_mode=async, lr_factor=0.3, batch_size=64.
1. ablation_training chosen by policy_direct_random: Random configuration 2/2: model=small, topology=star, aggregation=metropolis, sync_mode=async, lr_factor=0.3, batch_size=32.
1. finish_workflow chosen by policy_direct_random: 2 of 2 configurations trained (direct_random).

Model left on every worker: Baseline (worker1), global val 57.83%, test 58.10%, installed.

Errors recorded during the run:

- initial_model failed: Could not reach worker4 to check training status: <urlopen error timed out>

### Seed 42 (run `063fabd0-8062-4a7f-9140-0acdf3b41cbc`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 55.64% | 55.69% ± 6.09% | 78.20% |
| ablation_training | completed | star | baseline-lr3x-bs32 | 32,794 | 40.14% | 40.13% ± 11.82% | 71.19% |
| ablation_training | completed | mesh | baseline-lr0.3x-bs32 | 32,794 | 76.07% | 76.08% ± 0.03% | 86.08% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 55.64% | 40.17% | 55.69% | 40.23% | – | – | – |
| ablation_training | ablation_training | 40.14% | 20.15% | 40.13% | 20.39% | -15.49 | -15.49 | – |
| ablation_training | ablation_training | 76.07% | 76.05% | 76.08% | 76.02% | +35.93 | +20.44 | – |

Agent decisions:

1. ablation_training chosen by policy_direct_random: Random configuration 1/2: model=small, topology=star, aggregation=uniform, sync_mode=async, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_direct_random: Random configuration 2/2: model=small, topology=mesh, aggregation=trimmed_mean, sync_mode=semi_sync, lr_factor=0.3, batch_size=32.
1. finish_workflow chosen by policy_direct_random: 2 of 2 configurations trained (direct_random).

Model left on every worker: ablation_training (worker2), global val 76.10%, test 76.09%, installed.
