# Agentic end-to-end supervisor runs: GTSRB, 3 seeds

Generated 2026-12-30 00:35 UTC by `scripts/paper_campaign.py`.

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
| dataset_split | dirichlet_a01 |
| rounds | 15 |
| local_epochs | 5 |
| measure_each_step | True |
| decision_policy | direct_random |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 47.51% ± 2.98 |
| Best model test accuracy | 60.95% ± 2.40 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 67.25% ± 4.06 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 51.04% | ablation_training | exponential | 33,643 | 62.06% ± 5.25% | n/a | 0 / 0 / 0 | 0.36 h |
| 17 | completed | 47.73% | ablation_training | bidirectional_ring | 132,715 | 57.62% ± 3.25% | n/a | 0 / 0 / 0 | 0.39 h |
| 42 | completed | 43.75% | ablation_training | exponential | 33,643 | 63.18% ± 2.83% | n/a | 0 / 0 / 0 | 0.33 h |

### Seed 2026 (run `60ae2ce1-087e-4500-9627-1c43d987a0d6`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 33,643 | 53.96% | 51.04% ± 6.35% | 57.39% |
| ablation_training | completed | exponential | baseline-lr3x-bs32 | 33,643 | 65.34% | 62.06% ± 5.25% | 71.23% |
| ablation_training | completed | directed_ring | baseline-lr3x-bs32 | 33,643 | 48.21% | 45.37% ± 11.26% | 56.53% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 53.96% | 41.57% | 51.04% | 39.49% | – | – | – |
| ablation_training | ablation_training | 65.34% | 58.30% | 62.06% | 54.85% | +11.38 | +11.38 | – |
| ablation_training | ablation_training | 48.21% | 25.89% | 45.37% | 23.46% | -17.13 | -5.76 | – |

Agent decisions:

1. ablation_training chosen by policy_direct_random: Random configuration 1/2: model=small, topology=exponential, aggregation=trimmed_mean, sync_mode=semi_sync, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_direct_random: Random configuration 2/2: model=small, topology=directed_ring, aggregation=fedavg, sync_mode=sync, lr_factor=3.0, batch_size=32.
1. finish_workflow chosen by policy_direct_random: 2 of 2 configurations trained (direct_random).

Model left on every worker: ablation_training (worker4), global val 76.13%, test 72.11%, installed.

### Seed 17 (run `0f3517c6-d3ad-4fc0-a923-fbdb7dd81faa`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 33,643 | 50.69% | 47.73% ± 4.51% | 65.11% |
| ablation_training | completed | bidirectional_ring | large-cnn3-lr1x-bs32 | 132,715 | 60.21% | 57.62% ± 3.25% | 95.61% |
| ablation_training | completed | chain | baseline-lr0.3x-bs32 | 33,643 | 48.25% | 45.30% ± 4.75% | 77.38% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 50.69% | 45.52% | 47.73% | 40.20% | – | – | – |
| ablation_training | ablation_training | 60.21% | 53.20% | 57.62% | 51.08% | +9.52 | +9.52 | – |
| ablation_training | ablation_training | 48.25% | 40.47% | 45.30% | 37.77% | -11.96 | -2.44 | – |

Agent decisions:

1. ablation_training chosen by policy_direct_random: Random configuration 1/2: model=large, topology=bidirectional_ring, aggregation=trimmed_mean, sync_mode=async, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_direct_random: Random configuration 2/2: model=small, topology=chain, aggregation=uniform, sync_mode=semi_sync, lr_factor=0.3, batch_size=32.
1. finish_workflow chosen by policy_direct_random: 2 of 2 configurations trained (direct_random).

Model left on every worker: ablation_training (worker7), global val 64.47%, test 62.18%, installed.

### Seed 42 (run `17c01706-a394-464a-81be-6b4899bfee6b`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 33,643 | 45.08% | 43.75% ± 7.36% | 64.56% |
| ablation_training | completed | exponential | baseline-lr1x-bs32 | 33,643 | 67.06% | 63.18% ± 2.83% | 79.50% |
| ablation_training | completed | chain | baseline-lr0.3x-bs32 | 33,643 | 36.53% | 33.80% ± 6.53% | 91.42% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 45.08% | 36.52% | 43.75% | 34.43% | – | – | – |
| ablation_training | ablation_training | 67.06% | 59.73% | 63.18% | 57.91% | +21.98 | +21.98 | – |
| ablation_training | ablation_training | 36.53% | 26.88% | 33.80% | 24.02% | -30.53 | -8.55 | – |

Agent decisions:

1. ablation_training chosen by policy_direct_random: Random configuration 1/2: model=small, topology=exponential, aggregation=metropolis, sync_mode=sync, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_direct_random: Random configuration 2/2: model=small, topology=chain, aggregation=trimmed_mean, sync_mode=semi_sync, lr_factor=0.3, batch_size=32.
1. finish_workflow chosen by policy_direct_random: 2 of 2 configurations trained (direct_random).

Model left on every worker: ablation_training (worker2), global val 70.77%, test 67.47%, installed.
