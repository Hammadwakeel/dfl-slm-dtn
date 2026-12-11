# Agentic end-to-end supervisor runs: FASHION_MNIST, 3 seeds

Generated 2026-12-11 07:18 UTC by `scripts/paper_campaign.py`.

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
| dataset_split | dirichlet_a01 |
| rounds | 10 |
| local_epochs | 5 |
| measure_each_step | True |
| decision_policy | direct_random |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 42.77% ± 2.05 |
| Best model test accuracy | 62.32% ± 14.51 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 71.54% ± 9.08 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 40.76% | ablation_training | directed_ring | 129,770 | 51.15% ± 11.14% | n/a | 0 / 0 / 0 | 0.38 h |
| 17 | completed | 41.96% | ablation_training | directed_ring | 129,770 | 53.01% ± 6.15% | n/a | 0 / 0 / 0 | 0.33 h |
| 42 | completed | 45.59% | ablation_training | mesh | 129,770 | 82.82% ± 0.02% | n/a | 0 / 0 / 0 | 0.31 h |

### Seed 2026 (run `6122262d-23bd-4f7d-8b4b-3bdb599db10d`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 40.93% | 40.76% ± 13.85% | 66.41% |
| ablation_training | completed | directed_ring | large-cnn3-lr3x-bs32 | 129,770 | 51.35% | 51.15% ± 11.14% | 74.23% |
| ablation_training | completed | bidirectional_ring | baseline-lr3x-bs32 | 28,810 | 20.38% | 20.18% ± 10.35% | 61.83% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 40.93% | 19.75% | 40.76% | 20.02% | – | – | – |
| ablation_training | ablation_training | 51.35% | 34.87% | 51.15% | 35.13% | +10.43 | +10.43 | – |
| ablation_training | ablation_training | 20.38% | 10.00% | 20.18% | 10.00% | -30.97 | -20.54 | – |

Agent decisions:

1. ablation_training chosen by policy_direct_random: Random configuration 1/2: model=large, topology=directed_ring, aggregation=metropolis, sync_mode=semi_sync, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_direct_random: Random configuration 2/2: model=small, topology=bidirectional_ring, aggregation=fedavg, sync_mode=async, lr_factor=3.0, batch_size=32.
1. finish_workflow chosen by policy_direct_random: 2 of 2 configurations trained (direct_random).

Model left on every worker: ablation_training (worker4), global val 72.12%, test 71.11%, installed.

### Seed 17 (run `19ebbeb4-77de-48b4-8cfa-ba9a65563bff`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 42.02% | 41.96% ± 9.42% | 68.41% |
| ablation_training | completed | exponential | baseline-lr3x-bs32 | 28,810 | 50.00% | 49.83% ± 5.58% | 67.91% |
| ablation_training | completed | directed_ring | large-cnn3-lr1x-bs64 | 129,770 | 53.37% | 53.01% ± 6.15% | 81.85% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 42.02% | 24.15% | 41.96% | 24.10% | – | – | – |
| ablation_training | ablation_training | 50.00% | 40.25% | 49.83% | 40.20% | +7.97 | +7.97 | – |
| ablation_training | ablation_training | 53.37% | 40.73% | 53.01% | 40.44% | +3.37 | +11.35 | – |

Agent decisions:

1. ablation_training chosen by policy_direct_random: Random configuration 1/2: model=small, topology=exponential, aggregation=fedavg, sync_mode=semi_sync, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_direct_random: Random configuration 2/2: model=large, topology=directed_ring, aggregation=trimmed_mean, sync_mode=sync, lr_factor=1.0, batch_size=64.
1. finish_workflow chosen by policy_direct_random: 2 of 2 configurations trained (direct_random).

Model left on every worker: ablation_training (worker8), global val 61.48%, test 60.64%, installed.

### Seed 42 (run `31bb86cd-ef76-4eff-87e4-571d09cc163d`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 45.81% | 45.59% ± 8.74% | 47.94% |
| ablation_training | completed | star | baseline-lr3x-bs32 | 28,810 | 55.80% | 55.12% ± 5.19% | 50.27% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs64 | 129,770 | 82.70% | 82.82% ± 0.02% | 85.29% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 45.81% | 34.10% | 45.59% | 34.76% | – | – | – |
| ablation_training | ablation_training | 55.80% | 46.72% | 55.12% | 45.88% | +9.99 | +9.99 | – |
| ablation_training | ablation_training | 82.70% | 82.67% | 82.82% | 82.81% | +26.90 | +36.89 | – |

Agent decisions:

1. ablation_training chosen by policy_direct_random: Random configuration 1/2: model=small, topology=star, aggregation=trimmed_mean, sync_mode=semi_sync, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_direct_random: Random configuration 2/2: model=large, topology=mesh, aggregation=metropolis, sync_mode=sync, lr_factor=1.0, batch_size=64.
1. finish_workflow chosen by policy_direct_random: 2 of 2 configurations trained (direct_random).

Model left on every worker: ablation_training (worker6), global val 82.77%, test 82.86%, installed.
