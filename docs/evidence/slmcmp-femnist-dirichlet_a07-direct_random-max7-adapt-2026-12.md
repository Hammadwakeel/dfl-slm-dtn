# Agentic end-to-end supervisor runs: FEMNIST, 3 seeds

Generated 2026-12-14 20:12 UTC by `scripts/paper_campaign.py`.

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
| dataset_split | dirichlet_a07 |
| rounds | 15 |
| local_epochs | 5 |
| measure_each_step | True |
| decision_policy | direct_random |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 72.98% ± 0.96 |
| Best model test accuracy | 80.44% ± 2.50 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 80.95% ± 2.03 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 71.78% | ablation_training | mesh | 35,518 | 80.08% ± 0.04% | n/a | 0 / 0 / 0 | 0.35 h |
| 17 | completed | 73.03% | ablation_training | mesh | 133,150 | 83.67% ± 0.40% | n/a | 0 / 0 / 0 | 0.32 h |
| 42 | completed | 74.14% | ablation_training | bidirectional_ring | 133,150 | 77.57% ± 1.33% | n/a | 0 / 0 / 0 | 0.33 h |

### Seed 2026 (run `a552ad62-511e-46d9-8abc-5e6fc5813f6e`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 71.91% | 71.78% ± 2.32% | 78.06% |
| ablation_training | completed | exponential | baseline-lr1x-bs32 | 35,518 | 79.40% | 79.13% ± 0.69% | 80.21% |
| ablation_training | completed | mesh | baseline-lr0.3x-bs32 | 35,518 | 80.54% | 80.08% ± 0.04% | 79.84% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 71.91% | 68.06% | 71.78% | 67.92% | – | – | – |
| ablation_training | ablation_training | 79.40% | 78.30% | 79.13% | 78.25% | +7.49 | +7.49 | – |
| ablation_training | ablation_training | 80.54% | 80.48% | 80.08% | 80.02% | +1.15 | +8.64 | – |

Agent decisions:

1. ablation_training chosen by policy_direct_random: Random configuration 1/2: model=small, topology=exponential, aggregation=fedavg, sync_mode=semi_sync, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_direct_random: Random configuration 2/2: model=small, topology=mesh, aggregation=trimmed_mean, sync_mode=sync, lr_factor=0.3, batch_size=32.
1. finish_workflow chosen by policy_direct_random: 2 of 2 configurations trained (direct_random).

Model left on every worker: ablation_training (worker5), global val 80.58%, test 80.06%, installed.

### Seed 17 (run `a9c22d74-8678-4cf3-82af-6427cd69954b`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 73.37% | 73.03% ± 4.55% | 79.25% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs64 | 133,150 | 83.54% | 83.67% ± 0.40% | 83.61% |
| ablation_training | completed | bidirectional_ring | baseline-lr1x-bs32 | 35,518 | 72.49% | 72.27% ± 3.86% | 77.75% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 73.37% | 64.98% | 73.03% | 65.26% | – | – | – |
| ablation_training | ablation_training | 83.54% | 82.83% | 83.67% | 82.61% | +10.17 | +10.17 | – |
| ablation_training | ablation_training | 72.49% | 66.23% | 72.27% | 66.45% | -11.05 | -0.89 | – |

Agent decisions:

1. ablation_training chosen by policy_direct_random: Random configuration 1/2: model=large, topology=mesh, aggregation=trimmed_mean, sync_mode=async, lr_factor=1.0, batch_size=64.
1. ablation_training chosen by policy_direct_random: Random configuration 2/2: model=small, topology=bidirectional_ring, aggregation=uniform, sync_mode=semi_sync, lr_factor=1.0, batch_size=32.
1. finish_workflow chosen by policy_direct_random: 2 of 2 configurations trained (direct_random).

Model left on every worker: ablation_training (worker4), global val 83.78%, test 83.76%, installed.

### Seed 42 (run `35748416-440a-46f3-9662-d64cb497dd2b`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 74.39% | 74.14% ± 1.41% | 78.19% |
| ablation_training | completed | chain | large-cnn3-lr3x-bs64 | 133,150 | 76.97% | 76.51% ± 1.01% | 81.62% |
| ablation_training | completed | bidirectional_ring | large-cnn3-lr3x-bs32 | 133,150 | 77.51% | 77.57% ± 1.33% | 81.44% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 74.39% | 72.46% | 74.14% | 70.92% | – | – | – |
| ablation_training | ablation_training | 76.97% | 75.40% | 76.51% | 74.27% | +2.58 | +2.58 | – |
| ablation_training | ablation_training | 77.51% | 75.40% | 77.57% | 75.35% | +0.54 | +3.12 | – |

Agent decisions:

1. ablation_training chosen by policy_direct_random: Random configuration 1/2: model=large, topology=chain, aggregation=uniform, sync_mode=sync, lr_factor=3.0, batch_size=64.
1. ablation_training chosen by policy_direct_random: Random configuration 2/2: model=large, topology=bidirectional_ring, aggregation=fedavg, sync_mode=async, lr_factor=3.0, batch_size=32.
1. finish_workflow chosen by policy_direct_random: 2 of 2 configurations trained (direct_random).

Model left on every worker: ablation_training (worker6), global val 79.31%, test 79.04%, installed.
