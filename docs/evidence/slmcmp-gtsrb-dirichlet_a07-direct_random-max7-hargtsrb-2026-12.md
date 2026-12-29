# Agentic end-to-end supervisor runs: GTSRB, 3 seeds

Generated 2026-12-29 18:33 UTC by `scripts/paper_campaign.py`.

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
| dataset_split | dirichlet_a07 |
| rounds | 15 |
| local_epochs | 5 |
| measure_each_step | True |
| decision_policy | direct_random |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 86.51% ± 0.09 |
| Best model test accuracy | 94.91% ± 1.96 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 96.35% ± 0.86 |
| Target met (seeds) | 1 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 86.44% | ablation_training | mesh | 132,715 | 97.57% ± 0.04% | n/a | 0 / 0 / 0 | 0.68 h |
| 17 | completed | 86.63% | ablation_training | directed_ring | 132,715 | 94.26% ± 1.53% | n/a | 0 / 0 / 0 | 0.55 h |
| 42 | completed | 86.47% | ablation_training | directed_ring | 132,715 | 92.90% ± 2.14% | n/a | 0 / 0 / 0 | 0.30 h |

### Seed 2026 (run `2733f1dc-25c0-4de8-bd10-22bf793e3e14`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 33,643 | 91.24% | 86.44% ± 1.88% | 93.71% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs32 | 132,715 | 99.83% | 97.57% ± 0.04% | 99.83% |
| ablation_training | completed | star | baseline-lr3x-bs32 | 33,643 | 92.43% | 86.28% ± 2.40% | 95.51% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 91.24% | 87.12% | 86.44% | 84.09% | – | – | – |
| ablation_training | ablation_training | 99.83% | 99.80% | 97.57% | 97.51% | +8.59 | +8.59 | – |
| ablation_training | ablation_training | 92.43% | 88.34% | 86.28% | 81.98% | -7.40 | +1.19 | – |

Agent decisions:

1. ablation_training chosen by policy_direct_random: Random configuration 1/2: model=large, topology=mesh, aggregation=uniform, sync_mode=semi_sync, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_direct_random: Random configuration 2/2: model=small, topology=star, aggregation=uniform, sync_mode=sync, lr_factor=3.0, batch_size=32.
1. finish_workflow chosen by policy_direct_random: 2 of 2 configurations trained (direct_random).

Model left on every worker: ablation_training (worker2), global val 99.85%, test 97.56%, installed.

### Seed 17 (run `6446db52-22ee-4283-82b0-19ad4875ba97`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 33,643 | 91.27% | 86.63% ± 2.21% | 93.82% |
| ablation_training | completed | mesh | baseline-lr0.3x-bs32 | 33,643 | 94.19% | 87.44% ± 0.26% | 93.82% |
| ablation_training | completed | directed_ring | large-cnn3-lr0.3x-bs32 | 132,715 | 98.36% | 94.26% ± 1.53% | 99.17% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 91.27% | 88.24% | 86.63% | 83.30% | – | – | – |
| ablation_training | ablation_training | 94.19% | 93.75% | 87.44% | 86.94% | +2.92 | +2.92 | – |
| ablation_training | ablation_training | 98.36% | 97.55% | 94.26% | 91.77% | +4.17 | +7.09 | – |

Agent decisions:

1. ablation_training chosen by policy_direct_random: Random configuration 1/2: model=small, topology=mesh, aggregation=fedavg, sync_mode=async, lr_factor=0.3, batch_size=32.
1. ablation_training chosen by policy_direct_random: Random configuration 2/2: model=large, topology=directed_ring, aggregation=uniform, sync_mode=async, lr_factor=0.3, batch_size=32.
1. finish_workflow chosen by policy_direct_random: 2 of 2 configurations trained (direct_random).

Model left on every worker: ablation_training (worker6), global val 99.18%, test 95.73%, installed.

### Seed 42 (run `2cc34def-7d01-4e1a-9b40-e6bded208621`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 33,643 | 91.19% | 86.47% ± 1.30% | 95.17% |
| ablation_training | completed | directed_ring | large-cnn3-lr3x-bs32 | 132,715 | 95.39% | 91.93% ± 1.67% | 98.66% |
| ablation_training | completed | directed_ring | large-cnn3-lr1x-bs32 | 132,715 | 95.96% | 92.90% ± 2.14% | 99.04% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 91.19% | 88.24% | 86.47% | 84.08% | – | – | – |
| ablation_training | ablation_training | 95.39% | 92.09% | 91.93% | 89.39% | +4.20 | +4.20 | – |
| ablation_training | ablation_training | 95.96% | 91.79% | 92.90% | 88.73% | +0.57 | +4.78 | – |

Agent decisions:

1. ablation_training chosen by policy_direct_random: Random configuration 1/2: model=large, topology=directed_ring, aggregation=fedavg, sync_mode=async, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_direct_random: Random configuration 2/2: model=large, topology=directed_ring, aggregation=fedavg, sync_mode=async, lr_factor=1.0, batch_size=32.
1. finish_workflow chosen by policy_direct_random: 2 of 2 configurations trained (direct_random).

Model left on every worker: ablation_training (worker4), global val 98.55%, test 95.75%, installed.
