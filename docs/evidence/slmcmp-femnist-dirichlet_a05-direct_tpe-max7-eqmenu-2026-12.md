# Agentic end-to-end supervisor runs: FEMNIST, 3 seeds

Generated 2026-12-18 22:10 UTC by `scripts/paper_campaign.py`.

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
| dataset_split | dirichlet_a05 |
| rounds | 15 |
| local_epochs | 5 |
| measure_each_step | True |
| decision_policy | direct_tpe |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 69.20% ± 0.62 |
| Best model test accuracy | 74.70% ± 4.41 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 76.58% ± 4.51 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 68.71% | Baseline | directed_ring | 35,518 | 68.71% ± 0.95% | n/a | 0 / 0 / 0 | 0.43 h |
| 17 | completed | 70.08% | ablation_training | bidirectional_ring | 133,150 | 76.22% ± 3.04% | n/a | 0 / 0 / 0 | 0.48 h |
| 42 | completed | 68.82% | ablation_training | exponential | 133,150 | 79.19% ± 1.37% | n/a | 0 / 0 / 0 | 0.41 h |

### Seed 2026 (run `a0291b94-bb91-401a-90c6-5b34b458f297`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 69.32% | 68.71% ± 0.95% | 76.85% |
| ablation_training | completed | directed_ring | baseline-lr0.3x-bs32 | 35,518 | 67.65% | 67.72% ± 2.44% | 75.80% |
| ablation_training | completed | star | baseline-lr1x-bs32 | 35,518 | 68.55% | 68.08% ± 2.44% | 76.87% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs64 | 35,518 | 65.92% | 65.43% ± 4.70% | 76.66% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 69.32% | 67.58% | 68.71% | 67.29% | – | – | – |
| ablation_training | ablation_training | 67.65% | 62.28% | 67.72% | 62.22% | -1.66 | -1.66 | – |
| ablation_training | ablation_training | 68.55% | 64.28% | 68.08% | 64.17% | +0.89 | -0.77 | – |
| ablation_training | ablation_training | 65.92% | 57.03% | 65.43% | 56.07% | -2.63 | -3.40 | – |

Agent decisions:

1. ablation_training chosen by policy_direct_tpe: TPE over the SLM Agent's space 1/3: model=small, topology=directed_ring, aggregation=fedavg, sync_mode=semi_sync, lr_factor=0.3, batch_size=32.
1. ablation_training chosen by policy_direct_tpe: TPE over the SLM Agent's space 2/3: model=small, topology=star, aggregation=fedavg, sync_mode=semi_sync, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_direct_tpe: TPE over the SLM Agent's space 3/3: model=small, topology=directed_ring, aggregation=trimmed_mean, sync_mode=async, lr_factor=1.0, batch_size=64.
1. finish_workflow chosen by policy_direct_tpe: 3 of 3 configurations trained (direct_tpe).

Model left on every worker: Baseline (worker3), global val 70.86%, test 70.30%, installed.

### Seed 17 (run `acaf7b67-2deb-4102-93fb-8c9f39529218`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 70.01% | 70.08% ± 2.27% | 76.06% |
| ablation_training | completed | directed_ring | large-cnn3-lr3x-bs32 | 133,150 | 72.17% | 72.06% ± 4.98% | 81.24% |
| ablation_training | completed | directed_ring | large-cnn3-lr1x-bs32 | 133,150 | 73.74% | 73.61% ± 4.07% | 81.18% |
| ablation_training | completed | bidirectional_ring | large-cnn3-lr1x-bs32 | 133,150 | 76.70% | 76.22% ± 3.04% | 82.26% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 70.01% | 66.74% | 70.08% | 67.61% | – | – | – |
| ablation_training | ablation_training | 72.17% | 62.51% | 72.06% | 61.70% | +2.15 | +2.15 | – |
| ablation_training | ablation_training | 73.74% | 65.74% | 73.61% | 66.25% | +1.57 | +3.72 | – |
| ablation_training | ablation_training | 76.70% | 69.06% | 76.22% | 69.08% | +2.97 | +6.69 | – |

Agent decisions:

1. ablation_training chosen by policy_direct_tpe: TPE over the SLM Agent's space 1/3: model=large, topology=directed_ring, aggregation=uniform, sync_mode=async, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_direct_tpe: TPE over the SLM Agent's space 2/3: model=large, topology=directed_ring, aggregation=uniform, sync_mode=async, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_direct_tpe: TPE over the SLM Agent's space 3/3: model=large, topology=bidirectional_ring, aggregation=uniform, sync_mode=async, lr_factor=1.0, batch_size=32.
1. finish_workflow chosen by policy_direct_tpe: 3 of 3 configurations trained (direct_tpe).

Model left on every worker: ablation_training (worker6), global val 79.61%, test 78.76%, installed.

### Seed 42 (run `0d9ffd85-9d03-4f4e-9423-7355ac8d95e3`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 69.24% | 68.82% ± 4.39% | 77.56% |
| ablation_training | completed | star | baseline-lr1x-bs32 | 35,518 | 72.70% | 72.75% ± 2.79% | 80.24% |
| ablation_training | completed | exponential | large-cnn3-lr0.3x-bs64 | 133,150 | 79.40% | 79.19% ± 1.37% | 82.24% |
| ablation_training | completed | exponential | baseline-lr0.3x-bs64 | 35,518 | 70.94% | 70.59% ± 6.62% | 78.65% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 69.24% | 61.53% | 68.82% | 61.12% | – | – | – |
| ablation_training | ablation_training | 72.70% | 67.08% | 72.75% | 67.42% | +3.46 | +3.46 | – |
| ablation_training | ablation_training | 79.40% | 77.21% | 79.19% | 76.68% | +6.71 | +10.16 | – |
| ablation_training | ablation_training | 70.94% | 53.46% | 70.59% | 53.60% | -8.47 | +1.70 | – |

Agent decisions:

1. ablation_training chosen by policy_direct_tpe: TPE over the SLM Agent's space 1/3: model=small, topology=star, aggregation=fedavg, sync_mode=semi_sync, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_direct_tpe: TPE over the SLM Agent's space 2/3: model=large, topology=exponential, aggregation=trimmed_mean, sync_mode=async, lr_factor=0.3, batch_size=64.
1. ablation_training chosen by policy_direct_tpe: TPE over the SLM Agent's space 3/3: model=small, topology=exponential, aggregation=trimmed_mean, sync_mode=async, lr_factor=0.3, batch_size=64.
1. finish_workflow chosen by policy_direct_tpe: 3 of 3 configurations trained (direct_tpe).

Model left on every worker: ablation_training (worker6), global val 80.65%, test 80.68%, installed.
