# Agentic end-to-end supervisor runs: FEMNIST, 3 seeds

Generated 2026-12-26 09:19 UTC by `scripts/paper_campaign.py`.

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
| dataset_split | dirichlet_a01 |
| rounds | 15 |
| local_epochs | 5 |
| measure_each_step | True |
| decision_policy | topo_ring |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 37.71% ± 2.85 |
| Best model test accuracy | 39.43% ± 2.89 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 47.04% ± 1.83 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 41.20% | ablation_training | bidirectional_ring | 35,518 | 43.50% ± 2.84% | n/a | 0 / 0 / 0 | 0.50 h |
| 17 | completed | 34.22% | ablation_training | bidirectional_ring | 35,518 | 37.07% ± 4.74% | n/a | 0 / 0 / 0 | 0.55 h |
| 42 | completed | 37.72% | Baseline | directed_ring | 35,518 | 37.72% ± 5.03% | n/a | 0 / 0 / 0 | 0.54 h |

### Seed 2026 (run `d984e416-b075-4f48-a5d8-d7784f63cd55`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 41.32% | 41.20% ± 3.01% | 57.84% |
| ablation_training | completed | bidirectional_ring | baseline-lr1x-bs32 | 35,518 | 43.58% | 43.50% ± 2.84% | 67.78% |
| ablation_training | completed | bidirectional_ring | baseline-lr3x-bs32 | 35,518 | 43.00% | 42.91% ± 4.69% | 69.81% |
| ablation_training | completed | bidirectional_ring | baseline-lr1x-bs64 | 35,518 | 39.68% | 39.31% ± 5.95% | 62.67% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 41.32% | 37.54% | 41.20% | 36.86% | – | – | – |
| ablation_training | ablation_training | 43.58% | 39.69% | 43.50% | 39.67% | +2.27 | +2.27 | – |
| ablation_training | ablation_training | 43.00% | 34.04% | 42.91% | 33.84% | -0.59 | +1.68 | – |
| ablation_training | ablation_training | 39.68% | 29.27% | 39.31% | 29.33% | -3.32 | -1.64 | – |

Agent decisions:

1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 2: TPE, structure fixed: lr x3, batch 32.
1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 3: TPE, structure fixed: lr x1, batch 64.
1. finish_workflow chosen by policy_topo_ring: 3 of 3 configurations trained (topo_ring).

Model left on every worker: ablation_training (worker1), global val 48.51%, test 49.29%, installed.

### Seed 17 (run `9be9b8d7-1d05-4984-adc2-d540cda9e9f0`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 34.41% | 34.22% ± 4.93% | 34.20% |
| ablation_training | completed | bidirectional_ring | baseline-lr1x-bs32 | 35,518 | 34.31% | 34.26% ± 4.07% | 56.68% |
| ablation_training | completed | bidirectional_ring | baseline-lr0.3x-bs64 | 35,518 | 37.34% | 37.07% ± 4.74% | 65.03% |
| ablation_training | completed | bidirectional_ring | baseline-lr3x-bs64 | 35,518 | 34.73% | 34.40% ± 7.03% | 59.42% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 34.41% | 27.44% | 34.22% | 27.46% | – | – | – |
| ablation_training | ablation_training | 34.31% | 28.95% | 34.26% | 28.73% | -0.10 | -0.10 | – |
| ablation_training | ablation_training | 37.34% | 29.64% | 37.07% | 29.86% | +3.03 | +2.93 | – |
| ablation_training | ablation_training | 34.73% | 22.39% | 34.40% | 22.91% | -2.60 | +0.32 | – |

Agent decisions:

1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 2: TPE, structure fixed: lr x0.3, batch 64.
1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 3: TPE, structure fixed: lr x3, batch 64.
1. finish_workflow chosen by policy_topo_ring: 3 of 3 configurations trained (topo_ring).

Model left on every worker: ablation_training (worker5), global val 46.74%, test 47.01%, installed.

### Seed 42 (run `cc457fe3-5187-46e4-8536-cdae2ebb26a4`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 37.69% | 37.72% ± 5.03% | 53.44% |
| ablation_training | completed | bidirectional_ring | baseline-lr1x-bs32 | 35,518 | 36.57% | 36.39% ± 8.64% | 65.51% |
| ablation_training | completed | bidirectional_ring | baseline-lr1x-bs64 | 35,518 | 37.16% | 37.03% ± 11.40% | 64.62% |
| ablation_training | completed | bidirectional_ring | baseline-lr3x-bs64 | 35,518 | 36.86% | 36.75% ± 10.51% | 71.21% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 37.69% | 30.92% | 37.72% | 31.29% | – | – | – |
| ablation_training | ablation_training | 36.57% | 26.64% | 36.39% | 26.59% | -1.12 | -1.12 | – |
| ablation_training | ablation_training | 37.16% | 21.02% | 37.03% | 21.15% | +0.60 | -0.53 | – |
| ablation_training | ablation_training | 36.86% | 21.80% | 36.75% | 22.25% | -0.31 | -0.83 | – |

Agent decisions:

1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 2: TPE, structure fixed: lr x1, batch 64.
1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 3: TPE, structure fixed: lr x3, batch 64.
1. finish_workflow chosen by policy_topo_ring: 3 of 3 configurations trained (topo_ring).

Model left on every worker: Baseline (worker3), global val 45.21%, test 44.80%, installed.
