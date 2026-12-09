# Agentic end-to-end supervisor runs: FEMNIST, 3 seeds

Generated 2026-12-09 09:04 UTC by `scripts/paper_campaign.py`.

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
| decision_policy | topo_ring |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 68.73% ± 1.79 |
| Best model test accuracy | 70.74% ± 1.92 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 72.62% ± 1.54 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 66.30% | ablation_training | bidirectional_ring | 35,518 | 68.54% ± 2.01% | n/a | 0 / 0 / 0 | 0.47 h |
| 17 | completed | 70.55% | ablation_training | bidirectional_ring | 35,518 | 73.21% ± 0.84% | n/a | 0 / 0 / 0 | 0.47 h |
| 42 | completed | 69.35% | ablation_training | bidirectional_ring | 35,518 | 70.45% ± 3.06% | n/a | 0 / 0 / 0 | 0.43 h |

### Seed 2026 (run `c19e5000-c961-408a-89f2-09556ee68c83`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 66.88% | 66.30% ± 3.61% | 75.86% |
| ablation_training | completed | bidirectional_ring | baseline-lr1x-bs32 | 35,518 | 68.43% | 67.74% ± 1.00% | 74.82% |
| ablation_training | completed | bidirectional_ring | baseline-lr3x-bs32 | 35,518 | 66.65% | 65.96% ± 1.26% | 72.54% |
| ablation_training | completed | bidirectional_ring | baseline-lr1x-bs64 | 35,518 | 69.11% | 68.54% ± 2.01% | 75.04% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 66.88% | 59.34% | 66.30% | 58.76% | – | – | – |
| ablation_training | ablation_training | 68.43% | 66.99% | 67.74% | 66.39% | +1.55 | +1.55 | – |
| ablation_training | ablation_training | 66.65% | 64.84% | 65.96% | 63.98% | -1.78 | -0.23 | – |
| ablation_training | ablation_training | 69.11% | 64.39% | 68.54% | 64.02% | +2.46 | +2.23 | – |

Agent decisions:

1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 2: TPE, structure fixed: lr x3, batch 32.
1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 3: TPE, structure fixed: lr x1, batch 64.
1. finish_workflow chosen by policy_topo_ring: 3 of 3 configurations trained (topo_ring).

Model left on every worker: ablation_training (worker3), global val 71.18%, test 70.46%, installed.

### Seed 17 (run `853317b8-8ee3-4a00-8ffc-16be9d205f76`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 70.85% | 70.55% ± 2.20% | 76.42% |
| ablation_training | completed | bidirectional_ring | baseline-lr1x-bs32 | 35,518 | 73.69% | 73.21% ± 0.84% | 75.91% |
| ablation_training | completed | bidirectional_ring | baseline-lr0.3x-bs64 | 35,518 | 72.61% | 72.39% ± 1.21% | 75.90% |
| ablation_training | completed | bidirectional_ring | baseline-lr3x-bs32 | 35,518 | 72.10% | 71.94% ± 2.35% | 75.84% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 70.85% | 67.88% | 70.55% | 67.34% | – | – | – |
| ablation_training | ablation_training | 73.69% | 72.73% | 73.21% | 72.13% | +2.83 | +2.83 | – |
| ablation_training | ablation_training | 72.61% | 70.26% | 72.39% | 69.99% | -1.07 | +1.76 | – |
| ablation_training | ablation_training | 72.10% | 68.43% | 71.94% | 68.07% | -0.52 | +1.24 | – |

Agent decisions:

1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 2: TPE, structure fixed: lr x0.3, batch 64.
1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 3: TPE, structure fixed: lr x3, batch 32.
1. finish_workflow chosen by policy_topo_ring: 3 of 3 configurations trained (topo_ring).

Model left on every worker: ablation_training (worker7), global val 74.66%, test 73.90%, installed.

### Seed 42 (run `7367ced5-3bb1-400c-a7a7-b981ffe02c59`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 69.73% | 69.35% ± 4.66% | 78.52% |
| ablation_training | completed | bidirectional_ring | baseline-lr1x-bs32 | 35,518 | 70.10% | 70.03% ± 3.41% | 76.07% |
| ablation_training | completed | bidirectional_ring | baseline-lr0.3x-bs64 | 35,518 | 70.96% | 70.45% ± 3.06% | 77.77% |
| ablation_training | completed | bidirectional_ring | baseline-lr3x-bs64 | 35,518 | 68.16% | 67.91% ± 4.12% | 75.83% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 69.73% | 58.68% | 69.35% | 58.35% | – | – | – |
| ablation_training | ablation_training | 70.10% | 62.83% | 70.03% | 62.87% | +0.37 | +0.37 | – |
| ablation_training | ablation_training | 70.96% | 63.84% | 70.45% | 63.56% | +0.86 | +1.23 | – |
| ablation_training | ablation_training | 68.16% | 61.94% | 67.91% | 61.61% | -2.80 | -1.57 | – |

Agent decisions:

1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 2: TPE, structure fixed: lr x0.3, batch 64.
1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 3: TPE, structure fixed: lr x3, batch 64.
1. finish_workflow chosen by policy_topo_ring: 3 of 3 configurations trained (topo_ring).

Model left on every worker: ablation_training (worker6), global val 74.30%, test 73.51%, installed.
