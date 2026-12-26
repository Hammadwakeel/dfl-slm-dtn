# Agentic end-to-end supervisor runs: MNIST, 3 seeds

Generated 2026-12-25 13:57 UTC by `scripts/paper_campaign.py`.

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
| decision_policy | topo_ring |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 53.26% ± 6.31 |
| Best model test accuracy | 59.51% ± 6.99 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 65.90% ± 9.38 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 59.64% | ablation_training | bidirectional_ring | 32,794 | 67.66% ± 8.06% | n/a | 0 / 0 / 0 | 0.29 h |
| 17 | completed | 44.68% | ablation_training | bidirectional_ring | 32,794 | 50.59% ± 3.62% | n/a | 0 / 0 / 0 | 0.33 h |
| 42 | completed | 55.48% | ablation_training | bidirectional_ring | 32,794 | 60.26% ± 2.83% | n/a | 0 / 0 / 0 | 0.49 h |

### Seed 2026 (run `c88d322f-c49c-4c3d-afca-1faf85fabf2a`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 59.13% | 59.64% ± 10.35% | 73.14% |
| ablation_training | completed | bidirectional_ring | baseline-lr1x-bs32 | 32,794 | 64.55% | 65.72% ± 7.49% | 85.05% |
| ablation_training | completed | bidirectional_ring | baseline-lr1x-bs64 | 32,794 | 66.87% | 67.66% ± 8.06% | 89.57% |
| ablation_training | completed | bidirectional_ring | baseline-lr3x-bs64 | 32,794 | 63.44% | 63.82% ± 6.23% | 90.71% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 59.13% | 45.14% | 59.64% | 45.16% | – | – | – |
| ablation_training | ablation_training | 64.55% | 52.24% | 65.72% | 52.77% | +5.42 | +5.42 | – |
| ablation_training | ablation_training | 66.87% | 54.43% | 67.66% | 54.84% | +2.32 | +7.74 | – |
| ablation_training | ablation_training | 63.44% | 53.11% | 63.82% | 52.83% | -3.43 | +4.30 | – |

Agent decisions:

1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 2: TPE, structure fixed: lr x1, batch 64.
1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 3: TPE, structure fixed: lr x3, batch 64.
1. finish_workflow chosen by policy_topo_ring: 3 of 3 configurations trained (topo_ring).

Model left on every worker: ablation_training (worker2), global val 76.86%, test 77.78%, installed.

### Seed 17 (run `73440371-45c4-4aa2-8a1c-bf290c98d50f`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 44.58% | 44.68% ± 4.46% | 64.15% |
| ablation_training | completed | bidirectional_ring | baseline-lr1x-bs32 | 32,794 | 50.01% | 50.30% ± 5.98% | 86.69% |
| ablation_training | completed | bidirectional_ring | baseline-lr0.3x-bs64 | 32,794 | 50.77% | 50.59% ± 3.62% | 88.05% |
| ablation_training | completed | bidirectional_ring | baseline-lr3x-bs64 | 32,794 | 48.60% | 49.15% ± 6.74% | 81.72% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 44.58% | 39.49% | 44.68% | 39.16% | – | – | – |
| ablation_training | ablation_training | 50.01% | 41.21% | 50.30% | 41.13% | +5.43 | +5.43 | – |
| ablation_training | ablation_training | 50.77% | 43.94% | 50.59% | 43.92% | +0.76 | +6.18 | – |
| ablation_training | ablation_training | 48.60% | 40.84% | 49.15% | 41.86% | -2.17 | +4.02 | – |

Agent decisions:

1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 2: TPE, structure fixed: lr x0.3, batch 64.
1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 3: TPE, structure fixed: lr x3, batch 64.
1. finish_workflow chosen by policy_topo_ring: 3 of 3 configurations trained (topo_ring).

Model left on every worker: ablation_training (worker5), global val 55.09%, test 54.84%, installed.

### Seed 42 (run `15f0453a-9554-4a32-bb69-b13dbb259d92`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 55.46% | 55.48% ± 6.10% | 78.36% |
| ablation_training | completed | bidirectional_ring | baseline-lr1x-bs32 | 32,794 | 54.23% | 54.62% ± 7.32% | 77.24% |
| ablation_training | completed | bidirectional_ring | baseline-lr3x-bs64 | 32,794 | 52.20% | 52.36% ± 8.95% | 71.10% |
| ablation_training | completed | bidirectional_ring | baseline-lr0.3x-bs32 | 32,794 | 59.97% | 60.26% ± 2.83% | 85.15% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 55.46% | 39.87% | 55.48% | 39.85% | – | – | – |
| ablation_training | ablation_training | 54.23% | 40.96% | 54.62% | 41.29% | -1.23 | -1.23 | – |
| ablation_training | ablation_training | 52.20% | 36.92% | 52.36% | 37.39% | -2.03 | -3.26 | – |
| ablation_training | ablation_training | 59.97% | 56.69% | 60.26% | 56.94% | +7.78 | +4.52 | – |

Agent decisions:

1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 2: TPE, structure fixed: lr x3, batch 64.
1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 3: TPE, structure fixed: lr x0.3, batch 32.
1. finish_workflow chosen by policy_topo_ring: 3 of 3 configurations trained (topo_ring).

Model left on every worker: ablation_training (worker6), global val 65.18%, test 65.08%, installed.
