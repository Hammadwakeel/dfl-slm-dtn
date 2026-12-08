# Agentic end-to-end supervisor runs: MNIST, 3 seeds

Generated 2026-12-07 22:59 UTC by `scripts/paper_campaign.py`.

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
| dataset_split | dirichlet_a05 |
| rounds | 5 |
| local_epochs | 3 |
| measure_each_step | True |
| decision_policy | topo_ring |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 94.17% ± 2.27 |
| Best model test accuracy | 95.65% ± 1.25 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 97.95% ± 0.37 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 96.53% | ablation_training | bidirectional_ring | 32,794 | 97.32% ± 1.05% | n/a | 0 / 0 / 0 | 0.36 h |
| 17 | completed | 91.11% | ablation_training | bidirectional_ring | 32,794 | 94.31% ± 3.56% | n/a | 0 / 0 / 0 | 0.38 h |
| 42 | completed | 94.86% | ablation_training | bidirectional_ring | 32,794 | 95.33% ± 1.60% | n/a | 0 / 0 / 0 | 0.39 h |

### Seed 2026 (run `5c5d8682-3477-4d59-b91d-10135b2b19d9`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 96.00% | 96.53% ± 1.62% | 98.14% |
| ablation_training | completed | bidirectional_ring | baseline-lr1x-bs32 | 32,794 | 96.74% | 97.32% ± 1.05% | 98.00% |
| ablation_training | completed | bidirectional_ring | baseline-lr0.3x-bs64 | 32,794 | 95.47% | 95.90% ± 1.64% | 97.33% |
| ablation_training | completed | bidirectional_ring | baseline-lr3x-bs32 | 32,794 | 96.56% | 97.09% ± 1.15% | 98.06% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 96.00% | 92.00% | 96.53% | 92.62% | – | – | – |
| ablation_training | ablation_training | 96.74% | 94.65% | 97.32% | 95.17% | +0.75 | +0.75 | – |
| ablation_training | ablation_training | 95.47% | 92.18% | 95.90% | 92.22% | -1.27 | -0.53 | – |
| ablation_training | ablation_training | 96.56% | 93.60% | 97.09% | 94.52% | +1.09 | +0.56 | – |

Agent decisions:

1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 2: TPE, structure fixed: lr x0.3, batch 64.
1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 3: TPE, structure fixed: lr x3, batch 32.
1. finish_workflow chosen by policy_topo_ring: 3 of 3 configurations trained (topo_ring).

Model left on every worker: ablation_training (worker1), global val 98.02%, test 98.46%, installed.

### Seed 17 (run `cc1cdffe-f903-43b9-b4d3-0b7ad3f738ea`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 90.90% | 91.11% ± 3.54% | 96.89% |
| ablation_training | completed | bidirectional_ring | baseline-lr1x-bs32 | 32,794 | 94.25% | 94.31% ± 3.56% | 97.93% |
| ablation_training | completed | bidirectional_ring | baseline-lr3x-bs64 | 32,794 | 93.00% | 93.16% ± 4.92% | 98.07% |
| ablation_training | completed | bidirectional_ring | baseline-lr0.3x-bs32 | 32,794 | 93.71% | 93.69% ± 3.40% | 97.94% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 90.90% | 86.65% | 91.11% | 86.25% | – | – | – |
| ablation_training | ablation_training | 94.25% | 88.30% | 94.31% | 88.18% | +3.35 | +3.35 | – |
| ablation_training | ablation_training | 93.00% | 85.05% | 93.16% | 84.77% | -1.25 | +2.10 | – |
| ablation_training | ablation_training | 93.71% | 87.61% | 93.69% | 87.37% | +0.71 | +2.80 | – |

Agent decisions:

1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 2: TPE, structure fixed: lr x3, batch 64.
1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 3: TPE, structure fixed: lr x0.3, batch 32.
1. finish_workflow chosen by policy_topo_ring: 3 of 3 configurations trained (topo_ring).

Model left on every worker: ablation_training (worker3), global val 97.33%, test 97.77%, installed.

### Seed 42 (run `3683af15-2956-4371-90df-b6e4ac6f98be`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 94.64% | 94.86% ± 2.98% | 95.93% |
| ablation_training | completed | bidirectional_ring | baseline-lr1x-bs32 | 32,794 | 94.71% | 94.93% ± 2.99% | 96.29% |
| ablation_training | completed | bidirectional_ring | baseline-lr3x-bs64 | 32,794 | 94.17% | 94.24% ± 3.41% | 95.92% |
| ablation_training | completed | bidirectional_ring | baseline-lr0.3x-bs32 | 32,794 | 95.00% | 95.33% ± 1.60% | 96.22% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 94.64% | 89.68% | 94.86% | 89.39% | – | – | – |
| ablation_training | ablation_training | 94.71% | 89.25% | 94.93% | 89.26% | +0.07 | +0.07 | – |
| ablation_training | ablation_training | 94.17% | 87.96% | 94.24% | 87.88% | -0.54 | -0.47 | – |
| ablation_training | ablation_training | 95.00% | 92.87% | 95.33% | 92.76% | +0.83 | +0.35 | – |

Agent decisions:

1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 2: TPE, structure fixed: lr x3, batch 64.
1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 3: TPE, structure fixed: lr x0.3, batch 32.
1. finish_workflow chosen by policy_topo_ring: 3 of 3 configurations trained (topo_ring).

Model left on every worker: ablation_training (worker6), global val 97.28%, test 97.62%, installed.
