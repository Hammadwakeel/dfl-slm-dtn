# Agentic end-to-end supervisor runs: FASHION_MNIST, 3 seeds

Generated 2026-12-26 23:52 UTC by `scripts/paper_campaign.py`.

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
| dataset_split | dirichlet_a07 |
| rounds | 10 |
| local_epochs | 5 |
| measure_each_step | True |
| decision_policy | topo_ring |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 81.31% ± 1.47 |
| Best model test accuracy | 83.26% ± 0.67 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 85.69% ± 0.50 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 82.57% | ablation_training | bidirectional_ring | 28,810 | 84.05% ± 1.82% | n/a | 0 / 0 / 0 | 0.31 h |
| 17 | completed | 79.25% | ablation_training | bidirectional_ring | 28,810 | 82.41% ± 1.40% | n/a | 0 / 0 / 0 | 0.35 h |
| 42 | completed | 82.13% | ablation_training | bidirectional_ring | 28,810 | 83.33% ± 2.08% | n/a | 0 / 0 / 0 | 0.36 h |

### Seed 2026 (run `3943581a-11e5-48a5-9496-99bdb8c3df3a`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 83.14% | 82.57% ± 2.07% | 87.28% |
| ablation_training | completed | bidirectional_ring | baseline-lr1x-bs32 | 28,810 | 83.12% | 82.70% ± 2.08% | 87.70% |
| ablation_training | completed | bidirectional_ring | baseline-lr3x-bs64 | 28,810 | 79.52% | 78.83% ± 3.77% | 83.68% |
| ablation_training | completed | bidirectional_ring | baseline-lr0.3x-bs32 | 28,810 | 84.74% | 84.05% ± 1.82% | 88.62% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 83.14% | 79.67% | 82.57% | 78.65% | – | – | – |
| ablation_training | ablation_training | 83.12% | 80.48% | 82.70% | 80.00% | -0.02 | -0.02 | – |
| ablation_training | ablation_training | 79.52% | 71.37% | 78.83% | 71.49% | -3.60 | -3.62 | – |
| ablation_training | ablation_training | 84.74% | 82.10% | 84.05% | 81.27% | +5.22 | +1.60 | – |

Agent decisions:

1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 2: TPE, structure fixed: lr x3, batch 64.
1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 3: TPE, structure fixed: lr x0.3, batch 32.
1. finish_workflow chosen by policy_topo_ring: 3 of 3 configurations trained (topo_ring).

Model left on every worker: ablation_training (worker1), global val 86.78%, test 86.04%, installed.

### Seed 17 (run `b87d3cf8-8621-4055-8f21-e5a28ef04d0f`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 80.20% | 79.25% ± 4.39% | 82.97% |
| ablation_training | completed | bidirectional_ring | baseline-lr1x-bs32 | 28,810 | 82.99% | 82.06% ± 2.11% | 85.47% |
| ablation_training | completed | bidirectional_ring | baseline-lr0.3x-bs64 | 28,810 | 83.29% | 82.41% ± 1.40% | 85.52% |
| ablation_training | completed | bidirectional_ring | baseline-lr3x-bs64 | 28,810 | 74.33% | 73.92% ± 4.75% | 77.41% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 80.20% | 71.30% | 79.25% | 70.84% | – | – | – |
| ablation_training | ablation_training | 82.99% | 77.78% | 82.06% | 77.71% | +2.79 | +2.79 | – |
| ablation_training | ablation_training | 83.29% | 79.72% | 82.41% | 79.99% | +0.30 | +3.09 | – |
| ablation_training | ablation_training | 74.33% | 67.02% | 73.92% | 66.43% | -8.96 | -5.87 | – |

Agent decisions:

1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 2: TPE, structure fixed: lr x0.3, batch 64.
1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 3: TPE, structure fixed: lr x3, batch 64.
1. finish_workflow chosen by policy_topo_ring: 3 of 3 configurations trained (topo_ring).

Model left on every worker: ablation_training (worker1), global val 86.57%, test 84.99%, installed.

### Seed 42 (run `ed0a7ef6-6dfa-4ee3-8df7-02fe4e1dc5ed`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 82.24% | 82.13% ± 1.79% | 85.17% |
| ablation_training | completed | bidirectional_ring | baseline-lr1x-bs32 | 28,810 | 83.65% | 83.33% ± 2.08% | 84.77% |
| ablation_training | completed | bidirectional_ring | baseline-lr0.3x-bs64 | 28,810 | 83.65% | 83.25% ± 1.67% | 84.46% |
| ablation_training | completed | bidirectional_ring | baseline-lr3x-bs32 | 28,810 | 75.48% | 75.28% ± 7.33% | 76.98% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 82.24% | 80.00% | 82.13% | 79.26% | – | – | – |
| ablation_training | ablation_training | 83.65% | 79.60% | 83.33% | 78.76% | +1.41 | +1.41 | – |
| ablation_training | ablation_training | 83.65% | 81.32% | 83.25% | 80.29% | -0.00 | +1.41 | – |
| ablation_training | ablation_training | 75.48% | 60.95% | 75.28% | 60.48% | -8.17 | -6.76 | – |

Agent decisions:

1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 2: TPE, structure fixed: lr x0.3, batch 64.
1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 3: TPE, structure fixed: lr x3, batch 32.
1. finish_workflow chosen by policy_topo_ring: 3 of 3 configurations trained (topo_ring).

Model left on every worker: ablation_training (worker5), global val 86.12%, test 86.05%, installed.
