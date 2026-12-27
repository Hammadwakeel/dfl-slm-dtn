# Agentic end-to-end supervisor runs: MNIST, 3 seeds

Generated 2026-12-26 16:36 UTC by `scripts/paper_campaign.py`.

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
| dataset_split | dirichlet_a07 |
| rounds | 5 |
| local_epochs | 3 |
| measure_each_step | True |
| decision_policy | topo_ring |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 95.24% ± 1.36 |
| Best model test accuracy | 97.25% ± 0.52 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 98.28% ± 0.08 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 96.30% | ablation_training | bidirectional_ring | 32,794 | 97.55% ± 0.55% | n/a | 0 / 0 / 0 | 0.36 h |
| 17 | completed | 93.32% | ablation_training | bidirectional_ring | 32,794 | 96.53% ± 1.67% | n/a | 0 / 0 / 0 | 0.32 h |
| 42 | completed | 96.09% | ablation_training | bidirectional_ring | 32,794 | 97.69% ± 0.36% | n/a | 0 / 0 / 0 | 0.33 h |

### Seed 2026 (run `4815cdca-6ece-4ea3-9fb9-64c266940fed`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 95.88% | 96.30% ± 1.99% | 96.81% |
| ablation_training | completed | bidirectional_ring | baseline-lr1x-bs32 | 32,794 | 97.26% | 97.55% ± 0.55% | 97.91% |
| ablation_training | completed | bidirectional_ring | baseline-lr3x-bs64 | 32,794 | 97.23% | 97.77% ± 0.55% | 98.21% |
| ablation_training | completed | bidirectional_ring | baseline-lr0.3x-bs32 | 32,794 | 96.68% | 97.24% ± 0.44% | 97.75% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 95.88% | 92.37% | 96.30% | 92.84% | – | – | – |
| ablation_training | ablation_training | 97.26% | 95.88% | 97.55% | 96.60% | +1.38 | +1.38 | – |
| ablation_training | ablation_training | 97.23% | 95.92% | 97.77% | 96.54% | -0.03 | +1.35 | – |
| ablation_training | ablation_training | 96.68% | 95.95% | 97.24% | 96.50% | -0.55 | +0.79 | – |

Agent decisions:

1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 2: TPE, structure fixed: lr x3, batch 64.
1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 3: TPE, structure fixed: lr x0.3, batch 32.
1. finish_workflow chosen by policy_topo_ring: 3 of 3 configurations trained (topo_ring).

Model left on every worker: ablation_training (worker1), global val 98.05%, test 98.38%, installed.

### Seed 17 (run `9d62ecd1-d4ff-451a-a27c-52df7a38807d`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 93.22% | 93.32% ± 4.69% | 97.13% |
| ablation_training | completed | bidirectional_ring | baseline-lr1x-bs32 | 32,794 | 96.24% | 96.38% ± 1.80% | 98.15% |
| ablation_training | completed | bidirectional_ring | baseline-lr0.3x-bs32 | 32,794 | 96.15% | 96.12% ± 1.80% | 97.68% |
| ablation_training | completed | bidirectional_ring | baseline-lr1x-bs64 | 32,794 | 96.57% | 96.53% ± 1.67% | 98.18% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 93.22% | 86.76% | 93.32% | 86.88% | – | – | – |
| ablation_training | ablation_training | 96.24% | 92.60% | 96.38% | 92.80% | +3.02 | +3.02 | – |
| ablation_training | ablation_training | 96.15% | 92.43% | 96.12% | 92.77% | -0.09 | +2.93 | – |
| ablation_training | ablation_training | 96.57% | 93.90% | 96.53% | 93.50% | +0.43 | +3.35 | – |

Agent decisions:

1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 2: TPE, structure fixed: lr x0.3, batch 32.
1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 3: TPE, structure fixed: lr x1, batch 64.
1. finish_workflow chosen by policy_topo_ring: 3 of 3 configurations trained (topo_ring).

Model left on every worker: ablation_training (worker7), global val 98.27%, test 98.26%, installed.

### Seed 42 (run `31c80923-4811-40f0-a710-6aa2ad8e0349`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 95.87% | 96.09% ± 1.59% | 96.74% |
| ablation_training | completed | bidirectional_ring | baseline-lr1x-bs32 | 32,794 | 97.65% | 97.69% ± 0.36% | 97.92% |
| ablation_training | completed | bidirectional_ring | baseline-lr0.3x-bs64 | 32,794 | 96.47% | 96.62% ± 0.50% | 96.79% |
| ablation_training | completed | bidirectional_ring | baseline-lr3x-bs32 | 32,794 | 97.33% | 97.47% ± 0.44% | 97.52% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 95.87% | 92.92% | 96.09% | 93.33% | – | – | – |
| ablation_training | ablation_training | 97.65% | 97.08% | 97.69% | 97.14% | +1.78 | +1.78 | – |
| ablation_training | ablation_training | 96.47% | 95.80% | 96.62% | 96.16% | -1.18 | +0.60 | – |
| ablation_training | ablation_training | 97.33% | 96.85% | 97.47% | 96.96% | +0.85 | +1.46 | – |

Agent decisions:

1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 2: TPE, structure fixed: lr x0.3, batch 64.
1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 3: TPE, structure fixed: lr x3, batch 32.
1. finish_workflow chosen by policy_topo_ring: 3 of 3 configurations trained (topo_ring).

Model left on every worker: ablation_training (worker6), global val 98.07%, test 98.19%, installed.
