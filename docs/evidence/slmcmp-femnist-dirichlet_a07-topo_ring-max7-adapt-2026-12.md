# Agentic end-to-end supervisor runs: FEMNIST, 3 seeds

Generated 2026-12-27 07:51 UTC by `scripts/paper_campaign.py`.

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
| decision_policy | topo_ring |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 72.54% ± 0.63 |
| Best model test accuracy | 73.40% ± 0.49 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 76.43% ± 0.38 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 71.69% | ablation_training | bidirectional_ring | 35,518 | 73.55% ± 1.53% | n/a | 0 / 0 / 0 | 0.43 h |
| 17 | completed | 72.74% | Baseline | directed_ring | 35,518 | 72.74% ± 4.06% | n/a | 0 / 0 / 0 | 0.39 h |
| 42 | completed | 73.20% | ablation_training | bidirectional_ring | 35,518 | 73.90% ± 1.82% | n/a | 0 / 0 / 0 | 0.40 h |

### Seed 2026 (run `032c34aa-d8d4-4ff3-9137-09630068f6ce`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 71.92% | 71.69% ± 2.03% | 77.89% |
| ablation_training | completed | bidirectional_ring | baseline-lr1x-bs32 | 35,518 | 72.97% | 72.37% ± 2.08% | 75.36% |
| ablation_training | completed | bidirectional_ring | baseline-lr0.3x-bs32 | 35,518 | 73.88% | 73.55% ± 1.53% | 77.47% |
| ablation_training | completed | bidirectional_ring | baseline-lr0.3x-bs64 | 35,518 | 73.53% | 73.58% ± 1.20% | 76.60% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 71.92% | 67.49% | 71.69% | 67.45% | – | – | – |
| ablation_training | ablation_training | 72.97% | 69.14% | 72.37% | 68.64% | +1.05 | +1.05 | – |
| ablation_training | ablation_training | 73.88% | 71.55% | 73.55% | 71.55% | +0.91 | +1.96 | – |
| ablation_training | ablation_training | 73.53% | 71.58% | 73.58% | 71.68% | -0.36 | +1.61 | – |

Agent decisions:

1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 2: TPE, structure fixed: lr x0.3, batch 32.
1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 3: TPE, structure fixed: lr x0.3, batch 64.
1. finish_workflow chosen by policy_topo_ring: 3 of 3 configurations trained (topo_ring).

Model left on every worker: ablation_training (worker4), global val 76.73%, test 76.29%, installed.

### Seed 17 (run `abb99e6b-01de-460b-a62e-f92195b089d0`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 72.83% | 72.74% ± 4.06% | 78.59% |
| ablation_training | completed | bidirectional_ring | baseline-lr1x-bs32 | 35,518 | 67.96% | 67.71% ± 3.03% | 73.17% |
| ablation_training | completed | bidirectional_ring | baseline-lr0.3x-bs64 | 35,518 | 71.75% | 71.82% ± 2.59% | 76.00% |
| ablation_training | completed | bidirectional_ring | baseline-lr3x-bs64 | 35,518 | 71.73% | 71.34% ± 3.76% | 76.02% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 72.83% | 65.28% | 72.74% | 64.48% | – | – | – |
| ablation_training | ablation_training | 67.96% | 63.76% | 67.71% | 64.10% | -4.87 | -4.87 | – |
| ablation_training | ablation_training | 71.75% | 67.64% | 71.82% | 68.19% | +3.79 | -1.08 | – |
| ablation_training | ablation_training | 71.73% | 64.36% | 71.34% | 63.71% | -0.02 | -1.10 | – |

Agent decisions:

1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 2: TPE, structure fixed: lr x0.3, batch 64.
1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 3: TPE, structure fixed: lr x3, batch 64.
1. finish_workflow chosen by policy_topo_ring: 3 of 3 configurations trained (topo_ring).

Model left on every worker: Baseline (worker5), global val 76.50%, test 76.96%, installed.

### Seed 42 (run `9551d74f-f724-439d-9236-e146d1f8be9f`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 73.47% | 73.20% ± 1.89% | 77.41% |
| ablation_training | completed | bidirectional_ring | baseline-lr1x-bs32 | 35,518 | 74.14% | 73.90% ± 1.82% | 77.56% |
| ablation_training | completed | bidirectional_ring | baseline-lr3x-bs64 | 35,518 | 73.56% | 73.29% ± 1.26% | 76.81% |
| ablation_training | completed | bidirectional_ring | baseline-lr0.3x-bs32 | 35,518 | 73.88% | 74.27% ± 0.89% | 77.27% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 73.47% | 70.71% | 73.20% | 70.15% | – | – | – |
| ablation_training | ablation_training | 74.14% | 70.68% | 73.90% | 70.67% | +0.67 | +0.67 | – |
| ablation_training | ablation_training | 73.56% | 72.20% | 73.29% | 71.46% | -0.58 | +0.09 | – |
| ablation_training | ablation_training | 73.88% | 72.43% | 74.27% | 72.84% | +0.32 | +0.41 | – |

Agent decisions:

1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 2: TPE, structure fixed: lr x3, batch 64.
1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 3: TPE, structure fixed: lr x0.3, batch 32.
1. finish_workflow chosen by policy_topo_ring: 3 of 3 configurations trained (topo_ring).

Model left on every worker: ablation_training (worker7), global val 77.20%, test 76.06%, installed.
