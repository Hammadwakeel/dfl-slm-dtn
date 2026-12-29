# Agentic end-to-end supervisor runs: FEMNIST, 3 seeds

Generated 2026-12-27 08:27 UTC by `scripts/paper_campaign.py`.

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
| decision_policy | fedprox |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 72.79% ± 0.09 |
| Best model test accuracy | 73.49% ± 1.06 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 76.82% ± 1.04 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 72.69% | Baseline | directed_ring | 35,518 | 72.69% ± 1.32% | n/a | 0 / 0 / 0 | 0.60 h |
| 17 | completed | 72.78% | Baseline | directed_ring | 35,518 | 72.78% ± 3.47% | n/a | 0 / 0 / 0 | 0.55 h |
| 42 | completed | 72.90% | ablation_training | directed_ring | 35,518 | 74.98% ± 1.75% | n/a | 0 / 0 / 0 | 0.56 h |

### Seed 2026 (run `ba4b8f4f-2e60-4c93-8254-2cc1f8156eb8`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 73.00% | 72.69% ± 1.32% | 78.20% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs32-prox0.01 | 35,518 | 72.97% | 72.63% ± 1.00% | 77.86% |
| ablation_training | completed | directed_ring | baseline-lr0.3x-bs32-prox0.1 | 35,518 | 72.36% | 72.11% ± 1.66% | 78.11% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs64-prox0.001 | 35,518 | 71.77% | 71.33% ± 1.85% | 77.34% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 73.00% | 70.83% | 72.69% | 70.94% | – | – | – |
| ablation_training | ablation_training | 72.97% | 71.75% | 72.63% | 71.48% | -0.03 | -0.03 | – |
| ablation_training | ablation_training | 72.36% | 70.53% | 72.11% | 70.13% | -0.61 | -0.64 | – |
| ablation_training | ablation_training | 71.77% | 68.91% | 71.33% | 68.37% | -0.59 | -1.23 | – |

Agent decisions:

1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 2: TPE, structure fixed: lr x0.3, batch 32, mu 0.1.
1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 3: TPE, structure fixed: lr x1, batch 64, mu 0.001.
1. finish_workflow chosen by policy_fedprox: 3 of 3 configurations trained (fedprox).

Model left on every worker: Baseline (worker5), global val 75.95%, test 75.69%, installed.

### Seed 17 (run `149e1281-2ab9-464d-959e-cdea3963582c`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 73.04% | 72.78% ± 3.47% | 78.88% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs32-prox0.01 | 35,518 | 72.17% | 72.08% ± 5.05% | 78.63% |
| ablation_training | completed | directed_ring | baseline-lr0.3x-bs32-prox0.001 | 35,518 | 72.70% | 72.46% ± 2.82% | 78.08% |
| ablation_training | completed | directed_ring | baseline-lr0.3x-bs64-prox0.1 | 35,518 | 71.67% | 71.48% ± 3.47% | 77.38% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 73.04% | 67.24% | 72.78% | 66.14% | – | – | – |
| ablation_training | ablation_training | 72.17% | 61.76% | 72.08% | 60.97% | -0.87 | -0.87 | – |
| ablation_training | ablation_training | 72.70% | 67.28% | 72.46% | 66.91% | +0.52 | -0.34 | – |
| ablation_training | ablation_training | 71.67% | 66.39% | 71.48% | 66.30% | -1.03 | -1.37 | – |

Agent decisions:

1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 2: TPE, structure fixed: lr x0.3, batch 32, mu 0.001.
1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 3: TPE, structure fixed: lr x0.3, batch 64, mu 0.1.
1. finish_workflow chosen by policy_fedprox: 3 of 3 configurations trained (fedprox).

Model left on every worker: Baseline (worker6), global val 76.60%, test 76.57%, installed.

### Seed 42 (run `49b3e528-07c6-4b94-bb5c-efd2dfba9495`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 73.33% | 72.90% ± 2.64% | 76.72% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs32-prox0.01 | 35,518 | 73.37% | 72.84% ± 1.86% | 77.47% |
| ablation_training | completed | directed_ring | baseline-lr3x-bs64-prox0.001 | 35,518 | 74.80% | 74.98% ± 1.75% | 78.57% |
| ablation_training | completed | directed_ring | baseline-lr0.3x-bs64-prox0.1 | 35,518 | 72.85% | 72.94% ± 2.07% | 77.05% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 73.33% | 68.91% | 72.90% | 68.34% | – | – | – |
| ablation_training | ablation_training | 73.37% | 70.21% | 72.84% | 69.67% | +0.04 | +0.04 | – |
| ablation_training | ablation_training | 74.80% | 71.31% | 74.98% | 71.52% | +1.43 | +1.47 | – |
| ablation_training | ablation_training | 72.85% | 69.58% | 72.94% | 70.17% | -1.95 | -0.48 | – |

Agent decisions:

1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 2: TPE, structure fixed: lr x3, batch 64, mu 0.001.
1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 3: TPE, structure fixed: lr x0.3, batch 64, mu 0.1.
1. finish_workflow chosen by policy_fedprox: 3 of 3 configurations trained (fedprox).

Model left on every worker: ablation_training (worker1), global val 77.98%, test 78.21%, installed.
