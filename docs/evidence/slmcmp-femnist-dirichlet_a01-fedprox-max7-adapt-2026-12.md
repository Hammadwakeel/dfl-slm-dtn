# Agentic end-to-end supervisor runs: FEMNIST, 3 seeds

Generated 2026-12-26 09:59 UTC by `scripts/paper_campaign.py`.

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
| decision_policy | fedprox |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 37.33% ± 3.12 |
| Best model test accuracy | 39.20% ± 2.52 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 45.87% ± 1.61 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 40.19% | ablation_training | directed_ring | 35,518 | 41.92% ± 2.35% | n/a | 0 / 0 / 0 | 0.66 h |
| 17 | completed | 32.99% | ablation_training | directed_ring | 35,518 | 35.85% ± 4.86% | n/a | 0 / 0 / 0 | 0.86 h |
| 42 | completed | 38.82% | ablation_training | directed_ring | 35,518 | 39.82% ± 5.64% | n/a | 0 / 0 / 0 | 0.96 h |

### Seed 2026 (run `c22a01c2-89ca-45d9-83e1-a98d341cfece`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 40.33% | 40.19% ± 3.87% | 54.13% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs32-prox0.01 | 35,518 | 41.82% | 41.66% ± 2.34% | 58.46% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs64-prox1 | 35,518 | 41.86% | 41.92% ± 2.35% | 58.31% |
| ablation_training | completed | directed_ring | baseline-lr3x-bs64-prox0.1 | 35,518 | 37.69% | 37.70% ± 6.10% | 52.83% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 40.33% | 31.77% | 40.19% | 31.34% | – | – | – |
| ablation_training | ablation_training | 41.82% | 37.51% | 41.66% | 37.46% | +1.49 | +1.49 | – |
| ablation_training | ablation_training | 41.86% | 37.17% | 41.92% | 38.00% | +0.04 | +1.53 | – |
| ablation_training | ablation_training | 37.69% | 22.75% | 37.70% | 23.68% | -4.17 | -2.64 | – |

Agent decisions:

1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 2: TPE, structure fixed: lr x1, batch 64, mu 1.
1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 3: TPE, structure fixed: lr x3, batch 64, mu 0.1.
1. finish_workflow chosen by policy_fedprox: 3 of 3 configurations trained (fedprox).

Model left on every worker: ablation_training (worker7), global val 45.59%, test 45.40%, installed.

### Seed 17 (run `c30fe18c-0d09-4435-bb2c-e3cebb0c5d2e`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 33.20% | 32.99% ± 5.51% | 33.22% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs32-prox0.01 | 35,518 | 34.85% | 34.60% ± 3.47% | 35.72% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs32-prox0.001 | 35,518 | 33.68% | 33.44% ± 5.76% | 32.12% |
| ablation_training | completed | directed_ring | baseline-lr3x-bs64-prox0.01 | 35,518 | 35.95% | 35.85% ± 4.86% | 40.27% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 33.20% | 26.14% | 32.99% | 25.16% | – | – | – |
| ablation_training | ablation_training | 34.85% | 30.62% | 34.60% | 30.63% | +1.65 | +1.65 | – |
| ablation_training | ablation_training | 33.68% | 23.12% | 33.44% | 23.14% | -1.17 | +0.48 | – |
| ablation_training | ablation_training | 35.95% | 27.99% | 35.85% | 27.90% | +2.27 | +2.75 | – |

Agent decisions:

1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 2: TPE, structure fixed: lr x1, batch 32, mu 0.001.
1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 3: TPE, structure fixed: lr x3, batch 64, mu 0.01.
1. finish_workflow chosen by policy_fedprox: 3 of 3 configurations trained (fedprox).

Model left on every worker: ablation_training (worker7), global val 44.09%, test 44.18%, installed.

### Seed 42 (run `3f7c4c0b-0f42-4c6e-91a6-15a38108b41e`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 38.89% | 38.82% ± 5.13% | 56.06% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs32-prox0.01 | 35,518 | 39.89% | 39.82% ± 5.64% | 56.78% |
| ablation_training | completed | directed_ring | baseline-lr0.3x-bs32-prox0.01 | 35,518 | 36.75% | 37.01% ± 5.18% | 52.36% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs64-prox0.001 | 35,518 | 37.19% | 37.05% ± 5.68% | 57.65% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 38.89% | 33.12% | 38.82% | 33.32% | – | – | – |
| ablation_training | ablation_training | 39.89% | 31.81% | 39.82% | 31.96% | +1.00 | +1.00 | – |
| ablation_training | ablation_training | 36.75% | 30.32% | 37.01% | 30.90% | -3.14 | -2.14 | – |
| ablation_training | ablation_training | 37.19% | 30.79% | 37.05% | 29.91% | +0.44 | -1.70 | – |

Agent decisions:

1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 2: TPE, structure fixed: lr x0.3, batch 32, mu 0.01.
1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 3: TPE, structure fixed: lr x1, batch 64, mu 0.001.
1. finish_workflow chosen by policy_fedprox: 3 of 3 configurations trained (fedprox).

Model left on every worker: ablation_training (worker2), global val 47.92%, test 48.03%, installed.
