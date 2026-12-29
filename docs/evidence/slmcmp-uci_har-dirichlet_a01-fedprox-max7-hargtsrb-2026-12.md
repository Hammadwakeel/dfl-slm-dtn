# Agentic end-to-end supervisor runs: UCI_HAR, 3 seeds

Generated 2026-12-29 00:55 UTC by `scripts/paper_campaign.py`.

Each seed is one independent run of the autonomous supervisor on the real
8-Jetson cluster. The on-device SLM (Qwen3.5 4B on the master Jetson) chooses
every improvement step from the allowed tools; fixed rules only start the
baseline, compress a model that met the target and stop the run. Accuracy is
the coordinator's global evaluation of every worker's model on the official
test split (mean over the 8 workers); decisions use the global validation split.

## Goal

| Setting | Value |
|---|---|
| dataset | uci_har |
| target_accuracy | 0.995 |
| max_experiments | 7 |
| time_budget_minutes | 480 |
| dataset_split | dirichlet_a01 |
| rounds | 10 |
| local_epochs | 5 |
| measure_each_step | True |
| decision_policy | fedprox |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 55.56% ± 5.05 |
| Best model test accuracy | 55.23% ± 4.85 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 74.14% ± 4.31 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 58.75% | ablation_training | directed_ring | 28,294 | 57.89% ± 16.25% | n/a | 0 / 0 / 0 | 0.14 h |
| 17 | completed | 48.43% | Baseline | directed_ring | 28,294 | 48.43% ± 16.17% | n/a | 0 / 0 / 0 | 0.15 h |
| 42 | completed | 59.50% | ablation_training | directed_ring | 28,294 | 59.38% ± 8.40% | n/a | 0 / 0 / 0 | 0.16 h |

### Seed 2026 (run `27a8725e-5db2-42a4-a319-808e3b27f4a6`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,294 | 60.00% | 58.75% ± 19.41% | 80.50% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs32-prox0.01 | 28,294 | 58.85% | 57.92% ± 18.87% | 80.04% |
| ablation_training | completed | directed_ring | baseline-lr0.3x-bs64-prox0.001 | 28,294 | 60.04% | 57.89% ± 16.25% | 81.02% |
| ablation_training | completed | directed_ring | baseline-lr3x-bs64-prox1 | 28,294 | 59.92% | 58.37% ± 16.63% | 77.49% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 60.00% | 29.76% | 58.75% | 32.03% | – | – | – |
| ablation_training | ablation_training | 58.85% | 29.89% | 57.92% | 32.00% | -1.15 | -1.15 | – |
| ablation_training | ablation_training | 60.04% | 26.63% | 57.89% | 27.42% | +1.19 | +0.03 | – |
| ablation_training | ablation_training | 59.92% | 26.90% | 58.37% | 30.20% | -0.12 | -0.08 | – |

Agent decisions:

1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 2: TPE, structure fixed: lr x0.3, batch 64, mu 0.001.
1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 3: TPE, structure fixed: lr x3, batch 64, mu 1.
1. finish_workflow chosen by policy_fedprox: 3 of 3 configurations trained (fedprox).

Model left on every worker: ablation_training (worker2), global val 80.98%, test 76.48%, installed.

### Seed 17 (run `c351ae26-3d1d-4646-9fb2-afe39fef4c25`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,294 | 50.15% | 48.43% ± 16.17% | 78.22% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs32-prox0.01 | 28,294 | 49.20% | 47.63% ± 14.26% | 78.20% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs64-prox0.1 | 28,294 | 48.79% | 47.56% ± 15.34% | 77.85% |
| ablation_training | completed | directed_ring | baseline-lr0.3x-bs32-prox0.001 | 28,294 | 49.56% | 47.70% ± 16.51% | 77.83% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 50.15% | 34.24% | 48.43% | 32.71% | – | – | – |
| ablation_training | ablation_training | 49.20% | 34.38% | 47.63% | 33.53% | -0.95 | -0.95 | – |
| ablation_training | ablation_training | 48.79% | 34.78% | 47.56% | 33.05% | -0.41 | -1.36 | – |
| ablation_training | ablation_training | 49.56% | 33.97% | 47.70% | 32.61% | +0.76 | -0.59 | – |

Agent decisions:

1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 2: TPE, structure fixed: lr x1, batch 64, mu 0.1.
1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 3: TPE, structure fixed: lr x0.3, batch 32, mu 0.001.
1. finish_workflow chosen by policy_fedprox: 3 of 3 configurations trained (fedprox).

Model left on every worker: Baseline (worker8), global val 78.40%, test 77.84%, installed.

### Seed 42 (run `dfe49510-7cee-4963-aa36-8105244d65fa`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,294 | 60.65% | 59.50% ± 8.86% | 86.54% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs32-prox0.01 | 28,294 | 59.43% | 57.68% ± 9.74% | 83.13% |
| ablation_training | completed | directed_ring | baseline-lr0.3x-bs32-prox0.01 | 28,294 | 61.14% | 59.38% ± 8.40% | 85.56% |
| ablation_training | completed | directed_ring | baseline-lr0.3x-bs64-prox0.001 | 28,294 | 55.10% | 54.66% ± 4.92% | 77.41% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 60.65% | 45.38% | 59.50% | 42.86% | – | – | – |
| ablation_training | ablation_training | 59.43% | 40.08% | 57.68% | 36.04% | -1.22 | -1.22 | – |
| ablation_training | ablation_training | 61.14% | 49.86% | 59.38% | 44.21% | +1.72 | +0.49 | – |
| ablation_training | ablation_training | 55.10% | 46.74% | 54.66% | 44.59% | -6.05 | -5.55 | – |

Agent decisions:

1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 2: TPE, structure fixed: lr x0.3, batch 32, mu 0.01.
1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 3: TPE, structure fixed: lr x0.3, batch 64, mu 0.001.
1. finish_workflow chosen by policy_fedprox: 3 of 3 configurations trained (fedprox).

Model left on every worker: ablation_training (worker6), global val 73.51%, test 68.10%, installed.
