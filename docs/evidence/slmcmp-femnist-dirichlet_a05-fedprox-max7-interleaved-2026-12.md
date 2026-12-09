# Agentic end-to-end supervisor runs: FEMNIST, 3 seeds

Generated 2026-12-09 10:10 UTC by `scripts/paper_campaign.py`.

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
| decision_policy | fedprox |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 68.11% ± 1.90 |
| Best model test accuracy | 69.42% ± 1.16 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 72.67% ± 2.32 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 65.42% | ablation_training | directed_ring | 35,518 | 67.96% ± 1.56% | n/a | 0 / 0 / 0 | 0.65 h |
| 17 | completed | 69.38% | ablation_training | directed_ring | 35,518 | 70.78% ± 2.86% | n/a | 0 / 0 / 0 | 0.68 h |
| 42 | completed | 69.52% | Baseline | directed_ring | 35,518 | 69.52% ± 4.26% | n/a | 0 / 0 / 0 | 0.62 h |

### Seed 2026 (run `3e5fb89f-2a1f-4b77-b9c6-3b2595cf5612`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 65.94% | 65.42% ± 4.29% | 73.81% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs32-prox0.01 | 35,518 | 68.38% | 67.96% ± 1.56% | 76.88% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs64-prox0.1 | 35,518 | 68.01% | 67.50% ± 3.45% | 75.83% |
| ablation_training | completed | directed_ring | baseline-lr3x-bs32-prox0.001 | 35,518 | 66.88% | 66.44% ± 3.26% | 75.39% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 65.94% | 56.23% | 65.42% | 55.73% | – | – | – |
| ablation_training | ablation_training | 68.38% | 64.59% | 67.96% | 64.69% | +2.44 | +2.44 | – |
| ablation_training | ablation_training | 68.01% | 59.29% | 67.50% | 58.65% | -0.37 | +2.07 | – |
| ablation_training | ablation_training | 66.88% | 59.44% | 66.44% | 59.04% | -1.13 | +0.94 | – |

Agent decisions:

1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 2: TPE, structure fixed: lr x1, batch 64, mu 0.1.
1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 3: TPE, structure fixed: lr x3, batch 32, mu 0.001.
1. finish_workflow chosen by policy_fedprox: 3 of 3 configurations trained (fedprox).

Model left on every worker: ablation_training (worker3), global val 69.99%, test 69.41%, installed.

### Seed 17 (run `be96e22b-fdb3-488c-850c-6262ea6c8718`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 69.50% | 69.38% ± 3.47% | 76.14% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs32-prox0.01 | 35,518 | 70.39% | 70.34% ± 3.07% | 77.61% |
| ablation_training | completed | directed_ring | baseline-lr0.3x-bs32-prox0.001 | 35,518 | 70.61% | 70.78% ± 2.86% | 76.19% |
| ablation_training | completed | directed_ring | baseline-lr3x-bs64-prox0.001 | 35,518 | 69.92% | 69.79% ± 3.92% | 74.63% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 69.50% | 63.51% | 69.38% | 63.93% | – | – | – |
| ablation_training | ablation_training | 70.39% | 65.91% | 70.34% | 65.70% | +0.89 | +0.89 | – |
| ablation_training | ablation_training | 70.61% | 66.49% | 70.78% | 66.18% | +0.22 | +1.11 | – |
| ablation_training | ablation_training | 69.92% | 63.11% | 69.79% | 62.62% | -0.69 | +0.42 | – |

Agent decisions:

1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 2: TPE, structure fixed: lr x0.3, batch 32, mu 0.001.
1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 3: TPE, structure fixed: lr x3, batch 64, mu 0.001.
1. finish_workflow chosen by policy_fedprox: 3 of 3 configurations trained (fedprox).

Model left on every worker: ablation_training (worker7), global val 74.70%, test 74.06%, installed.

### Seed 42 (run `441a8692-bab0-4785-8756-fc5976498608`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 69.98% | 69.52% ± 4.26% | 79.84% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs32-prox0.01 | 35,518 | 69.49% | 69.12% ± 4.25% | 78.75% |
| ablation_training | completed | directed_ring | baseline-lr0.3x-bs32-prox0.01 | 35,518 | 69.62% | 69.50% ± 3.31% | 78.08% |
| ablation_training | completed | directed_ring | baseline-lr0.3x-bs64-prox0.001 | 35,518 | 68.63% | 68.18% ± 3.27% | 76.63% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 69.98% | 59.34% | 69.52% | 59.67% | – | – | – |
| ablation_training | ablation_training | 69.49% | 61.09% | 69.12% | 60.60% | -0.49 | -0.49 | – |
| ablation_training | ablation_training | 69.62% | 61.89% | 69.50% | 62.05% | +0.14 | -0.35 | – |
| ablation_training | ablation_training | 68.63% | 59.98% | 68.18% | 60.31% | -1.00 | -1.35 | – |

Agent decisions:

1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 2: TPE, structure fixed: lr x0.3, batch 32, mu 0.01.
1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 3: TPE, structure fixed: lr x0.3, batch 64, mu 0.001.
1. finish_workflow chosen by policy_fedprox: 3 of 3 configurations trained (fedprox).

Model left on every worker: Baseline (worker6), global val 75.01%, test 74.55%, installed.
