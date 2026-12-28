# Agentic end-to-end supervisor runs: GTSRB, 3 seeds

Generated 2026-12-28 10:21 UTC by `scripts/paper_campaign.py`.

Each seed is one independent run of the autonomous supervisor on the real
8-Jetson cluster. The on-device SLM (Qwen3.5 4B on the master Jetson) chooses
every improvement step from the allowed tools; fixed rules only start the
baseline, compress a model that met the target and stop the run. Accuracy is
the coordinator's global evaluation of every worker's model on the official
test split (mean over the 8 workers); decisions use the global validation split.

## Goal

| Setting | Value |
|---|---|
| dataset | gtsrb |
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
| Baseline test accuracy | 82.31% ± 0.72 |
| Best model test accuracy | 82.43% ± 0.84 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 86.17% ± 1.17 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 83.05% | ablation_training | directed_ring | 33,643 | 83.39% ± 3.20% | n/a | 0 / 0 / 0 | 0.54 h |
| 17 | completed | 81.33% | Baseline | directed_ring | 33,643 | 81.33% ± 2.26% | n/a | 0 / 0 / 0 | 0.58 h |
| 42 | completed | 82.55% | Baseline | directed_ring | 33,643 | 82.55% ± 3.53% | n/a | 0 / 0 / 0 | 0.57 h |

### Seed 2026 (run `58ad4ea9-ece5-4d9d-931a-ddea5d90c74d`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 33,643 | 88.31% | 83.05% ± 2.99% | 91.90% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs32-prox0.01 | 33,643 | 88.24% | 82.76% ± 2.75% | 91.83% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs32-prox1 | 33,643 | 88.45% | 83.39% ± 3.20% | 91.96% |
| ablation_training | completed | directed_ring | baseline-lr3x-bs32-prox1 | 33,643 | 87.16% | 81.72% ± 3.00% | 91.35% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 88.31% | 81.23% | 83.05% | 76.64% | – | – | – |
| ablation_training | ablation_training | 88.24% | 82.02% | 82.76% | 77.05% | -0.07 | -0.07 | – |
| ablation_training | ablation_training | 88.45% | 80.97% | 83.39% | 76.37% | +0.21 | +0.14 | – |
| ablation_training | ablation_training | 87.16% | 83.32% | 81.72% | 75.76% | -1.29 | -1.15 | – |

Agent decisions:

1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 2: TPE, structure fixed: lr x1, batch 32, mu 1.
1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 3: TPE, structure fixed: lr x3, batch 32, mu 1.
1. finish_workflow chosen by policy_fedprox: 3 of 3 configurations trained (fedprox).

Model left on every worker: ablation_training (worker1), global val 92.55%, test 86.48%, installed.

### Seed 17 (run `1f86de92-9de0-4e3a-8301-90ff07340641`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 33,643 | 86.58% | 81.33% ± 2.26% | 91.04% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs32-prox0.01 | 33,643 | 86.51% | 81.45% ± 3.17% | 90.45% |
| ablation_training | completed | directed_ring | baseline-lr3x-bs32-prox0.01 | 33,643 | 83.70% | 78.10% ± 3.30% | 89.09% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs32-prox1 | 33,643 | 86.08% | 80.85% ± 2.25% | 90.99% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 86.58% | 82.38% | 81.33% | 77.05% | – | – | – |
| ablation_training | ablation_training | 86.51% | 81.25% | 81.45% | 76.90% | -0.06 | -0.06 | – |
| ablation_training | ablation_training | 83.70% | 77.94% | 78.10% | 72.95% | -2.81 | -2.88 | – |
| ablation_training | ablation_training | 86.08% | 81.33% | 80.85% | 78.31% | +2.38 | -0.49 | – |

Agent decisions:

1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 2: TPE, structure fixed: lr x3, batch 32, mu 0.01.
1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 3: TPE, structure fixed: lr x1, batch 32, mu 1.
1. finish_workflow chosen by policy_fedprox: 3 of 3 configurations trained (fedprox).

Model left on every worker: Baseline (worker4), global val 89.95%, test 84.61%, installed.

### Seed 42 (run `6729864e-4bc3-475b-b198-41594b941df5`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 33,643 | 86.84% | 82.55% ± 3.53% | 93.75% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs32-prox0.01 | 33,643 | 86.61% | 82.85% ± 2.95% | 93.11% |
| ablation_training | completed | directed_ring | baseline-lr3x-bs32-prox0.1 | 33,643 | 85.96% | 81.81% ± 3.05% | 92.79% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs32-prox0.001 | 33,643 | 86.50% | 82.66% ± 4.63% | 93.22% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 86.84% | 81.84% | 82.55% | 76.84% | – | – | – |
| ablation_training | ablation_training | 86.61% | 82.25% | 82.85% | 77.79% | -0.24 | -0.24 | – |
| ablation_training | ablation_training | 85.96% | 81.66% | 81.81% | 77.16% | -0.65 | -0.89 | – |
| ablation_training | ablation_training | 86.50% | 78.83% | 82.66% | 74.78% | +0.54 | -0.35 | – |

Agent decisions:

1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 2: TPE, structure fixed: lr x3, batch 32, mu 0.1.
1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 3: TPE, structure fixed: lr x1, batch 32, mu 0.001.
1. finish_workflow chosen by policy_fedprox: 3 of 3 configurations trained (fedprox).

Model left on every worker: Baseline (worker7), global val 91.48%, test 87.41%, installed.
