# Agentic end-to-end supervisor runs: FASHION_MNIST, 3 seeds

Generated 2026-12-27 00:16 UTC by `scripts/paper_campaign.py`.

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
| decision_policy | fedprox |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 81.55% ± 1.18 |
| Best model test accuracy | 81.86% ± 1.23 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 85.45% ± 0.89 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 81.69% | ablation_training | directed_ring | 28,810 | 82.52% ± 3.02% | n/a | 0 / 0 / 0 | 0.39 h |
| 17 | completed | 80.05% | ablation_training | directed_ring | 28,810 | 80.13% ± 2.76% | n/a | 0 / 0 / 0 | 0.54 h |
| 42 | completed | 82.92% | Baseline | directed_ring | 28,810 | 82.92% ± 2.99% | n/a | 0 / 0 / 0 | 0.59 h |

### Seed 2026 (run `325d8521-32ee-469a-84df-b90ce4986125`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 82.15% | 81.69% ± 2.23% | 86.43% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs32-prox0.01 | 28,810 | 83.17% | 82.63% ± 3.05% | 87.18% |
| ablation_training | completed | directed_ring | baseline-lr0.3x-bs32-prox0.001 | 28,810 | 83.20% | 82.52% ± 3.02% | 87.30% |
| ablation_training | completed | directed_ring | baseline-lr0.3x-bs64-prox1 | 28,810 | 83.11% | 82.81% ± 2.57% | 87.82% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 82.15% | 76.97% | 81.69% | 76.65% | – | – | – |
| ablation_training | ablation_training | 83.17% | 77.52% | 82.63% | 76.90% | +1.03 | +1.03 | – |
| ablation_training | ablation_training | 83.20% | 77.82% | 82.52% | 77.45% | +0.02 | +1.05 | – |
| ablation_training | ablation_training | 83.11% | 78.28% | 82.81% | 78.12% | -0.09 | +0.96 | – |

Agent decisions:

1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 2: TPE, structure fixed: lr x0.3, batch 32, mu 0.001.
1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 3: TPE, structure fixed: lr x0.3, batch 64, mu 1.
1. finish_workflow chosen by policy_fedprox: 3 of 3 configurations trained (fedprox).

Model left on every worker: ablation_training (worker6), global val 87.05%, test 86.22%, installed.

### Seed 17 (run `7949a810-bb31-4822-8fad-e835e10ec128`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 80.74% | 80.05% ± 4.47% | 82.55% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs32-prox0.01 | 28,810 | 81.08% | 80.13% ± 2.76% | 82.64% |
| ablation_training | completed | directed_ring | baseline-lr0.3x-bs32-prox0.01 | 28,810 | 81.07% | 80.20% ± 3.39% | 83.29% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs64-prox0.001 | 28,810 | 79.50% | 78.92% ± 5.35% | 83.67% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 80.74% | 73.07% | 80.05% | 72.46% | – | – | – |
| ablation_training | ablation_training | 81.08% | 75.72% | 80.13% | 74.66% | +0.34 | +0.34 | – |
| ablation_training | ablation_training | 81.07% | 75.82% | 80.20% | 74.83% | -0.01 | +0.34 | – |
| ablation_training | ablation_training | 79.50% | 71.02% | 78.92% | 70.65% | -1.58 | -1.24 | – |

Agent decisions:

1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 2: TPE, structure fixed: lr x0.3, batch 32, mu 0.01.
1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 3: TPE, structure fixed: lr x1, batch 64, mu 0.001.
1. finish_workflow chosen by policy_fedprox: 3 of 3 configurations trained (fedprox).

Model left on every worker: ablation_training (worker4), global val 85.05%, test 84.20%, installed.

### Seed 42 (run `60215515-a13f-494a-be67-8138ee17c5c7`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 83.15% | 82.92% ± 2.99% | 85.58% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs32-prox0.01 | 28,810 | 83.04% | 82.76% ± 1.50% | 87.02% |
| ablation_training | completed | directed_ring | baseline-lr0.3x-bs32-prox0.1 | 28,810 | 82.87% | 82.75% ± 1.61% | 86.50% |
| ablation_training | completed | directed_ring | baseline-lr3x-bs64-prox0.01 | 28,810 | 81.00% | 80.66% ± 4.07% | 85.13% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 83.15% | 77.55% | 82.92% | 77.43% | – | – | – |
| ablation_training | ablation_training | 83.04% | 80.72% | 82.76% | 80.53% | -0.11 | -0.11 | – |
| ablation_training | ablation_training | 82.87% | 80.85% | 82.75% | 80.43% | -0.18 | -0.29 | – |
| ablation_training | ablation_training | 81.00% | 72.02% | 80.66% | 71.53% | -1.87 | -2.15 | – |

Agent decisions:

1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 2: TPE, structure fixed: lr x0.3, batch 32, mu 0.1.
1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 3: TPE, structure fixed: lr x3, batch 64, mu 0.01.
1. finish_workflow chosen by policy_fedprox: 3 of 3 configurations trained (fedprox).

Model left on every worker: Baseline (worker7), global val 85.73%, test 85.93%, installed.
