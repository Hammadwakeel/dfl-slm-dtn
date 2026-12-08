# Agentic end-to-end supervisor runs: FASHION_MNIST, 3 seeds

Generated 2026-12-08 18:36 UTC by `scripts/paper_campaign.py`.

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
| dataset_split | dirichlet_a05 |
| rounds | 10 |
| local_epochs | 5 |
| measure_each_step | True |
| decision_policy | fedprox |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 79.38% ± 1.60 |
| Best model test accuracy | 79.92% ± 1.11 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 83.46% ± 0.79 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 79.45% | ablation_training | directed_ring | 28,810 | 80.39% ± 1.30% | n/a | 0 / 0 / 0 | 0.50 h |
| 17 | completed | 81.32% | ablation_training | directed_ring | 28,810 | 80.99% ± 1.91% | n/a | 0 / 0 / 0 | 0.44 h |
| 42 | completed | 77.39% | ablation_training | directed_ring | 28,810 | 78.39% ± 4.28% | n/a | 0 / 0 / 0 | 0.42 h |

### Seed 2026 (run `4f89bba6-f5ce-438b-ba71-de028fc19e20`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 79.65% | 79.45% ± 2.32% | 85.65% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs32-prox0.01 | 28,810 | 79.92% | 79.61% ± 2.73% | 86.06% |
| ablation_training | completed | directed_ring | baseline-lr0.3x-bs64-prox0.001 | 28,810 | 80.61% | 80.39% ± 1.30% | 86.43% |
| ablation_training | completed | directed_ring | baseline-lr3x-bs64-prox0.1 | 28,810 | 77.59% | 77.57% ± 3.75% | 84.88% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 79.65% | 74.93% | 79.45% | 74.94% | – | – | – |
| ablation_training | ablation_training | 79.92% | 75.38% | 79.61% | 75.41% | +0.27 | +0.27 | – |
| ablation_training | ablation_training | 80.61% | 78.62% | 80.39% | 78.58% | +0.69 | +0.96 | – |
| ablation_training | ablation_training | 77.59% | 68.52% | 77.57% | 68.94% | -3.02 | -2.06 | – |

Agent decisions:

1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 2: TPE, structure fixed: lr x0.3, batch 64, mu 0.001.
1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 3: TPE, structure fixed: lr x3, batch 64, mu 0.1.
1. finish_workflow chosen by policy_fedprox: 3 of 3 configurations trained (fedprox).

Model left on every worker: ablation_training (worker7), global val 82.97%, test 82.63%, installed.

### Seed 17 (run `92844701-7517-4f7e-8b75-fb4883318caf`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 81.86% | 81.32% ± 2.44% | 83.95% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs32-prox0.01 | 28,810 | 81.89% | 80.99% ± 1.91% | 85.49% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs32-prox0.001 | 28,810 | 81.04% | 80.14% ± 2.76% | 81.92% |
| ablation_training | completed | directed_ring | baseline-lr0.3x-bs64-prox0.1 | 28,810 | 79.38% | 78.80% ± 3.44% | 83.78% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 81.86% | 78.70% | 81.32% | 77.84% | – | – | – |
| ablation_training | ablation_training | 81.89% | 78.53% | 80.99% | 77.63% | +0.03 | +0.03 | – |
| ablation_training | ablation_training | 81.04% | 75.75% | 80.14% | 74.94% | -0.85 | -0.82 | – |
| ablation_training | ablation_training | 79.38% | 74.55% | 78.80% | 73.89% | -1.66 | -2.47 | – |

Agent decisions:

1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 2: TPE, structure fixed: lr x1, batch 32, mu 0.001.
1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 3: TPE, structure fixed: lr x0.3, batch 64, mu 0.1.
1. finish_workflow chosen by policy_fedprox: 3 of 3 configurations trained (fedprox).

Model left on every worker: ablation_training (worker5), global val 84.80%, test 84.53%, installed.

### Seed 42 (run `9f542ca3-334f-45bd-a9b2-01fef41b1eb3`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 77.58% | 77.39% ± 5.19% | 85.82% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs32-prox0.01 | 28,810 | 75.56% | 75.29% ± 6.21% | 86.43% |
| ablation_training | completed | directed_ring | baseline-lr0.3x-bs32-prox0.1 | 28,810 | 78.60% | 78.39% ± 4.28% | 88.03% |
| ablation_training | completed | directed_ring | baseline-lr0.3x-bs64-prox0.001 | 28,810 | 78.54% | 78.19% ± 5.19% | 88.23% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 77.58% | 68.50% | 77.39% | 68.09% | – | – | – |
| ablation_training | ablation_training | 75.56% | 63.70% | 75.29% | 63.23% | -2.02 | -2.02 | – |
| ablation_training | ablation_training | 78.60% | 70.48% | 78.39% | 70.29% | +3.03 | +1.01 | – |
| ablation_training | ablation_training | 78.54% | 69.23% | 78.19% | 69.25% | -0.05 | +0.96 | – |

Agent decisions:

1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 2: TPE, structure fixed: lr x0.3, batch 32, mu 0.1.
1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 3: TPE, structure fixed: lr x0.3, batch 64, mu 0.001.
1. finish_workflow chosen by policy_fedprox: 3 of 3 configurations trained (fedprox).

Model left on every worker: ablation_training (worker2), global val 83.23%, test 83.22%, installed.
