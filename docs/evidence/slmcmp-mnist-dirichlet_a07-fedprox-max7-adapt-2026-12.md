# Agentic end-to-end supervisor runs: MNIST, 3 seeds

Generated 2026-12-26 17:07 UTC by `scripts/paper_campaign.py`.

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
| decision_policy | fedprox |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 94.89% ± 1.84 |
| Best model test accuracy | 95.58% ± 1.24 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 97.70% ± 0.33 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 95.84% | Baseline | directed_ring | 32,794 | 95.84% ± 2.21% | n/a | 0 / 0 / 0 | 0.51 h |
| 17 | completed | 92.32% | ablation_training | directed_ring | 32,794 | 93.95% ± 3.83% | n/a | 0 / 0 / 0 | 0.40 h |
| 42 | completed | 96.51% | ablation_training | directed_ring | 32,794 | 96.95% ± 0.47% | n/a | 0 / 0 / 0 | 0.47 h |

### Seed 2026 (run `c71e3981-8260-4fe9-ae96-0523c5b64853`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 95.30% | 95.84% ± 2.21% | 96.15% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs32-prox0.01 | 32,794 | 94.77% | 95.38% ± 3.43% | 95.53% |
| ablation_training | completed | directed_ring | baseline-lr3x-bs64-prox1 | 32,794 | 93.92% | 94.37% ± 4.17% | 94.24% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs32-prox0.001 | 32,794 | 95.25% | 95.68% ± 3.13% | 95.95% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 95.30% | 91.22% | 95.84% | 91.76% | – | – | – |
| ablation_training | ablation_training | 94.77% | 88.78% | 95.38% | 89.26% | -0.53 | -0.53 | – |
| ablation_training | ablation_training | 93.92% | 84.88% | 94.37% | 85.59% | -0.85 | -1.38 | – |
| ablation_training | ablation_training | 95.25% | 89.70% | 95.68% | 89.88% | +1.33 | -0.05 | – |

Agent decisions:

1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 2: TPE, structure fixed: lr x3, batch 64, mu 1.
1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 3: TPE, structure fixed: lr x1, batch 32, mu 0.001.
1. finish_workflow chosen by policy_fedprox: 3 of 3 configurations trained (fedprox).

Model left on every worker: Baseline (worker2), global val 97.75%, test 98.09%, installed.

### Seed 17 (run `4bf26f26-f8b0-4a09-a36d-24133ea7e895`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 92.32% | 92.32% ± 5.18% | 97.97% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs32-prox0.01 | 32,794 | 93.12% | 93.19% ± 4.77% | 97.72% |
| ablation_training | completed | directed_ring | baseline-lr3x-bs64-prox0.1 | 32,794 | 93.23% | 93.12% ± 4.69% | 97.33% |
| ablation_training | completed | directed_ring | baseline-lr0.3x-bs64-prox0.001 | 32,794 | 93.88% | 93.95% ± 3.83% | 97.30% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 92.32% | 84.71% | 92.32% | 84.59% | – | – | – |
| ablation_training | ablation_training | 93.12% | 86.16% | 93.19% | 86.19% | +0.80 | +0.80 | – |
| ablation_training | ablation_training | 93.23% | 86.70% | 93.12% | 86.71% | +0.10 | +0.91 | – |
| ablation_training | ablation_training | 93.88% | 87.70% | 93.95% | 87.59% | +0.66 | +1.56 | – |

Agent decisions:

1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 2: TPE, structure fixed: lr x3, batch 64, mu 0.1.
1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 3: TPE, structure fixed: lr x0.3, batch 64, mu 0.001.
1. finish_workflow chosen by policy_fedprox: 3 of 3 configurations trained (fedprox).

Model left on every worker: ablation_training (worker7), global val 97.03%, test 97.29%, installed.

### Seed 42 (run `cdba08dc-2286-4033-b441-dfc9448b8dd3`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 96.31% | 96.51% ± 0.97% | 96.64% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs32-prox0.01 | 32,794 | 96.78% | 96.95% ± 0.47% | 97.22% |
| ablation_training | completed | directed_ring | baseline-lr3x-bs64-prox0.001 | 32,794 | 95.06% | 95.19% ± 3.18% | 95.26% |
| ablation_training | completed | directed_ring | baseline-lr0.3x-bs32-prox0.1 | 32,794 | 96.57% | 96.70% ± 0.26% | 97.14% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 96.31% | 94.62% | 96.51% | 95.41% | – | – | – |
| ablation_training | ablation_training | 96.78% | 96.28% | 96.95% | 96.18% | +0.47 | +0.47 | – |
| ablation_training | ablation_training | 95.06% | 87.53% | 95.19% | 88.07% | -1.73 | -1.26 | – |
| ablation_training | ablation_training | 96.57% | 96.30% | 96.70% | 96.28% | +1.52 | +0.26 | – |

Agent decisions:

1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 2: TPE, structure fixed: lr x3, batch 64, mu 0.001.
1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 3: TPE, structure fixed: lr x0.3, batch 32, mu 0.1.
1. finish_workflow chosen by policy_fedprox: 3 of 3 configurations trained (fedprox).

Model left on every worker: ablation_training (worker7), global val 97.67%, test 97.73%, installed.
