# Agentic end-to-end supervisor runs: UCI_HAR, 3 seeds

Generated 2026-12-27 21:10 UTC by `scripts/paper_campaign.py`.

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
| dataset_split | dirichlet_a05 |
| rounds | 10 |
| local_epochs | 5 |
| measure_each_step | True |
| decision_policy | fedprox |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 86.73% ± 1.07 |
| Best model test accuracy | 86.90% ± 1.04 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 91.51% ± 0.38 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 85.82% | ablation_training | directed_ring | 28,294 | 85.70% ± 5.81% | n/a | 0 / 0 / 0 | 0.13 h |
| 17 | completed | 86.14% | ablation_training | directed_ring | 28,294 | 86.78% ± 6.21% | n/a | 0 / 0 / 0 | 0.15 h |
| 42 | completed | 88.23% | Baseline | directed_ring | 28,294 | 88.23% ± 2.43% | n/a | 0 / 0 / 0 | 0.18 h |

### Seed 2026 (run `106a4f83-2247-457c-85ad-672edf94b660`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,294 | 89.16% | 85.82% ± 6.88% | 92.87% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs32-prox0.01 | 28,294 | 90.05% | 85.70% ± 5.81% | 93.07% |
| ablation_training | completed | directed_ring | baseline-lr0.3x-bs32-prox0.001 | 28,294 | 89.15% | 85.02% ± 6.33% | 92.33% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs64-prox1 | 28,294 | 87.89% | 83.80% ± 6.22% | 92.68% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 89.16% | 73.37% | 85.82% | 70.44% | – | – | – |
| ablation_training | ablation_training | 90.05% | 77.17% | 85.70% | 72.68% | +0.88 | +0.88 | – |
| ablation_training | ablation_training | 89.15% | 75.82% | 85.02% | 70.68% | -0.90 | -0.02 | – |
| ablation_training | ablation_training | 87.89% | 75.82% | 83.80% | 73.57% | -1.26 | -1.27 | – |

Agent decisions:

1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 2: TPE, structure fixed: lr x0.3, batch 32, mu 0.001.
1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 3: TPE, structure fixed: lr x1, batch 64, mu 1.
1. finish_workflow chosen by policy_fedprox: 3 of 3 configurations trained (fedprox).

Model left on every worker: ablation_training (worker1), global val 94.97%, test 90.97%, installed.

### Seed 17 (run `045d4536-a718-449a-b577-a9cd767e20d7`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,294 | 91.07% | 86.14% ± 3.12% | 93.65% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs32-prox0.01 | 28,294 | 91.36% | 85.88% ± 5.50% | 93.67% |
| ablation_training | completed | directed_ring | baseline-lr3x-bs32-prox0.1 | 28,294 | 91.75% | 86.78% ± 6.21% | 92.88% |
| ablation_training | completed | directed_ring | baseline-lr0.3x-bs64-prox0.1 | 28,294 | 90.13% | 85.34% ± 5.54% | 92.42% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 91.07% | 79.08% | 86.14% | 79.88% | – | – | – |
| ablation_training | ablation_training | 91.36% | 78.53% | 85.88% | 74.86% | +0.29 | +0.29 | – |
| ablation_training | ablation_training | 91.75% | 74.86% | 86.78% | 70.89% | +0.39 | +0.68 | – |
| ablation_training | ablation_training | 90.13% | 73.51% | 85.34% | 73.02% | -1.61 | -0.93 | – |

Agent decisions:

1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 2: TPE, structure fixed: lr x3, batch 32, mu 0.1.
1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 3: TPE, structure fixed: lr x0.3, batch 64, mu 0.1.
1. finish_workflow chosen by policy_fedprox: 3 of 3 configurations trained (fedprox).

Model left on every worker: ablation_training (worker4), global val 95.52%, test 91.75%, installed.

### Seed 42 (run `a5dc58d4-dc84-478e-8cc2-c73edfde44c3`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,294 | 92.20% | 88.23% ± 2.43% | 94.07% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs32-prox0.01 | 28,294 | 92.07% | 88.74% ± 2.95% | 94.31% |
| ablation_training | completed | directed_ring | baseline-lr0.3x-bs64-prox0.001 | 28,294 | 89.66% | 86.39% ± 3.13% | 94.12% |
| ablation_training | completed | directed_ring | baseline-lr3x-bs32-prox1 | 28,294 | 87.25% | 84.70% ± 5.46% | 93.73% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 92.20% | 87.77% | 88.23% | 82.73% | – | – | – |
| ablation_training | ablation_training | 92.07% | 86.68% | 88.74% | 81.61% | -0.14 | -0.14 | – |
| ablation_training | ablation_training | 89.66% | 83.42% | 86.39% | 80.42% | -2.41 | -2.55 | – |
| ablation_training | ablation_training | 87.25% | 78.26% | 84.70% | 76.31% | -2.41 | -4.96 | – |

Agent decisions:

1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 2: TPE, structure fixed: lr x0.3, batch 64, mu 0.001.
1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 3: TPE, structure fixed: lr x3, batch 32, mu 1.
1. finish_workflow chosen by policy_fedprox: 3 of 3 configurations trained (fedprox).

Model left on every worker: Baseline (worker1), global val 94.70%, test 91.79%, installed.
