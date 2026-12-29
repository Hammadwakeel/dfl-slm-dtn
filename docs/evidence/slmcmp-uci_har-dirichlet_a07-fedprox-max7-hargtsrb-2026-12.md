# Agentic end-to-end supervisor runs: UCI_HAR, 3 seeds

Generated 2026-12-28 18:01 UTC by `scripts/paper_campaign.py`.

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
| dataset_split | dirichlet_a07 |
| rounds | 10 |
| local_epochs | 5 |
| measure_each_step | True |
| decision_policy | fedprox |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 88.76% ± 1.59 |
| Best model test accuracy | 88.91% ± 1.69 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 92.41% ± 0.52 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 90.09% | ablation_training | directed_ring | 28,294 | 90.16% ± 1.90% | n/a | 0 / 0 / 0 | 0.12 h |
| 17 | completed | 86.52% | Baseline | directed_ring | 28,294 | 86.52% ± 3.61% | n/a | 0 / 0 / 0 | 0.12 h |
| 42 | completed | 89.68% | ablation_training | directed_ring | 28,294 | 90.05% ± 2.54% | n/a | 0 / 0 / 0 | 0.16 h |

### Seed 2026 (run `ca7b6f15-a323-4cf0-ae94-468bf0263772`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,294 | 93.94% | 90.09% ± 1.60% | 95.86% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs32-prox0.01 | 28,294 | 94.41% | 90.16% ± 1.90% | 96.12% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs32-prox1 | 28,294 | 94.34% | 89.82% ± 1.66% | 96.13% |
| ablation_training | completed | directed_ring | baseline-lr3x-bs64-prox0.01 | 28,294 | 92.37% | 87.41% ± 2.22% | 95.09% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 93.94% | 89.13% | 90.09% | 87.34% | – | – | – |
| ablation_training | ablation_training | 94.41% | 88.86% | 90.16% | 85.85% | +0.48 | +0.48 | – |
| ablation_training | ablation_training | 94.34% | 90.90% | 89.82% | 87.41% | -0.07 | +0.41 | – |
| ablation_training | ablation_training | 92.37% | 86.55% | 87.41% | 82.35% | -1.97 | -1.56 | – |

Agent decisions:

1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 2: TPE, structure fixed: lr x1, batch 32, mu 1.
1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 3: TPE, structure fixed: lr x3, batch 64, mu 0.01.
1. finish_workflow chosen by policy_fedprox: 3 of 3 configurations trained (fedprox).

Model left on every worker: ablation_training (worker2), global val 96.47%, test 91.72%, installed.

### Seed 17 (run `6850ddd7-8790-4cb3-ad10-d2c2e0d59a8d`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,294 | 91.05% | 86.52% ± 3.61% | 96.29% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs32-prox0.01 | 28,294 | 90.52% | 86.36% ± 4.31% | 96.00% |
| ablation_training | completed | directed_ring | baseline-lr3x-bs64-prox0.1 | 28,294 | 85.89% | 81.04% ± 9.63% | 91.75% |
| ablation_training | completed | directed_ring | baseline-lr0.3x-bs32-prox0.001 | 28,294 | 89.88% | 85.22% ± 3.26% | 95.85% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 91.05% | 86.01% | 86.52% | 80.86% | – | – | – |
| ablation_training | ablation_training | 90.52% | 83.29% | 86.36% | 79.84% | -0.53 | -0.53 | – |
| ablation_training | ablation_training | 85.89% | 68.34% | 81.04% | 62.74% | -4.64 | -5.16 | – |
| ablation_training | ablation_training | 89.88% | 82.47% | 85.22% | 79.95% | +3.99 | -1.17 | – |

Agent decisions:

1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 2: TPE, structure fixed: lr x3, batch 64, mu 0.1.
1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 3: TPE, structure fixed: lr x0.3, batch 32, mu 0.001.
1. finish_workflow chosen by policy_fedprox: 3 of 3 configurations trained (fedprox).

Model left on every worker: Baseline (worker6), global val 95.24%, test 92.98%, installed.

### Seed 42 (run `b37147fe-8d13-4b94-9937-c4d3c0ad9ea5`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,294 | 94.06% | 89.68% ± 2.10% | 95.64% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs32-prox0.01 | 28,294 | 94.14% | 90.05% ± 2.54% | 96.35% |
| ablation_training | completed | directed_ring | baseline-lr3x-bs32-prox0.001 | 28,294 | 93.34% | 89.41% ± 1.81% | 95.40% |
| ablation_training | completed | directed_ring | baseline-lr0.3x-bs64-prox0.01 | 28,294 | 91.73% | 87.12% ± 2.29% | 95.59% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 94.06% | 91.30% | 89.68% | 86.12% | – | – | – |
| ablation_training | ablation_training | 94.14% | 89.27% | 90.05% | 84.39% | +0.08 | +0.08 | – |
| ablation_training | ablation_training | 93.34% | 89.40% | 89.41% | 85.65% | -0.80 | -0.71 | – |
| ablation_training | ablation_training | 91.73% | 88.32% | 87.12% | 82.86% | -1.61 | -2.33 | – |

Agent decisions:

1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 2: TPE, structure fixed: lr x3, batch 32, mu 0.001.
1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 3: TPE, structure fixed: lr x0.3, batch 64, mu 0.01.
1. finish_workflow chosen by policy_fedprox: 3 of 3 configurations trained (fedprox).

Model left on every worker: ablation_training (worker5), global val 96.47%, test 92.53%, installed.
