# Agentic end-to-end supervisor runs: GTSRB, 3 seeds

Generated 2026-12-29 21:14 UTC by `scripts/paper_campaign.py`.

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
| dataset_split | dirichlet_a07 |
| rounds | 15 |
| local_epochs | 5 |
| measure_each_step | True |
| decision_policy | fedprox |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 86.13% ± 0.52 |
| Best model test accuracy | 86.13% ± 0.52 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 88.72% ± 0.53 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 85.99% | Baseline | directed_ring | 33,643 | 85.99% ± 2.04% | n/a | 0 / 0 / 0 | 0.55 h |
| 17 | completed | 85.58% | Baseline | directed_ring | 33,643 | 85.58% ± 2.58% | n/a | 0 / 0 / 0 | 0.47 h |
| 42 | completed | 86.83% | Baseline | directed_ring | 33,643 | 86.83% ± 2.14% | n/a | 0 / 0 / 0 | 0.52 h |

### Seed 2026 (run `509eccb5-8078-4d1c-bfd8-fc6507426346`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 33,643 | 91.34% | 85.99% ± 2.04% | 93.96% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs32-prox0.01 | 33,643 | 90.76% | 86.02% ± 2.09% | 93.28% |
| ablation_training | completed | directed_ring | baseline-lr0.3x-bs32-prox0.1 | 33,643 | 86.67% | 80.17% ± 1.80% | 90.53% |
| ablation_training | completed | directed_ring | baseline-lr3x-bs32-prox0.01 | 33,643 | 89.37% | 83.92% ± 1.77% | 92.84% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 91.34% | 88.24% | 85.99% | 83.00% | – | – | – |
| ablation_training | ablation_training | 90.76% | 87.96% | 86.02% | 83.19% | -0.59 | -0.59 | – |
| ablation_training | ablation_training | 86.67% | 83.40% | 80.17% | 77.97% | -4.09 | -4.68 | – |
| ablation_training | ablation_training | 89.37% | 86.51% | 83.92% | 81.13% | +2.71 | -1.97 | – |

Agent decisions:

1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 2: TPE, structure fixed: lr x0.3, batch 32, mu 0.1.
1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 3: TPE, structure fixed: lr x3, batch 32, mu 0.01.
1. finish_workflow chosen by policy_fedprox: 3 of 3 configurations trained (fedprox).

Model left on every worker: Baseline (worker2), global val 94.95%, test 88.00%, installed.

### Seed 17 (run `224d8c6f-b335-45cc-b855-34f459a1aca6`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 33,643 | 90.79% | 85.58% ± 2.58% | 93.93% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs32-prox0.01 | 33,643 | 90.68% | 85.78% ± 2.14% | 93.34% |
| ablation_training | completed | directed_ring | baseline-lr3x-bs32-prox0.1 | 33,643 | 89.57% | 84.28% ± 3.01% | 92.58% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs32-prox1 | 33,643 | 90.48% | 85.71% ± 2.86% | 93.37% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 90.79% | 87.61% | 85.58% | 81.54% | – | – | – |
| ablation_training | ablation_training | 90.68% | 88.06% | 85.78% | 82.34% | -0.11 | -0.11 | – |
| ablation_training | ablation_training | 89.57% | 84.52% | 84.28% | 79.10% | -1.11 | -1.22 | – |
| ablation_training | ablation_training | 90.48% | 86.69% | 85.71% | 81.93% | +0.91 | -0.31 | – |

Agent decisions:

1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 2: TPE, structure fixed: lr x3, batch 32, mu 0.1.
1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 3: TPE, structure fixed: lr x1, batch 32, mu 1.
1. finish_workflow chosen by policy_fedprox: 3 of 3 configurations trained (fedprox).

Model left on every worker: Baseline (worker4), global val 93.52%, test 88.93%, installed.

### Seed 42 (run `0afdb366-0b45-4eae-8b19-1d29d24414c3`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 33,643 | 91.68% | 86.83% ± 2.14% | 95.48% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs32-prox0.01 | 33,643 | 90.88% | 85.84% ± 1.75% | 94.68% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs32-prox1 | 33,643 | 90.91% | 86.07% ± 1.40% | 94.83% |
| ablation_training | completed | directed_ring | baseline-lr0.3x-bs32-prox1 | 33,643 | 85.81% | 79.90% ± 1.47% | 89.79% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 91.68% | 88.83% | 86.83% | 82.78% | – | – | – |
| ablation_training | ablation_training | 90.88% | 88.17% | 85.84% | 83.22% | -0.80 | -0.80 | – |
| ablation_training | ablation_training | 90.91% | 87.58% | 86.07% | 83.66% | +0.04 | -0.77 | – |
| ablation_training | ablation_training | 85.81% | 83.91% | 79.90% | 77.75% | -5.10 | -5.87 | – |

Agent decisions:

1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 2: TPE, structure fixed: lr x1, batch 32, mu 1.
1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 3: TPE, structure fixed: lr x0.3, batch 32, mu 1.
1. finish_workflow chosen by policy_fedprox: 3 of 3 configurations trained (fedprox).

Model left on every worker: Baseline (worker4), global val 94.59%, test 89.24%, installed.
