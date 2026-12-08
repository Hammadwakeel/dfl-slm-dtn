# Agentic end-to-end supervisor runs: MNIST, 3 seeds

Generated 2026-12-07 23:54 UTC by `scripts/paper_campaign.py`.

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
| dataset_split | dirichlet_a05 |
| rounds | 5 |
| local_epochs | 3 |
| measure_each_step | True |
| decision_policy | fedprox |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 94.45% ± 1.77 |
| Best model test accuracy | 94.54% ± 1.77 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 97.73% ± 0.47 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 96.20% | ablation_training | directed_ring | 32,794 | 96.31% ± 1.05% | n/a | 0 / 0 / 0 | 0.52 h |
| 17 | completed | 92.03% | ablation_training | directed_ring | 32,794 | 92.12% ± 3.30% | n/a | 0 / 0 / 0 | 0.48 h |
| 42 | completed | 95.11% | ablation_training | directed_ring | 32,794 | 95.19% ± 2.72% | n/a | 0 / 0 / 0 | 0.54 h |

### Seed 2026 (run `79dad73a-1d6a-4542-8e9f-b41f6b5b50d5`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 95.71% | 96.20% ± 1.17% | 97.66% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs32-prox0.01 | 32,794 | 95.83% | 96.31% ± 1.05% | 98.15% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs64-prox0.01 | 32,794 | 94.81% | 95.57% ± 1.57% | 97.54% |
| ablation_training | completed | directed_ring | baseline-lr0.3x-bs32-prox1 | 32,794 | 94.21% | 94.83% ± 1.72% | 97.34% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 95.71% | 93.65% | 96.20% | 94.13% | – | – | – |
| ablation_training | ablation_training | 95.83% | 94.32% | 96.31% | 94.75% | +0.12 | +0.12 | – |
| ablation_training | ablation_training | 94.81% | 92.28% | 95.57% | 93.42% | -1.02 | -0.90 | – |
| ablation_training | ablation_training | 94.21% | 90.80% | 94.83% | 91.11% | -0.61 | -1.50 | – |

Agent decisions:

1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 2: TPE, structure fixed: lr x1, batch 64, mu 0.01.
1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 3: TPE, structure fixed: lr x0.3, batch 32, mu 1.
1. finish_workflow chosen by policy_fedprox: 3 of 3 configurations trained (fedprox).

Model left on every worker: ablation_training (worker2), global val 97.37%, test 97.83%, installed.

### Seed 17 (run `f4a14482-94bf-4922-8abb-9ae97a90cca4`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 91.76% | 92.03% ± 3.77% | 97.20% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs32-prox0.01 | 32,794 | 90.90% | 91.29% ± 3.22% | 96.51% |
| ablation_training | completed | directed_ring | baseline-lr3x-bs64-prox0.01 | 32,794 | 91.81% | 92.12% ± 3.30% | 97.27% |
| ablation_training | completed | directed_ring | baseline-lr0.3x-bs64-prox0.001 | 32,794 | 89.71% | 89.59% ± 5.19% | 96.97% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 91.76% | 86.15% | 92.03% | 86.41% | – | – | – |
| ablation_training | ablation_training | 90.90% | 86.36% | 91.29% | 86.82% | -0.86 | -0.86 | – |
| ablation_training | ablation_training | 91.81% | 87.60% | 92.12% | 88.25% | +0.91 | +0.05 | – |
| ablation_training | ablation_training | 89.71% | 83.38% | 89.59% | 82.84% | -2.10 | -2.05 | – |

Agent decisions:

1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 2: TPE, structure fixed: lr x3, batch 64, mu 0.01.
1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 3: TPE, structure fixed: lr x0.3, batch 64, mu 0.001.
1. finish_workflow chosen by policy_fedprox: 3 of 3 configurations trained (fedprox).

Model left on every worker: ablation_training (worker4), global val 97.05%, test 97.11%, installed.

### Seed 42 (run `7fe13cb3-580d-4d43-9ebf-10b7c09419d9`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 94.81% | 95.11% ± 2.44% | 96.00% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs32-prox0.01 | 32,794 | 95.18% | 95.19% ± 2.72% | 96.23% |
| ablation_training | completed | directed_ring | baseline-lr0.3x-bs32-prox1 | 32,794 | 94.17% | 94.33% ± 1.78% | 95.08% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs64-prox0.001 | 32,794 | 94.36% | 94.47% ± 2.50% | 95.93% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 94.81% | 91.58% | 95.11% | 91.58% | – | – | – |
| ablation_training | ablation_training | 95.18% | 90.92% | 95.19% | 90.18% | +0.37 | +0.37 | – |
| ablation_training | ablation_training | 94.17% | 91.87% | 94.33% | 91.81% | -1.01 | -0.64 | – |
| ablation_training | ablation_training | 94.36% | 90.45% | 94.47% | 91.01% | +0.19 | -0.45 | – |

Agent decisions:

1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 2: TPE, structure fixed: lr x0.3, batch 32, mu 1.
1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 3: TPE, structure fixed: lr x1, batch 64, mu 0.001.
1. finish_workflow chosen by policy_fedprox: 3 of 3 configurations trained (fedprox).

Model left on every worker: ablation_training (worker7), global val 98.02%, test 98.24%, installed.
