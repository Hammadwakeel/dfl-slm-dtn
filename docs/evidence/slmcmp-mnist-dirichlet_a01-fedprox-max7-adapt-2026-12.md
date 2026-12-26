# Agentic end-to-end supervisor runs: MNIST, 3 seeds

Generated 2026-12-25 14:24 UTC by `scripts/paper_campaign.py`.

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
| dataset_split | dirichlet_a01 |
| rounds | 5 |
| local_epochs | 3 |
| measure_each_step | True |
| decision_policy | fedprox |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 54.14% ± 6.08 |
| Best model test accuracy | 54.40% ± 6.28 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 62.54% ± 5.10 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 60.74% | ablation_training | directed_ring | 32,794 | 61.25% ± 6.69% | n/a | 0 / 0 / 0 | 0.44 h |
| 17 | completed | 46.06% | ablation_training | directed_ring | 32,794 | 46.08% ± 7.68% | n/a | 0 / 0 / 0 | 0.53 h |
| 42 | completed | 55.63% | ablation_training | directed_ring | 32,794 | 55.87% ± 5.98% | n/a | 0 / 0 / 0 | 0.74 h |

### Seed 2026 (run `2cd4da05-bf46-447d-97e7-e4097c8a9bb0`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 60.13% | 60.74% ± 9.74% | 79.00% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs32-prox0.01 | 32,794 | 59.84% | 60.16% ± 9.30% | 73.72% |
| ablation_training | completed | directed_ring | baseline-lr3x-bs32-prox0.1 | 32,794 | 56.23% | 56.88% ± 7.59% | 66.02% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs64-prox0.001 | 32,794 | 60.77% | 61.25% ± 6.69% | 75.98% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 60.13% | 50.83% | 60.74% | 51.38% | – | – | – |
| ablation_training | ablation_training | 59.84% | 47.84% | 60.16% | 48.04% | -0.29 | -0.29 | – |
| ablation_training | ablation_training | 56.23% | 46.34% | 56.88% | 47.28% | -3.62 | -3.90 | – |
| ablation_training | ablation_training | 60.77% | 49.46% | 61.25% | 50.52% | +4.54 | +0.64 | – |

Agent decisions:

1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 2: TPE, structure fixed: lr x3, batch 32, mu 0.1.
1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 3: TPE, structure fixed: lr x1, batch 64, mu 0.001.
1. finish_workflow chosen by policy_fedprox: 3 of 3 configurations trained (fedprox).

Model left on every worker: ablation_training (worker6), global val 69.54%, test 69.66%, installed.

### Seed 17 (run `3739e6ea-eef6-4e56-8a92-888b867bdbaa`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 45.86% | 46.06% ± 6.96% | 65.25% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs32-prox0.01 | 32,794 | 45.95% | 46.08% ± 7.68% | 63.40% |
| ablation_training | completed | directed_ring | baseline-lr3x-bs32-prox0.01 | 32,794 | 41.63% | 41.70% ± 8.97% | 59.11% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs64-prox1 | 32,794 | 44.96% | 45.10% ± 6.73% | 65.27% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 45.86% | 35.56% | 46.06% | 35.65% | – | – | – |
| ablation_training | ablation_training | 45.95% | 36.99% | 46.08% | 36.82% | +0.09 | +0.09 | – |
| ablation_training | ablation_training | 41.63% | 30.24% | 41.70% | 30.49% | -4.32 | -4.23 | – |
| ablation_training | ablation_training | 44.96% | 38.04% | 45.10% | 37.91% | +3.32 | -0.90 | – |

Agent decisions:

1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 2: TPE, structure fixed: lr x3, batch 32, mu 0.01.
1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 3: TPE, structure fixed: lr x1, batch 64, mu 1.
1. finish_workflow chosen by policy_fedprox: 3 of 3 configurations trained (fedprox).

Model left on every worker: ablation_training (worker1), global val 58.03%, test 57.98%, installed.

### Seed 42 (run `5ce0bb19-9c41-49f1-9028-8c0a97ce8ed7`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 55.47% | 55.63% ± 6.32% | 78.43% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs32-prox0.01 | 32,794 | 56.01% | 55.87% ± 5.98% | 78.97% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs64-prox0.1 | 32,794 | 53.87% | 54.05% ± 7.53% | 77.97% |
| ablation_training | completed | directed_ring | baseline-lr3x-bs32-prox0.001 | 32,794 | 52.01% | 52.28% ± 8.50% | 72.18% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 55.47% | 39.49% | 55.63% | 39.26% | – | – | – |
| ablation_training | ablation_training | 56.01% | 40.49% | 55.87% | 40.48% | +0.55 | +0.55 | – |
| ablation_training | ablation_training | 53.87% | 35.62% | 54.05% | 35.34% | -2.15 | -1.60 | – |
| ablation_training | ablation_training | 52.01% | 36.62% | 52.28% | 36.90% | -1.85 | -3.45 | – |

Agent decisions:

1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 2: TPE, structure fixed: lr x1, batch 64, mu 0.1.
1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 3: TPE, structure fixed: lr x3, batch 32, mu 0.001.
1. finish_workflow chosen by policy_fedprox: 3 of 3 configurations trained (fedprox).

Model left on every worker: ablation_training (worker3), global val 59.64%, test 59.99%, installed.
