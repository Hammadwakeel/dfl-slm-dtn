# Agentic end-to-end supervisor runs: GTSRB, 3 seeds

Generated 2026-12-30 03:41 UTC by `scripts/paper_campaign.py`.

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
| dataset_split | dirichlet_a01 |
| rounds | 15 |
| local_epochs | 5 |
| measure_each_step | True |
| decision_policy | fedprox |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 46.53% ± 2.31 |
| Best model test accuracy | 47.15% ± 1.97 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 59.12% ± 1.73 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 47.70% | ablation_training | directed_ring | 33,643 | 47.67% ± 8.74% | n/a | 0 / 0 / 0 | 0.69 h |
| 17 | completed | 48.57% | ablation_training | directed_ring | 33,643 | 49.26% ± 4.82% | n/a | 0 / 0 / 0 | 0.76 h |
| 42 | completed | 43.30% | ablation_training | directed_ring | 33,643 | 44.51% ± 7.79% | n/a | 0 / 0 / 0 | 0.66 h |

### Seed 2026 (run `33bfad66-1f7d-4e70-b174-f6f2f7e12b1f`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 33,643 | 50.48% | 47.70% ± 8.32% | 56.42% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs32-prox0.01 | 33,643 | 50.73% | 48.03% ± 9.94% | 55.51% |
| ablation_training | completed | directed_ring | baseline-lr0.3x-bs32-prox0.01 | 33,643 | 46.49% | 43.60% ± 7.43% | 52.69% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs32-prox0.1 | 33,643 | 50.88% | 47.67% ± 8.74% | 55.34% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 50.48% | 35.58% | 47.70% | 32.64% | – | – | – |
| ablation_training | ablation_training | 50.73% | 31.04% | 48.03% | 28.61% | +0.24 | +0.24 | – |
| ablation_training | ablation_training | 46.49% | 34.17% | 43.60% | 30.50% | -4.23 | -3.99 | – |
| ablation_training | ablation_training | 50.88% | 33.61% | 47.67% | 30.07% | +4.39 | +0.40 | – |

Agent decisions:

1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 2: TPE, structure fixed: lr x0.3, batch 32, mu 0.01.
1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 3: TPE, structure fixed: lr x1, batch 32, mu 0.1.
1. finish_workflow chosen by policy_fedprox: 3 of 3 configurations trained (fedprox).

Model left on every worker: ablation_training (worker1), global val 64.07%, test 61.48%, installed.

### Seed 17 (run `e6be4754-8cb8-47c9-b459-1a54c0cc87da`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 33,643 | 50.84% | 48.57% ± 3.34% | 64.79% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs32-prox0.01 | 33,643 | 51.44% | 49.26% ± 4.82% | 64.46% |
| ablation_training | completed | directed_ring | baseline-lr3x-bs32-prox1 | 33,643 | 48.22% | 46.41% ± 3.07% | 60.31% |
| ablation_training | completed | directed_ring | baseline-lr0.3x-bs32-prox0.01 | 33,643 | 45.75% | 42.94% ± 3.52% | 55.76% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 50.84% | 47.49% | 48.57% | 43.74% | – | – | – |
| ablation_training | ablation_training | 51.44% | 44.15% | 49.26% | 40.86% | +0.60 | +0.60 | – |
| ablation_training | ablation_training | 48.22% | 43.97% | 46.41% | 41.61% | -3.22 | -2.62 | – |
| ablation_training | ablation_training | 45.75% | 39.48% | 42.94% | 36.14% | -2.47 | -5.09 | – |

Agent decisions:

1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 2: TPE, structure fixed: lr x3, batch 32, mu 1.
1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 3: TPE, structure fixed: lr x0.3, batch 32, mu 0.01.
1. finish_workflow chosen by policy_fedprox: 3 of 3 configurations trained (fedprox).

Model left on every worker: ablation_training (worker5), global val 60.80%, test 57.39%, installed.

### Seed 42 (run `3aa969e7-8657-429d-8fc6-e18b5ccb1520`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 33,643 | 44.67% | 43.30% ± 7.43% | 62.08% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs32-prox0.01 | 33,643 | 46.30% | 44.51% ± 7.79% | 62.79% |
| ablation_training | completed | directed_ring | baseline-lr3x-bs32-prox0.1 | 33,643 | 44.62% | 42.89% ± 9.24% | 65.53% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs32-prox0.001 | 33,643 | 45.50% | 43.94% ± 7.41% | 64.24% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 44.67% | 31.42% | 43.30% | 29.21% | – | – | – |
| ablation_training | ablation_training | 46.30% | 33.08% | 44.51% | 29.72% | +1.63 | +1.63 | – |
| ablation_training | ablation_training | 44.62% | 30.37% | 42.89% | 28.12% | -1.68 | -0.05 | – |
| ablation_training | ablation_training | 45.50% | 34.86% | 43.94% | 32.24% | +0.88 | +0.83 | – |

Agent decisions:

1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 2: TPE, structure fixed: lr x3, batch 32, mu 0.1.
1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 3: TPE, structure fixed: lr x1, batch 32, mu 0.001.
1. finish_workflow chosen by policy_fedprox: 3 of 3 configurations trained (fedprox).

Model left on every worker: ablation_training (worker6), global val 62.02%, test 58.50%, installed.
