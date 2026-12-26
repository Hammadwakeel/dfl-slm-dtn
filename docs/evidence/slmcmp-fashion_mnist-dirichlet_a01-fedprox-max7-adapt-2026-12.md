# Agentic end-to-end supervisor runs: FASHION_MNIST, 3 seeds

Generated 2026-12-25 23:09 UTC by `scripts/paper_campaign.py`.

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
| dataset_split | dirichlet_a01 |
| rounds | 10 |
| local_epochs | 5 |
| measure_each_step | True |
| decision_policy | fedprox |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 42.31% ± 4.94 |
| Best model test accuracy | 43.66% ± 4.73 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 56.99% ± 1.34 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 36.27% | ablation_training | directed_ring | 28,810 | 37.19% ± 13.34% | n/a | 0 / 0 / 0 | 0.63 h |
| 17 | completed | 42.29% | ablation_training | directed_ring | 28,810 | 45.42% ± 9.21% | n/a | 0 / 0 / 0 | 0.64 h |
| 42 | completed | 48.36% | Baseline | directed_ring | 28,810 | 48.36% ± 5.20% | n/a | 0 / 0 / 0 | 0.69 h |

### Seed 2026 (run `6d01008e-b969-4162-babc-f7dec7931c42`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 36.55% | 36.27% ± 13.81% | 67.89% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs32-prox0.01 | 28,810 | 37.45% | 37.19% ± 13.34% | 56.49% |
| ablation_training | completed | directed_ring | baseline-lr3x-bs32-prox0.01 | 28,810 | 28.31% | 28.06% ± 15.31% | 57.22% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs64-prox0.001 | 28,810 | 35.39% | 35.09% ± 14.74% | 55.23% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 36.55% | 20.03% | 36.27% | 19.57% | – | – | – |
| ablation_training | ablation_training | 37.45% | 17.38% | 37.19% | 17.27% | +0.90 | +0.90 | – |
| ablation_training | ablation_training | 28.31% | 10.47% | 28.06% | 10.43% | -9.14 | -8.24 | – |
| ablation_training | ablation_training | 35.39% | 17.60% | 35.09% | 17.33% | +7.08 | -1.16 | – |

Agent decisions:

1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 2: TPE, structure fixed: lr x3, batch 32, mu 0.01.
1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 3: TPE, structure fixed: lr x1, batch 64, mu 0.001.
1. finish_workflow chosen by policy_fedprox: 3 of 3 configurations trained (fedprox).

Model left on every worker: ablation_training (worker4), global val 56.23%, test 55.27%, installed.

### Seed 17 (run `7e96e352-36de-49d4-a54e-4363ea79b241`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 42.53% | 42.29% ± 7.71% | 70.27% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs32-prox0.01 | 28,810 | 43.68% | 43.55% ± 9.29% | 75.09% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs32-prox0.1 | 28,810 | 38.94% | 38.80% ± 9.22% | 69.19% |
| ablation_training | completed | directed_ring | baseline-lr0.3x-bs64-prox0.01 | 28,810 | 45.66% | 45.42% ± 9.21% | 74.67% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 42.53% | 32.85% | 42.29% | 32.42% | – | – | – |
| ablation_training | ablation_training | 43.68% | 31.23% | 43.55% | 31.03% | +1.14 | +1.14 | – |
| ablation_training | ablation_training | 38.94% | 24.72% | 38.80% | 24.82% | -4.74 | -3.60 | – |
| ablation_training | ablation_training | 45.66% | 35.17% | 45.42% | 34.45% | +6.72 | +3.13 | – |

Agent decisions:

1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 2: TPE, structure fixed: lr x1, batch 32, mu 0.1.
1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 3: TPE, structure fixed: lr x0.3, batch 64, mu 0.01.
1. finish_workflow chosen by policy_fedprox: 3 of 3 configurations trained (fedprox).

Model left on every worker: ablation_training (worker7), global val 58.45%, test 58.55%, installed.

### Seed 42 (run `74bb3f31-b1d4-4a46-84c2-e1967e53b16a`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 48.86% | 48.36% ± 5.20% | 53.37% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs32-prox0.01 | 28,810 | 45.80% | 45.83% ± 10.31% | 47.61% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs32-prox0.001 | 28,810 | 48.29% | 47.75% ± 7.69% | 47.46% |
| ablation_training | completed | directed_ring | baseline-lr3x-bs64-prox0.001 | 28,810 | 43.21% | 42.92% ± 13.23% | 46.26% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 48.86% | 42.97% | 48.36% | 43.28% | – | – | – |
| ablation_training | ablation_training | 45.80% | 26.77% | 45.83% | 27.40% | -3.06 | -3.06 | – |
| ablation_training | ablation_training | 48.29% | 40.75% | 47.75% | 40.52% | +2.49 | -0.56 | – |
| ablation_training | ablation_training | 43.21% | 23.23% | 42.92% | 24.16% | -5.08 | -5.65 | – |

Agent decisions:

1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 2: TPE, structure fixed: lr x1, batch 32, mu 0.001.
1. ablation_training chosen by policy_fedprox: FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync. Trial 3: TPE, structure fixed: lr x3, batch 64, mu 0.001.
1. finish_workflow chosen by policy_fedprox: 3 of 3 configurations trained (fedprox).

Model left on every worker: Baseline (worker1), global val 57.35%, test 57.15%, installed.
