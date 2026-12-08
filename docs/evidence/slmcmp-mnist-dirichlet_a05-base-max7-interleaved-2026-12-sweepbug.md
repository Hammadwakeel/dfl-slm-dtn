# Agentic end-to-end supervisor runs: MNIST, 3 seeds

Generated 2026-12-07 20:44 UTC by `scripts/paper_campaign.py`.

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
| decision_policy | slm |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 94.24% ± 1.88 |
| Best model test accuracy | 96.22% ± 0.47 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 97.94% ± 0.49 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 96.06% | Measurement | directed_ring | 22,682 | 96.70% ± 1.09% | n/a | 3 / 1 / 0 | 0.66 h |
| 17 | completed | 91.65% | Measurement | directed_ring | 129,770 | 95.59% ± 1.90% | n/a | 3 / 1 / 0 | 0.82 h |
| 42 | completed | 95.00% | Measurement | chain | 32,794 | 96.38% ± 0.91% | n/a | 3 / 1 / 0 | 0.90 h |

### Seed 2026 (run `f77efb19-67d6-4c64-9a0d-dafbc4a7b9e5`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 95.66% | 96.06% ± 1.17% | 97.70% |
| NAS | completed |  | nas-d3-w16x16x32-k5-conv-h64-drop20 | 22,682 |  |  |  |
| Measurement | completed | directed_ring | nas-d3-w16x16x32-k5-conv-h64-drop20 | 22,682 | 95.74% | 96.42% ± 1.34% | 97.97% |
| Aggregation sweep | completed | directed_ring |  |  |  |  |  |
| Measurement | completed | directed_ring | nas-d3-w16x16x32-k5-conv-h64-drop20 | 22,682 | 95.91% | 96.45% ± 1.08% | 98.09% |
| HPO | completed |  | hpo-adam-lr1e-3-bs32 | 22,682 |  |  |  |
| Measurement | completed | directed_ring | hpo-adam-lr1e-3-bs32 | 22,682 | 95.97% | 96.70% ± 1.09% | 98.19% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 95.66% | 93.70% | 96.06% | 94.22% | – | – | – |
| NAS | architecture nas-d3-w16x16x32-k5-conv-h64-drop20 (22682 params) | 95.74% | 92.40% | 96.42% | 93.34% | +0.08 | +0.08 | yes |
| Aggregation sweep | aggregation fedavg | 95.91% | 93.08% | 96.45% | 94.42% | +0.17 | +0.25 | yes |
| HPO | lr 0.001, batch 32 | 95.97% | 93.25% | 96.70% | 94.19% | +0.06 | +0.31 | yes |

Agent decisions:

1. run_nas chosen by slm: Search for a better CNN architecture to improve validation accuracy from 0.9566 toward target 0.995 on non-IID MNIST data.
1. optimize_aggregation chosen by slm: Workers' models may disagree on non-IID Dirichlet data; select best aggregation rule to improve validation accuracy toward 0.995 target.
1. run_hpo chosen by slm: Tune learning rate and batch size on each worker's data to improve validation accuracy toward 0.995 target, using the best NAS architecture and current topology.
1. finish_workflow chosen by rule: No further step is available.

Model left on every worker: Measurement (worker2), global val 97.90%, test 98.29%, installed.

### Seed 17 (run `900fb148-706b-4054-a636-8d1c52817a6a`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 91.45% | 91.65% ± 3.79% | 96.20% |
| NAS | completed |  | nas-d3-w16x64x64-k5-conv-h0-drop35 | 129,770 |  |  |  |
| Measurement | completed | directed_ring | nas-d3-w16x64x64-k5-conv-h0-drop35 | 129,770 | 94.37% | 94.67% ± 2.74% | 98.33% |
| Aggregation sweep | completed | directed_ring |  |  |  |  |  |
| Measurement | completed | directed_ring | nas-d3-w16x64x64-k5-conv-h0-drop35 | 129,770 | 95.44% | 95.59% ± 1.90% | 98.59% |
| Synchronization sweep | completed | directed_ring |  |  |  |  |  |
| Measurement | completed | directed_ring | nas-d3-w16x64x64-k5-conv-h0-drop35 | 129,770 | 95.11% | 95.45% ± 2.15% | 98.55% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 91.45% | 86.95% | 91.65% | 87.06% | – | – | – |
| NAS | architecture nas-d3-w16x64x64-k5-conv-h0-drop35 (129770 params) | 94.37% | 90.28% | 94.67% | 90.80% | +2.93 | +2.93 | yes |
| Aggregation sweep | aggregation trimmed_mean | 95.44% | 92.45% | 95.59% | 92.60% | +1.06 | +3.99 | yes |
| Synchronization sweep | sync semi_sync | 95.11% | 92.02% | 95.45% | 92.03% | -0.33 | +3.66 | yes |

Agent decisions:

1. run_nas chosen by slm: Baseline model achieved 0.914 accuracy; need to reach 0.995 on MNIST with Dirichlet A05 split. NAS will search for a better architecture on worker data to improve performance before optimizing other parameters.
1. optimize_aggregation chosen by slm: Workers' models may disagree on non-IID Dirichlet data; need to find best aggregation rule (fedavg, uniform, metropolis, trimmed_mean) to improve validation accuracy toward 0.995 target.
1. optimize_sync chosen by slm: Select best synchronization mode to minimize waiting on slow peers and improve validation accuracy toward 0.995 target.
1. finish_workflow chosen by rule: No further step is available.

Model left on every worker: Measurement (worker5), global val 98.40%, test 98.29%, installed.

### Seed 42 (run `b85d9158-e90f-49ef-b9f3-8aebb4ce4e69`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 94.86% | 95.00% ± 2.05% | 96.18% |
| NAS | completed |  | seed-baseline | 32,794 |  |  |  |
| Measurement | completed | directed_ring | seed-baseline | 32,794 | 94.87% | 95.16% ± 2.99% | 96.09% |
| Topology sweep | completed | chain |  |  |  |  |  |
| Measurement | completed | chain | seed-baseline | 32,794 | 95.66% | 95.77% ± 2.97% | 96.30% |
| Aggregation sweep | completed | chain |  |  |  |  |  |
| Measurement | completed | chain | seed-baseline | 32,794 | 96.26% | 96.38% ± 0.91% | 98.00% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 94.86% | 92.47% | 95.00% | 92.33% | – | – | – |
| NAS | architecture seed-baseline (32794 params) | 94.87% | 88.06% | 95.16% | 88.61% | +0.01 | +0.01 | yes |
| Topology sweep | topology chain | 95.66% | 90.08% | 95.77% | 89.94% | +0.79 | +0.80 | yes |
| Aggregation sweep | aggregation trimmed_mean | 96.26% | 93.68% | 96.38% | 94.12% | +0.60 | +1.40 | yes |

Agent decisions:

1. run_nas chosen by slm: Baseline model is small (0.9486 vs 0.995 target); NAS will search for a better CNN architecture on each worker's data to improve validation accuracy before tuning hyperparameters or optimizing topology.
1. optimize_topology chosen by slm: Improve topology selection for non-IID Dirichlet data to boost validation accuracy toward 0.995 target.
1. optimize_aggregation chosen by slm: Workers' models may disagree on non-IID Dirichlet data; need to select best aggregation rule (fedavg, uniform, metropolis, trimmed_mean) by quality-gated reward.
1. finish_workflow chosen by rule: No further step is available.

Model left on every worker: Measurement (worker5), global val 97.07%, test 97.24%, installed.
