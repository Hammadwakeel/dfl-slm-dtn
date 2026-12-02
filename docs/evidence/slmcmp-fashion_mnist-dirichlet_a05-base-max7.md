# Agentic end-to-end supervisor runs: FASHION_MNIST, 3 seeds

Generated 2026-12-02 02:06 UTC by `scripts/paper_campaign.py`.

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

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 78.43% ± 2.17 |
| Best model test accuracy | 87.51% ± 1.57 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 88.10% ± 0.94 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 79.58% | Measurement | mesh | 22,682 | 89.43% ± 0.00% | n/a | 3 / 1 / 0 | 1.11 h |
| 17 | completed | 80.32% | Measurement | directed_ring | 129,770 | 85.58% ± 1.02% | n/a | 3 / 1 / 0 | 0.75 h |
| 42 | completed | 75.39% | Measurement | mesh | 28,810 | 87.51% ± 0.00% | n/a | 3 / 1 / 0 | 0.83 h |

### Seed 2026 (run `b6ba1dcd-2982-432d-a495-7f95f9a993cb`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 79.74% | 79.58% ± 1.93% | 86.76% |
| NAS | completed |  | nas-d3-w16x16x32-k5-conv-h64-drop20 | 22,682 |  |  |  |
| Measurement | completed | directed_ring | nas-d3-w16x16x32-k5-conv-h64-drop20 | 22,682 | 82.52% | 82.03% ± 2.13% | 88.58% |
| Topology sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | nas-d3-w16x16x32-k5-conv-h64-drop20 | 22,682 | 89.97% | 89.43% ± 0.00% | 89.30% |
| Aggregation sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | nas-d3-w16x16x32-k5-conv-h64-drop20 | 22,682 | 89.57% | 89.34% ± 0.00% | 89.89% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 79.74% | 76.88% | 79.58% | 76.85% | – | – | – |
| NAS | architecture nas-d3-w16x16x32-k5-conv-h64-drop20 (22682 params) | 82.52% | 79.32% | 82.03% | 79.08% | +2.78 | +2.78 | yes |
| Topology sweep | topology mesh | 89.97% | 89.97% | 89.43% | 89.43% | +7.44 | +10.22 | yes |
| Aggregation sweep | aggregation trimmed_mean | 89.57% | 89.57% | 89.34% | 89.34% | -0.40 | +9.82 | yes |

Agent decisions:

1. run_nas chosen by slm: The baseline architecture is underperforming (79.7% accuracy) and needs improvement before further optimization steps. NAS will search for a better CNN architecture on each worker's data to establish a stronger foundation.
1. optimize_topology chosen by slm: Improve topology selection for non-IID fashion_mnist data to boost validation accuracy toward 0.995 target.
1. optimize_aggregation chosen by slm: Workers' models may disagree on non-IID fashion_mnist data; need to select best aggregation rule (fedavg, uniform, metropolis, trimmed_mean) to improve validation accuracy toward 0.995 target.
1. finish_workflow chosen by rule: No further step is available.

Model left on every worker: Measurement (worker1), global val 89.97%, test 89.43%, installed.

### Seed 17 (run `203e6df3-e588-4f2b-8d5d-1a91c3f5488b`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 81.21% | 80.32% ± 2.91% | 83.45% |
| NAS | completed |  | nas-d3-w16x64x64-k5-conv-h0-drop35 | 129,770 |  |  |  |
| Measurement | completed | directed_ring | nas-d3-w16x64x64-k5-conv-h0-drop35 | 129,770 | 85.89% | 85.44% ± 1.52% | 87.62% |
| Aggregation sweep | completed | directed_ring |  |  |  |  |  |
| Measurement | completed | directed_ring | nas-d3-w16x64x64-k5-conv-h0-drop35 | 129,770 | 86.19% | 85.58% ± 1.02% | 88.67% |
| Synchronization sweep | completed | directed_ring |  |  |  |  |  |
| Measurement | completed | directed_ring | nas-d3-w16x64x64-k5-conv-h0-drop35 | 129,770 | 84.66% | 84.07% ± 1.34% | 89.15% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 81.21% | 77.60% | 80.32% | 76.30% | – | – | – |
| NAS | architecture nas-d3-w16x64x64-k5-conv-h0-drop35 (129770 params) | 85.89% | 82.93% | 85.44% | 82.45% | +4.68 | +4.68 | yes |
| Aggregation sweep | aggregation trimmed_mean | 86.19% | 84.85% | 85.58% | 84.20% | +0.31 | +4.99 | yes |
| Synchronization sweep | sync async | 84.66% | 82.60% | 84.07% | 81.80% | -1.53 | +3.45 | no (reverted) |

Agent decisions:

1. run_nas chosen by slm: The baseline model achieved only 0.812 validation accuracy, which is far from the 0.995 target. Searching for a better small CNN architecture on each worker's data to improve performance before optimizing other hyperparameters.
1. optimize_aggregation chosen by slm: Workers' models may disagree on non-IID fashion_mnist data; need to find best aggregation rule (fedavg, uniform, metropolis, trimmed_mean) with current directed_ring topology to improve validation accuracy toward 0.995 target.
1. optimize_sync chosen by slm: Select best synchronization mode to minimize waiting on slow peers and improve validation accuracy toward 0.995 target.
1. finish_workflow chosen by rule: No further step is available.

Model left on every worker: Measurement (worker5), global val 87.97%, test 87.36%, installed.

### Seed 42 (run `7da6acbd-3497-4bf2-9049-32ffda677fab`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 75.40% | 75.39% ± 4.95% | 84.14% |
| NAS | completed |  | seed-baseline | 28,810 |  |  |  |
| Measurement | completed | directed_ring | seed-baseline | 28,810 | 76.65% | 76.39% ± 4.07% | 87.62% |
| Topology sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | seed-baseline | 28,810 | 88.07% | 87.51% ± 0.00% | 88.32% |
| Aggregation sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | seed-baseline | 28,810 | 86.68% | 86.53% ± 0.00% | 86.82% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 75.40% | 64.03% | 75.39% | 64.09% | – | – | – |
| NAS | architecture seed-baseline (28810 params) | 76.65% | 68.77% | 76.39% | 68.57% | +1.26 | +1.26 | yes |
| Topology sweep | topology mesh | 88.07% | 88.07% | 87.51% | 87.51% | +11.41 | +12.67 | yes |
| Aggregation sweep | aggregation fedavg | 86.68% | 86.68% | 86.53% | 86.53% | -1.38 | +11.29 | no (reverted) |

Agent decisions:

1. run_nas chosen by slm: The baseline model achieved only 0.754 validation accuracy, which is far from the 0.995 target. A better architecture search is needed to improve model performance before optimizing other hyperparameters or topology.
1. optimize_topology chosen by slm: Improve topology selection for non-IID fashion_mnist data to boost validation accuracy toward 0.995 target.
1. optimize_aggregation chosen by slm: Workers' models may disagree on non-IID fashion_mnist data; need to select best aggregation rule (fedavg, uniform, metropolis, trimmed_mean) by quality-gated reward to improve validation accuracy toward 0.995 target.
1. finish_workflow chosen by rule: No further step is available.

Model left on every worker: Measurement (worker1), global val 88.07%, test 87.51%, installed.
