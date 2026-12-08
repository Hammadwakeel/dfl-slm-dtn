# Agentic end-to-end supervisor runs: FASHION_MNIST, 3 seeds

Generated 2026-12-08 15:23 UTC by `scripts/paper_campaign.py`.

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
| decision_policy | slm |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 78.47% ± 2.54 |
| Best model test accuracy | 89.09% ± 1.46 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 89.09% ± 1.46 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 79.22% | Measurement | mesh | 22,682 | 89.27% ± 0.00% | n/a | 3 / 1 / 0 | 1.13 h |
| 17 | completed | 81.14% | Measurement | mesh | 129,770 | 90.78% ± 0.00% | n/a | 3 / 1 / 0 | 0.84 h |
| 42 | completed | 75.05% | Measurement | mesh | 28,810 | 87.21% ± 0.00% | n/a | 3 / 1 / 0 | 0.78 h |

### Seed 2026 (run `660a3d86-5f34-45f3-9e03-4c2165963dbb`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 79.56% | 79.22% ± 2.34% | 87.13% |
| NAS | completed |  | nas-d3-w16x16x32-k5-conv-h64-drop20 | 22,682 |  |  |  |
| Measurement | completed | directed_ring | nas-d3-w16x16x32-k5-conv-h64-drop20 | 22,682 | 83.15% | 82.56% ± 1.55% | 88.48% |
| Topology sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | nas-d3-w16x16x32-k5-conv-h64-drop20 | 22,682 | 89.93% | 89.27% ± 0.00% | 89.66% |
| Aggregation sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | nas-d3-w16x16x32-k5-conv-h64-drop20 | 22,682 | 89.13% | 89.17% ± 0.00% | 89.84% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 79.56% | 75.22% | 79.22% | 75.34% | – | – | – |
| NAS | architecture nas-d3-w16x16x32-k5-conv-h64-drop20 (22682 params) | 83.15% | 79.58% | 82.56% | 79.57% | +3.59 | +3.59 | yes |
| Topology sweep | topology mesh | 89.93% | 89.93% | 89.27% | 89.27% | +6.78 | +10.37 | yes |
| Aggregation sweep | aggregation uniform | 89.13% | 89.13% | 89.17% | 89.17% | -0.80 | +9.57 | no (reverted) |

Agent decisions:

1. run_nas chosen by slm: Baseline model accuracy (0.796) is far from target (0.995). Need to search for a better small CNN architecture on worker data before optimizing other hyperparameters.
1. optimize_topology chosen by slm: Improve accuracy on non-IID fashion_mnist data with 8 workers; current directed_ring topology may not be optimal.
1. optimize_aggregation chosen by slm: Workers' models may disagree on non-IID fashion_mnist data; need to find best aggregation rule (fedavg, uniform, metropolis, trimmed_mean) for mesh topology to maximize validation accuracy.
1. finish_workflow chosen by rule: No further step is available.

Model left on every worker: Measurement (worker1), global val 89.93%, test 89.27%, installed.

### Seed 17 (run `d33aa794-ff27-4f4a-a8fe-7858bd84c21b`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 82.02% | 81.14% ± 3.35% | 83.51% |
| NAS | completed |  | nas-d3-w16x64x64-k5-conv-h0-drop35 | 129,770 |  |  |  |
| Measurement | completed | directed_ring | nas-d3-w16x64x64-k5-conv-h0-drop35 | 129,770 | 85.78% | 84.89% ± 1.82% | 87.87% |
| Topology sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | nas-d3-w16x64x64-k5-conv-h0-drop35 | 129,770 | 91.50% | 91.01% ± 0.00% | 91.47% |
| Aggregation sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | nas-d3-w16x64x64-k5-conv-h0-drop35 | 129,770 | 91.63% | 90.78% ± 0.00% | 91.43% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 82.02% | 76.77% | 81.14% | 76.09% | – | – | – |
| NAS | architecture nas-d3-w16x64x64-k5-conv-h0-drop35 (129770 params) | 85.78% | 82.53% | 84.89% | 81.77% | +3.76 | +3.76 | yes |
| Topology sweep | topology mesh | 91.50% | 91.50% | 91.01% | 91.01% | +5.72 | +9.48 | yes |
| Aggregation sweep | aggregation uniform | 91.63% | 91.63% | 90.78% | 90.78% | +0.13 | +9.61 | yes |

Agent decisions:

1. run_nas chosen by slm: Search for a better small CNN architecture on worker data to improve baseline accuracy from 0.82 towards 0.995 target.
1. optimize_topology chosen by slm: Improve accuracy on non-IID fashion_mnist data with 8 workers; current directed_ring topology may not be optimal.
1. optimize_aggregation chosen by slm: Workers' models may disagree on non-IID fashion_mnist data; need to find best aggregation rule (fedavg, uniform, metropolis, trimmed_mean) to maximize validation accuracy toward 0.995 target.
1. finish_workflow chosen by rule: No further step is available.

Model left on every worker: Measurement (worker1), global val 91.63%, test 90.78%, installed.

### Seed 42 (run `13ff3a0f-9846-4dc9-8f7e-049b6d5e88f8`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 75.21% | 75.05% ± 5.07% | 87.29% |
| NAS | completed |  | seed-baseline | 28,810 |  |  |  |
| Measurement | completed | directed_ring | seed-baseline | 28,810 | 76.06% | 75.97% ± 5.98% | 86.86% |
| Topology sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | seed-baseline | 28,810 | 86.82% | 86.03% ± 0.00% | 86.68% |
| Aggregation sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | seed-baseline | 28,810 | 87.18% | 87.21% ± 0.00% | 87.92% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 75.21% | 66.35% | 75.05% | 66.02% | – | – | – |
| NAS | architecture seed-baseline (28810 params) | 76.06% | 63.88% | 75.97% | 63.80% | +0.86 | +0.86 | yes |
| Topology sweep | topology mesh | 86.82% | 86.82% | 86.03% | 86.03% | +10.75 | +11.61 | yes |
| Aggregation sweep | aggregation trimmed_mean | 87.18% | 87.18% | 87.21% | 87.21% | +0.37 | +11.98 | yes |

Agent decisions:

1. run_nas chosen by slm: Baseline model accuracy (0.752) is far from target (0.995). Need to search for a better CNN architecture on worker data before optimizing other hyperparameters.
1. optimize_topology chosen by slm: Peers are learning slowly on non-IID fashion_mnist data; need to find the best topology structure before proceeding with aggregation and sync optimization.
1. optimize_aggregation chosen by slm: Workers' models may disagree on non-IID fashion_mnist data; need to find best aggregation rule (fedavg, uniform, metropolis, trimmed_mean) to maximize validation accuracy toward 0.995 target.
1. finish_workflow chosen by rule: No further step is available.

Model left on every worker: Measurement (worker1), global val 87.18%, test 87.21%, installed.
