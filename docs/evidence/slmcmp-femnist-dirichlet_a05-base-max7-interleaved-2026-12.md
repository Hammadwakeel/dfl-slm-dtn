# Agentic end-to-end supervisor runs: FEMNIST, 3 seeds

Generated 2026-12-09 06:07 UTC by `scripts/paper_campaign.py`.

Each seed is one independent run of the autonomous supervisor on the real
8-Jetson cluster. The on-device SLM (Qwen3.5 4B on the master Jetson) chooses
every improvement step from the allowed tools; fixed rules only start the
baseline, compress a model that met the target and stop the run. Accuracy is
the coordinator's global evaluation of every worker's model on the official
test split (mean over the 8 workers); decisions use the global validation split.

## Goal

| Setting | Value |
|---|---|
| dataset | femnist |
| target_accuracy | 0.995 |
| max_experiments | 7 |
| time_budget_minutes | 720 |
| dataset_split | dirichlet_a05 |
| rounds | 15 |
| local_epochs | 5 |
| measure_each_step | True |
| decision_policy | slm |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 68.84% ± 1.61 |
| Best model test accuracy | 82.71% ± 0.67 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 82.71% ± 0.67 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 66.62% | Measurement | mesh | 73,150 | 81.83% ± 0.00% | n/a | 3 / 1 / 0 | 1.22 h |
| 17 | completed | 70.35% | Measurement | mesh | 133,150 | 83.46% ± 0.00% | n/a | 3 / 1 / 0 | 1.05 h |
| 42 | completed | 69.56% | Measurement | mesh | 112,830 | 82.85% ± 0.00% | n/a | 3 / 1 / 0 | 1.27 h |

### Seed 2026 (run `c3f3aa4f-7a9e-4f84-be51-381be55394d1`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 67.06% | 66.62% ± 3.14% | 75.18% |
| NAS | completed |  | nas-d3-w16x32x64-k5-conv-h64-drop0 | 73,150 |  |  |  |
| Measurement | completed | directed_ring | nas-d3-w16x32x64-k5-conv-h64-drop0 | 73,150 | 72.24% | 71.65% ± 1.24% | 79.34% |
| Topology sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | nas-d3-w16x32x64-k5-conv-h64-drop0 | 73,150 | 82.26% | 80.97% ± 0.00% | 81.23% |
| Aggregation sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | nas-d3-w16x32x64-k5-conv-h64-drop0 | 73,150 | 82.45% | 81.83% ± 0.00% | 81.56% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 67.06% | 59.04% | 66.62% | 59.14% | – | – | – |
| NAS | architecture nas-d3-w16x32x64-k5-conv-h64-drop0 (73150 params) | 72.24% | 69.95% | 71.65% | 69.60% | +5.18 | +5.18 | yes |
| Topology sweep | topology mesh | 82.26% | 82.26% | 80.97% | 80.97% | +10.02 | +15.20 | yes |
| Aggregation sweep | aggregation trimmed_mean | 82.45% | 82.45% | 81.83% | 81.83% | +0.18 | +15.39 | yes |

Agent decisions:

1. run_nas chosen by slm: Baseline model achieved only 0.67 accuracy; search for a better small CNN architecture on worker data to improve performance before optimizing other hyperparameters.
1. optimize_topology chosen by slm: Improve accuracy on non-IID femnist data by finding optimal peer-to-peer topology after NAS found a baseline architecture.
1. optimize_aggregation chosen by slm: Workers' models may disagree on non-IID femnist data; need to find best aggregation rule (fedavg, uniform, metropolis, trimmed_mean) to maximize validation accuracy before final training.
1. finish_workflow chosen by rule: No further step is available.

Model left on every worker: Measurement (worker1), global val 82.45%, test 81.83%, installed.

### Seed 17 (run `cf9c8a8c-2095-4064-b4fd-c2f0ad6d8e05`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 70.59% | 70.35% ± 1.69% | 75.78% |
| NAS | completed |  | nas-d3-w16x64x64-k5-conv-h0-drop35 | 133,150 |  |  |  |
| Measurement | completed | directed_ring | nas-d3-w16x64x64-k5-conv-h0-drop35 | 133,150 | 75.98% | 76.01% ± 1.58% | 80.10% |
| Topology sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | nas-d3-w16x64x64-k5-conv-h0-drop35 | 133,150 | 83.18% | 83.07% ± 0.00% | 82.48% |
| Aggregation sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | nas-d3-w16x64x64-k5-conv-h0-drop35 | 133,150 | 83.56% | 83.46% ± 0.00% | 83.42% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 70.59% | 68.53% | 70.35% | 68.22% | – | – | – |
| NAS | architecture nas-d3-w16x64x64-k5-conv-h0-drop35 (133150 params) | 75.98% | 72.51% | 76.01% | 73.32% | +5.39 | +5.39 | yes |
| Topology sweep | topology mesh | 83.18% | 83.18% | 83.07% | 83.07% | +7.20 | +12.59 | yes |
| Aggregation sweep | aggregation uniform | 83.56% | 83.56% | 83.46% | 83.46% | +0.38 | +12.98 | yes |

Agent decisions:

1. run_nas chosen by slm: Baseline model is too small (0.706 accuracy), need to search for a better architecture on worker data before optimizing other hyperparameters.
1. optimize_topology chosen by slm: Current directed_ring topology yields 0.759 accuracy on non-IID femnist data; need to explore other topologies to reach 0.995 target within remaining budget.
1. optimize_aggregation chosen by slm: Workers' models disagree on non-IID femnist data; need to find best aggregation rule (fedavg, uniform, metropolis, trimmed_mean) to maximize validation accuracy toward 0.995 target.
1. finish_workflow chosen by rule: No further step is available.

Model left on every worker: Measurement (worker1), global val 83.56%, test 83.46%, installed.

### Seed 42 (run `4c68f6fd-c94f-4b5e-bfba-c2ef1bef210d`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 69.96% | 69.56% ± 3.62% | 78.62% |
| NAS | completed |  | nas-d2-w64x64-k5-conv-h64-drop35 | 112,830 |  |  |  |
| Measurement | completed | directed_ring | nas-d2-w64x64-k5-conv-h64-drop35 | 112,830 | 73.45% | 73.38% ± 3.72% | 81.96% |
| Topology sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | nas-d2-w64x64-k5-conv-h64-drop35 | 112,830 | 83.10% | 83.23% ± 0.00% | 82.82% |
| Aggregation sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | nas-d2-w64x64-k5-conv-h64-drop35 | 112,830 | 83.28% | 82.85% ± 0.00% | 83.48% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 69.96% | 63.39% | 69.56% | 63.26% | – | – | – |
| NAS | architecture nas-d2-w64x64-k5-conv-h64-drop35 (112830 params) | 73.45% | 65.88% | 73.38% | 65.91% | +3.49 | +3.49 | yes |
| Topology sweep | topology mesh | 83.10% | 83.10% | 83.23% | 83.23% | +9.65 | +13.14 | yes |
| Aggregation sweep | aggregation trimmed_mean | 83.28% | 83.28% | 82.85% | 82.85% | +0.18 | +13.32 | yes |

Agent decisions:

1. run_nas chosen by slm: Search a better small CNN on every worker's own data and validation split to improve baseline accuracy from 0.699575 toward target 0.995.
1. optimize_topology chosen by slm: Improve accuracy on non-IID femnist data by finding the best peer-to-peer topology structure.
1. optimize_aggregation chosen by slm: Workers' models may disagree on non-IID femnist data; need to find best aggregation rule (fedavg, uniform, metropolis, trimmed_mean) to maximize validation accuracy toward 0.995 target.
1. finish_workflow chosen by rule: No further step is available.

Model left on every worker: Measurement (worker1), global val 83.28%, test 82.85%, installed.
