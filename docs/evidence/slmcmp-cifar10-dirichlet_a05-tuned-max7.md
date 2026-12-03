# Agentic end-to-end supervisor runs: CIFAR10, 3 seeds

Generated 2026-12-03 07:14 UTC by `scripts/paper_campaign.py`.

Each seed is one independent run of the autonomous supervisor on the real
8-Jetson cluster. The on-device SLM (Qwen3.5 4B on the master Jetson) chooses
every improvement step from the allowed tools; fixed rules only start the
baseline, compress a model that met the target and stop the run. Accuracy is
the coordinator's global evaluation of every worker's model on the official
test split (mean over the 8 workers); decisions use the global validation split.

## Goal

| Setting | Value |
|---|---|
| dataset | cifar10 |
| target_accuracy | 0.995 |
| max_experiments | 7 |
| time_budget_minutes | 1080 |
| dataset_split | dirichlet_a05 |
| rounds | 20 |
| local_epochs | 5 |
| measure_each_step | True |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 69.78% ± 0.67 |
| Best model test accuracy | 84.12% ± 0.68 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 84.12% ± 0.68 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 69.12% | Measurement | mesh | 297,706 | 83.83% ± 0.00% | n/a | 3 / 1 / 0 | 2.50 h |
| 17 | completed | 69.51% | Measurement | mesh | 324,394 | 83.48% ± 0.00% | n/a | 3 / 1 / 0 | 4.49 h |
| 42 | completed | 70.70% | Measurement | mesh | 297,706 | 85.06% ± 0.00% | n/a | 3 / 1 / 0 | 3.42 h |

### Seed 2026 (run `4429ac75-3724-4544-b2a2-812b5c86096d`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 324,394 | 69.60% | 69.12% ± 3.69% | 75.12% |
| Topology sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | baseline | 324,394 | 83.42% | 82.25% ± 0.00% | 82.33% |
| NAS | completed |  | nas-d3-w32x64x128-k3-conv-h64-drop20-c2 | 297,706 |  |  |  |
| Measurement | completed | mesh | nas-d3-w32x64x128-k3-conv-h64-drop20-c2 | 297,706 | 84.38% | 83.83% ± 0.00% | 83.33% |
| Aggregation sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | nas-d3-w32x64x128-k3-conv-h64-drop20-c2 | 297,706 | 83.92% | 83.89% ± 0.00% | 83.39% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 69.60% | 60.28% | 69.12% | 60.36% | – | – | – |
| Topology sweep | topology mesh | 83.42% | 83.42% | 82.25% | 82.25% | +13.82 | +13.82 | yes |
| NAS | architecture nas-d3-w32x64x128-k3-conv-h64-drop20-c2 (297706 params) | 84.38% | 84.38% | 83.83% | 83.83% | +0.96 | +14.78 | yes |
| Aggregation sweep | aggregation fedavg | 83.92% | 83.92% | 83.89% | 83.89% | -0.46 | +14.32 | yes |

Agent decisions:

1. optimize_topology chosen by slm: With moderate label skew (α = 0.5) the workers learn slowly from their few ring peers; a better topology was the largest gain in earlier runs (about +6.1 points).
1. run_nas chosen by slm: NAS is the largest expected gain left at moderate label skew (α = 0.5) (about +3.4 points in earlier runs).
1. optimize_aggregation chosen by slm: This fair run measures every search step; the aggregation sweep is the most useful one left (about +0.2 points in earlier runs at moderate label skew (α = 0.5)).
1. finish_workflow chosen by rule: No further step is available.

Model left on every worker: Measurement (worker1), global val 84.38%, test 83.83%, installed.

### Seed 17 (run `d21c7965-11b2-46ac-af55-6bb5f7ef851d`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 324,394 | 69.93% | 69.51% ± 4.15% | 78.12% |
| Topology sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | baseline | 324,394 | 84.04% | 83.22% ± 0.00% | 85.29% |
| NAS | completed |  | seed-baseline | 324,394 |  |  |  |
| Measurement | completed | mesh | seed-baseline | 324,394 | 84.54% | 83.43% ± 0.00% | 85.19% |
| Aggregation sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | seed-baseline | 324,394 | 84.80% | 83.48% ± 0.00% | 85.46% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 69.93% | 61.72% | 69.51% | 61.87% | – | – | – |
| Topology sweep | topology mesh | 84.04% | 84.04% | 83.22% | 83.22% | +14.11 | +14.11 | yes |
| NAS | architecture seed-baseline (324394 params) | 84.54% | 84.54% | 83.43% | 83.43% | +0.50 | +14.61 | yes |
| Aggregation sweep | aggregation fedavg | 84.80% | 84.80% | 83.48% | 83.48% | +0.26 | +14.87 | yes |

Agent decisions:

1. optimize_topology chosen by slm: With moderate label skew (α = 0.5) the workers learn slowly from their few ring peers; a better topology was the largest gain in earlier runs (about +6.1 points).
1. run_nas chosen by slm: NAS is the largest expected gain left at moderate label skew (α = 0.5) (about +3.4 points in earlier runs).
1. optimize_aggregation chosen by slm: This fair run measures every search step; the aggregation sweep is the most useful one left (about +0.0 points in earlier runs at moderate label skew (α = 0.5)).
1. finish_workflow chosen by rule: No further step is available.

Model left on every worker: Measurement (worker1), global val 84.80%, test 83.48%, installed.

### Seed 42 (run `bd267195-2420-4755-a614-bb0310d111f1`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 324,394 | 71.20% | 70.70% ± 3.66% | 82.07% |
| Topology sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | baseline | 324,394 | 85.36% | 84.38% ± 0.00% | 83.86% |
| NAS | completed |  | nas-d3-w32x64x128-k3-conv-h64-drop0-c2 | 297,706 |  |  |  |
| Measurement | completed | mesh | nas-d3-w32x64x128-k3-conv-h64-drop0-c2 | 297,706 | 85.64% | 85.64% ± 0.00% | 84.14% |
| Aggregation sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | nas-d3-w32x64x128-k3-conv-h64-drop0-c2 | 297,706 | 85.70% | 85.06% ± 0.00% | 84.50% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 71.20% | 65.62% | 70.70% | 62.82% | – | – | – |
| Topology sweep | topology mesh | 85.36% | 85.36% | 84.38% | 84.38% | +14.16 | +14.16 | yes |
| NAS | architecture nas-d3-w32x64x128-k3-conv-h64-drop0-c2 (297706 params) | 85.64% | 85.64% | 85.64% | 85.64% | +0.28 | +14.44 | yes |
| Aggregation sweep | aggregation fedavg | 85.70% | 85.70% | 85.06% | 85.06% | +0.06 | +14.50 | yes |

Agent decisions:

1. optimize_topology chosen by slm: With moderate label skew (α = 0.5) the workers learn slowly from their few ring peers; a better topology was the largest gain in earlier runs (about +6.1 points).
1. run_nas chosen by slm: NAS is the largest expected gain left at moderate label skew (α = 0.5) (about +3.4 points in earlier runs).
1. optimize_aggregation chosen by slm: This fair run measures every search step; the aggregation sweep is the most useful one left (about +0.0 points in earlier runs at moderate label skew (α = 0.5)).
1. finish_workflow chosen by rule: No further step is available.

Model left on every worker: Measurement (worker1), global val 85.70%, test 85.06%, installed.
