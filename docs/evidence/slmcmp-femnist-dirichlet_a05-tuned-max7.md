# Agentic end-to-end supervisor runs: FEMNIST, 3 seeds

Generated 2026-12-02 11:22 UTC by `scripts/paper_campaign.py`.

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

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 69.82% ± 0.48 |
| Best model test accuracy | 82.44% ± 1.17 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 82.44% ± 1.17 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 69.16% | Measurement | mesh | 55,134 | 80.79% ± 0.00% | n/a | 3 / 1 / 0 | 1.21 h |
| 17 | completed | 70.29% | Measurement | mesh | 133,150 | 83.25% ± 0.00% | n/a | 3 / 1 / 0 | 1.55 h |
| 42 | completed | 70.00% | Measurement | mesh | 112,830 | 83.29% ± 0.00% | n/a | 3 / 1 / 0 | 1.57 h |

### Seed 2026 (run `0b15f834-ca24-4429-9ff8-0623ac89b6fd`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 69.57% | 69.16% ± 1.43% | 77.46% |
| Topology sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | baseline | 35,518 | 79.21% | 78.51% ± 0.00% | 79.00% |
| NAS | completed |  | nas-d3-w16x64x64-k3-conv-h64-drop0 | 55,134 |  |  |  |
| Measurement | completed | mesh | nas-d3-w16x64x64-k3-conv-h64-drop0 | 55,134 | 82.01% | 80.79% ± 0.00% | 80.99% |
| Aggregation sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | nas-d3-w16x64x64-k3-conv-h64-drop0 | 55,134 | 81.68% | 81.46% ± 0.00% | 81.40% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 69.57% | 66.68% | 69.16% | 66.04% | – | – | – |
| Topology sweep | topology mesh | 79.21% | 79.21% | 78.51% | 78.51% | +9.65 | +9.65 | yes |
| NAS | architecture nas-d3-w16x64x64-k3-conv-h64-drop0 (55134 params) | 82.01% | 82.01% | 80.79% | 80.79% | +2.80 | +12.45 | yes |
| Aggregation sweep | aggregation trimmed_mean | 81.68% | 81.68% | 81.46% | 81.46% | -0.33 | +12.11 | yes |

Agent decisions:

1. optimize_topology chosen by slm: With moderate label skew (α = 0.5) the workers learn slowly from their few ring peers; a better topology was the largest gain in earlier runs (about +6.1 points).
1. run_nas chosen by slm: NAS is the largest expected gain left at moderate label skew (α = 0.5) (about +3.4 points in earlier runs).
1. optimize_aggregation chosen by slm: This fair run measures every search step; the aggregation sweep is the most useful one left (about +0.0 points in earlier runs at moderate label skew (α = 0.5)).
1. finish_workflow chosen by rule: No further step is available.

Model left on every worker: Measurement (worker1), global val 82.01%, test 80.79%, installed.

### Seed 17 (run `435f70a6-36b4-4cb4-b05a-478465c0a1d7`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 69.96% | 70.29% ± 1.76% | 74.59% |
| Topology sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | baseline | 35,518 | 79.95% | 79.27% ± 0.00% | 78.82% |
| NAS | completed |  | nas-d3-w16x64x64-k5-conv-h0-drop0 | 133,150 |  |  |  |
| Measurement | completed | mesh | nas-d3-w16x64x64-k5-conv-h0-drop0 | 133,150 | 83.20% | 83.38% ± 0.00% | 82.78% |
| Aggregation sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | nas-d3-w16x64x64-k5-conv-h0-drop0 | 133,150 | 83.81% | 83.25% ± 0.00% | 83.04% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 69.96% | 67.41% | 70.29% | 67.99% | – | – | – |
| Topology sweep | topology mesh | 79.95% | 79.95% | 79.27% | 79.27% | +9.98 | +9.98 | yes |
| NAS | architecture nas-d3-w16x64x64-k5-conv-h0-drop0 (133150 params) | 83.20% | 83.20% | 83.38% | 83.38% | +3.25 | +13.23 | yes |
| Aggregation sweep | aggregation trimmed_mean | 83.81% | 83.81% | 83.25% | 83.25% | +0.62 | +13.85 | yes |

Agent decisions:

1. optimize_topology chosen by slm: With moderate label skew (α = 0.5) the workers learn slowly from their few ring peers; a better topology was the largest gain in earlier runs (about +6.1 points).
1. run_nas chosen by slm: NAS is the largest expected gain left at moderate label skew (α = 0.5) (about +3.4 points in earlier runs).
1. optimize_aggregation chosen by slm: This fair run measures every search step; the aggregation sweep is the most useful one left (about +0.0 points in earlier runs at moderate label skew (α = 0.5)).
1. finish_workflow chosen by rule: No further step is available.

Model left on every worker: Measurement (worker1), global val 83.81%, test 83.25%, installed.

### Seed 42 (run `acdbd0a0-1773-4f0f-aa5b-94741075f7f5`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 70.08% | 70.00% ± 4.32% | 79.12% |
| Topology sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | baseline | 35,518 | 81.55% | 81.88% ± 0.00% | 80.97% |
| NAS | completed |  | nas-d2-w64x64-k5-conv-h64-drop35 | 112,830 |  |  |  |
| Measurement | completed | mesh | nas-d2-w64x64-k5-conv-h64-drop35 | 112,830 | 82.40% | 82.69% ± 0.00% | 82.90% |
| Aggregation sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | nas-d2-w64x64-k5-conv-h64-drop35 | 112,830 | 83.35% | 83.29% ± 0.00% | 83.09% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 70.08% | 59.88% | 70.00% | 60.11% | – | – | – |
| Topology sweep | topology mesh | 81.55% | 81.55% | 81.88% | 81.88% | +11.47 | +11.47 | yes |
| NAS | architecture nas-d2-w64x64-k5-conv-h64-drop35 (112830 params) | 82.40% | 82.40% | 82.69% | 82.69% | +0.85 | +12.32 | yes |
| Aggregation sweep | aggregation trimmed_mean | 83.35% | 83.35% | 83.29% | 83.29% | +0.95 | +13.27 | yes |

Agent decisions:

1. optimize_topology chosen by slm: With moderate label skew (α = 0.5) the workers learn slowly from their few ring peers; a better topology was the largest gain in earlier runs (about +6.1 points).
1. run_nas chosen by slm: NAS is the largest expected gain left at moderate label skew (α = 0.5) (about +3.4 points in earlier runs).
1. optimize_aggregation chosen by slm: This fair run measures every search step; the aggregation sweep is the most useful one left (about +0.0 points in earlier runs at moderate label skew (α = 0.5)).
1. finish_workflow chosen by rule: No further step is available.

Model left on every worker: Measurement (worker1), global val 83.35%, test 83.29%, installed.
