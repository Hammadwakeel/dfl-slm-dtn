# Agentic end-to-end supervisor runs: FEMNIST, 3 seeds

Generated 2026-11-30 23:25 UTC by `scripts/paper_campaign.py`.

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
| max_experiments | 16 |
| time_budget_minutes | 720 |
| dataset_split | dirichlet_a05 |
| rounds | 15 |
| local_epochs | 5 |
| measure_each_step | True |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 69.26% ± 0.67 |
| Best model test accuracy | 82.70% ± 1.07 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 82.70% ± 1.07 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 68.51% | Measurement | mesh | 55,134 | 81.26% ± 0.00% | n/a | 6 / 1 / 0 | 1.88 h |
| 17 | completed | 70.15% | Measurement | mesh | 133,150 | 83.82% ± 0.00% | n/a | 6 / 1 / 0 | 1.60 h |
| 42 | completed | 69.14% | Measurement | mesh | 112,830 | 83.04% ± 0.00% | n/a | 6 / 1 / 0 | 1.83 h |

### Seed 2026 (run `3e9c6418-afbf-4813-8ae9-c6240d6a20de`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 68.89% | 68.51% ± 1.35% | 76.70% |
| Topology sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | baseline | 35,518 | 77.06% | 76.81% ± 0.00% | 76.92% |
| NAS | completed |  | nas-d3-w16x64x64-k3-conv-h64-drop0 | 55,134 |  |  |  |
| Measurement | completed | mesh | nas-d3-w16x64x64-k3-conv-h64-drop0 | 55,134 | 81.73% | 80.82% ± 0.00% | 81.43% |
| Aggregation sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | nas-d3-w16x64x64-k3-conv-h64-drop0 | 55,134 | 81.45% | 81.47% ± 0.00% | 80.92% |
| Synchronization sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | nas-d3-w16x64x64-k3-conv-h64-drop0 | 55,134 | 82.05% | 81.26% ± 0.00% | 81.18% |
| HPO | completed |  | hpo-adam-lr1e-3-bs32 | 55,134 |  |  |  |
| Measurement | completed | mesh | hpo-adam-lr1e-3-bs32 | 55,134 | 81.80% | 80.75% ± 0.00% | 80.86% |
| APG learned topology | completed | learned | hpo-adam-lr1e-3-bs32 | 55,134 | 79.86% | 79.20% ± 0.77% | 82.34% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 68.89% | 67.03% | 68.51% | 66.83% | – | – | – |
| Topology sweep | topology mesh | 77.06% | 77.06% | 76.81% | 76.81% | +8.17 | +8.17 | yes |
| NAS | architecture nas-d3-w16x64x64-k3-conv-h64-drop0 (55134 params) | 81.73% | 81.73% | 80.82% | 80.82% | +4.67 | +12.84 | yes |
| Aggregation sweep | aggregation trimmed_mean | 81.45% | 81.45% | 81.47% | 81.47% | -0.28 | +12.56 | yes |
| Synchronization sweep | sync semi_sync | 82.05% | 82.05% | 81.26% | 81.26% | +0.60 | +13.16 | yes |
| HPO | lr 0.001, batch 32 | 81.80% | 81.80% | 80.75% | 80.75% | -0.25 | +12.91 | yes |
| APG learned topology | learned (APG) topology | 79.86% | 78.60% | 79.20% | 77.66% | -1.94 | +10.97 | – |

Agent decisions:

1. optimize_topology chosen by slm: With moderate label skew (α = 0.5) the workers learn slowly from their few ring peers; a better topology was the largest gain in earlier runs (about +6.1 points).
1. run_nas chosen by slm: NAS is the largest expected gain left at moderate label skew (α = 0.5) (about +3.4 points in earlier runs).
1. optimize_aggregation chosen by slm: This fair run measures every search step; the aggregation sweep is the most useful one left (about +0.0 points in earlier runs at moderate label skew (α = 0.5)).
1. optimize_sync chosen by slm: This fair run measures every search step; the sync sweep is the most useful one left (about +0.0 points in earlier runs at moderate label skew (α = 0.5)).
1. run_hpo chosen by slm: This fair run measures every search step; HPO is the most useful one left (about -0.3 points in earlier runs at moderate label skew (α = 0.5)).
1. learn_topology chosen by slm: This fair run measures every search step; the learned topology (APG) is the most useful one left (about +2.3 points in earlier runs at moderate label skew (α = 0.5)).
1. finish_workflow chosen by rule: No further step is available.

Model left on every worker: Measurement (worker1), global val 82.05%, test 81.26%, installed.

### Seed 17 (run `33b4de81-4b98-4f21-842c-5b0231730e76`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 70.44% | 70.15% ± 2.90% | 75.74% |
| Topology sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | baseline | 35,518 | 80.35% | 79.83% ± 0.00% | 79.07% |
| NAS | completed |  | nas-d3-w16x64x64-k5-conv-h0-drop35 | 133,150 |  |  |  |
| Measurement | completed | mesh | nas-d3-w16x64x64-k5-conv-h0-drop35 | 133,150 | 82.85% | 83.14% ± 0.00% | 82.26% |
| Aggregation sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | nas-d3-w16x64x64-k5-conv-h0-drop35 | 133,150 | 83.21% | 83.50% ± 0.00% | 83.50% |
| Synchronization sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | nas-d3-w16x64x64-k5-conv-h0-drop35 | 133,150 | 83.16% | 83.30% ± 0.00% | 83.11% |
| HPO | completed |  | hpo-adam-lr1e-3-bs64 | 133,150 |  |  |  |
| Measurement | completed | mesh | hpo-adam-lr1e-3-bs64 | 133,150 | 83.45% | 83.82% ± 0.00% | 83.15% |
| APG learned topology | completed | learned | hpo-adam-lr1e-3-bs64 | 133,150 | 80.28% | 80.30% ± 1.88% | 83.59% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 70.44% | 66.41% | 70.15% | 65.89% | – | – | – |
| Topology sweep | topology mesh | 80.35% | 80.35% | 79.83% | 79.83% | +9.91 | +9.91 | yes |
| NAS | architecture nas-d3-w16x64x64-k5-conv-h0-drop35 (133150 params) | 82.85% | 82.85% | 83.14% | 83.14% | +2.50 | +12.41 | yes |
| Aggregation sweep | aggregation metropolis | 83.21% | 83.21% | 83.50% | 83.50% | +0.37 | +12.77 | yes |
| Synchronization sweep | sync semi_sync | 83.16% | 83.16% | 83.30% | 83.30% | -0.05 | +12.72 | yes |
| HPO | lr 0.001, batch 64 | 83.45% | 83.45% | 83.82% | 83.82% | +0.28 | +13.01 | yes |
| APG learned topology | learned (APG) topology | 80.28% | 76.58% | 80.30% | 76.60% | -3.17 | +9.84 | – |

Agent decisions:

1. optimize_topology chosen by slm: With moderate label skew (α = 0.5) the workers learn slowly from their few ring peers; a better topology was the largest gain in earlier runs (about +6.1 points).
1. run_nas chosen by slm: NAS is the largest expected gain left at moderate label skew (α = 0.5) (about +3.4 points in earlier runs).
1. optimize_aggregation chosen by slm: This fair run measures every search step; the aggregation sweep is the most useful one left (about +0.0 points in earlier runs at moderate label skew (α = 0.5)).
1. optimize_sync chosen by slm: This fair run measures every search step; the sync sweep is the most useful one left (about -0.3 points in earlier runs at moderate label skew (α = 0.5)).
1. run_hpo chosen by slm: This fair run measures every search step; HPO is the most useful one left (about -0.3 points in earlier runs at moderate label skew (α = 0.5)).
1. learn_topology chosen by slm: This fair run measures every search step; the learned topology (APG) is the most useful one left (about +2.3 points in earlier runs at moderate label skew (α = 0.5)).
1. finish_workflow chosen by rule: No further step is available.

Model left on every worker: Measurement (worker1), global val 83.45%, test 83.82%, installed.

### Seed 42 (run `e21ab6f5-29ca-4aec-a4b2-1324976078af`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 69.54% | 69.14% ± 3.68% | 78.74% |
| Topology sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | baseline | 35,518 | 80.65% | 80.52% ± 0.00% | 79.97% |
| NAS | completed |  | nas-d2-w64x64-k5-conv-h64-drop35 | 112,830 |  |  |  |
| Measurement | completed | mesh | nas-d2-w64x64-k5-conv-h64-drop35 | 112,830 | 83.01% | 83.12% ± 0.00% | 82.96% |
| Aggregation sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | nas-d2-w64x64-k5-conv-h64-drop35 | 112,830 | 83.48% | 83.46% ± 0.00% | 83.37% |
| Synchronization sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | nas-d2-w64x64-k5-conv-h64-drop35 | 112,830 | 83.41% | 83.39% ± 0.00% | 83.18% |
| HPO | completed |  | hpo-adam-lr3e-3-bs64 | 112,830 |  |  |  |
| Measurement | completed | mesh | hpo-adam-lr3e-3-bs64 | 112,830 | 84.01% | 83.04% ± 0.00% | 83.47% |
| APG learned topology | completed | learned | hpo-adam-lr3e-3-bs64 | 112,830 | 79.99% | 79.54% ± 1.62% | 80.90% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 69.54% | 60.98% | 69.14% | 60.94% | – | – | – |
| Topology sweep | topology mesh | 80.65% | 80.65% | 80.52% | 80.52% | +11.11 | +11.11 | yes |
| NAS | architecture nas-d2-w64x64-k5-conv-h64-drop35 (112830 params) | 83.01% | 83.01% | 83.12% | 83.12% | +2.37 | +13.47 | yes |
| Aggregation sweep | aggregation trimmed_mean | 83.48% | 83.48% | 83.46% | 83.46% | +0.47 | +13.94 | yes |
| Synchronization sweep | sync semi_sync | 83.41% | 83.41% | 83.39% | 83.39% | -0.07 | +13.87 | yes |
| HPO | lr 0.003, batch 64 | 84.01% | 84.01% | 83.04% | 83.04% | +0.60 | +14.47 | yes |
| APG learned topology | learned (APG) topology | 79.99% | 76.51% | 79.54% | 76.23% | -4.03 | +10.45 | – |

Agent decisions:

1. optimize_topology chosen by slm: With moderate label skew (α = 0.5) the workers learn slowly from their few ring peers; a better topology was the largest gain in earlier runs (about +6.1 points).
1. run_nas chosen by slm: NAS is the largest expected gain left at moderate label skew (α = 0.5) (about +3.4 points in earlier runs).
1. optimize_aggregation chosen by slm: This fair run measures every search step; the aggregation sweep is the most useful one left (about +0.0 points in earlier runs at moderate label skew (α = 0.5)).
1. optimize_sync chosen by slm: This fair run measures every search step; the sync sweep is the most useful one left (about +0.0 points in earlier runs at moderate label skew (α = 0.5)).
1. run_hpo chosen by slm: This fair run measures every search step; HPO is the most useful one left (about +0.3 points in earlier runs at moderate label skew (α = 0.5)).
1. learn_topology chosen by slm: This fair run measures every search step; the learned topology (APG) is the most useful one left (about +2.3 points in earlier runs at moderate label skew (α = 0.5)).
1. finish_workflow chosen by rule: No further step is available.

Model left on every worker: Measurement (worker1), global val 84.01%, test 83.04%, installed.
