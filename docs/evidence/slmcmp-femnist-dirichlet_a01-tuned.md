# Agentic end-to-end supervisor runs: FEMNIST, 3 seeds

Generated 2026-12-04 12:23 UTC by `scripts/paper_campaign.py`.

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
| dataset_split | dirichlet_a01 |
| rounds | 15 |
| local_epochs | 5 |
| measure_each_step | True |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 37.40% ± 3.66 |
| Best model test accuracy | 67.74% ± 6.87 |
| Pruned model test accuracy | 59.23% |
| Model installed on the workers at the end (test) | 69.47% ± 4.87 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 40.99% | Pruning + fine-tune | learned | 36,387 | 59.23% ± 2.83% | 59.23% (36,387) | 7 / 1 / 0 | 2.19 h |
| 17 | completed | 32.37% | Measurement | mesh | 133,150 | 76.06% ± 0.00% | n/a | 6 / 1 / 0 | 2.08 h |
| 42 | completed | 38.85% | Measurement | mesh | 35,518 | 67.92% ± 0.00% | n/a | 6 / 1 / 0 | 2.14 h |

### Seed 2026 (run `a4c1997e-1e14-48a5-b0a3-6445158029bc`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 40.91% | 40.99% ± 1.99% | 58.28% |
| Topology sweep | completed | star |  |  |  |  |  |
| Measurement | completed | star | baseline | 35,518 | 44.22% | 44.38% ± 2.29% | 42.20% |
| NAS | completed |  | nas-d3-w16x32x64-k5-conv-h64-drop0 | 73,150 |  |  |  |
| Measurement | completed | star | nas-d3-w16x32x64-k5-conv-h64-drop0 | 73,150 | 45.72% | 45.58% ± 4.94% | 43.42% |
| Aggregation sweep | completed | star |  |  |  |  |  |
| Measurement | completed | star | nas-d3-w16x32x64-k5-conv-h64-drop0 | 73,150 | 43.78% | 43.81% ± 6.20% | 45.19% |
| Synchronization sweep | completed | star |  |  |  |  |  |
| Measurement | completed | star | nas-d3-w16x32x64-k5-conv-h64-drop0 | 73,150 | 37.91% | 37.79% ± 6.86% | 91.08% |
| HPO | completed |  | hpo-adam-lr1e-3-bs32 | 73,150 |  |  |  |
| Measurement | completed | star | hpo-adam-lr1e-3-bs32 | 73,150 | 46.02% | 46.09% ± 4.52% | 44.29% |
| APG learned topology | completed | learned | hpo-adam-lr1e-3-bs32 | 73,150 | 59.61% | 59.49% ± 4.76% | 72.08% |
| Pruning + fine-tune | completed | learned | hpo-adam-lr1e-3-bs32-pruned30 | 36,387 | 59.64% | 59.23% ± 2.83% | 69.13% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 40.91% | 38.06% | 40.99% | 38.65% | – | – | – |
| Topology sweep | topology star | 44.22% | 42.27% | 44.38% | 42.20% | +3.31 | +3.31 | yes |
| NAS | architecture nas-d3-w16x32x64-k5-conv-h64-drop0 (73150 params) | 45.72% | 41.76% | 45.58% | 41.95% | +1.50 | +4.81 | yes |
| Aggregation sweep | aggregation fedavg | 43.78% | 37.41% | 43.81% | 37.55% | -1.93 | +2.88 | no (reverted) |
| Synchronization sweep | sync async | 37.91% | 27.64% | 37.79% | 27.40% | -5.87 | -3.00 | no (reverted) |
| HPO | lr 0.001, batch 32 | 46.02% | 42.76% | 46.09% | 42.86% | +8.11 | +5.11 | yes |
| APG learned topology | learned (APG) topology | 59.61% | 53.21% | 59.49% | 53.78% | +13.60 | +18.71 | – |
| Pruning + fine-tune | 30% channels pruned (36387 params) | 59.64% | 54.36% | 59.23% | 54.43% | +0.03 | +18.73 | – |

Agent decisions:

1. optimize_topology chosen by slm: With strong label skew (α = 0.1) the workers learn slowly from their few ring peers; a better topology was the largest gain in earlier runs (about +24.5 points).
1. run_nas chosen by slm: NAS is the largest expected gain left at strong label skew (α = 0.1) (about +6.0 points in earlier runs).
1. optimize_aggregation chosen by slm: This fair run measures every search step; the aggregation sweep is the most useful one left (about +0.7 points in earlier runs at strong label skew (α = 0.1)).
1. optimize_sync chosen by slm: This fair run measures every search step; the sync sweep is the most useful one left (about +0.0 points in earlier runs at strong label skew (α = 0.1)).
1. run_hpo chosen by slm: This fair run measures every search step; HPO is the most useful one left (about +0.7 points in earlier runs at strong label skew (α = 0.1)).
1. learn_topology chosen by slm: With strong label skew (α = 0.1) the workers learn slowly from their few ring peers; a better topology was +3.8 points in earlier runs, and each search step is measured so the learned one is used here.
1. prune_model chosen by slm: With strong label skew (α = 0.1) the model (59.6%) is already good enough to be compressed for the Jetsons; this is the largest expected gain left (about +3.8 points in earlier runs).
1. finish_workflow chosen by rule: No further step is available.

Pruning attempts: 30% → 59.64% (kept).

Model left on every worker: Pruning + fine-tune (worker2), global val 65.16%, test 64.44%, installed.

### Seed 17 (run `cdcff88e-0344-454f-b3cf-0531ac5e8ff0`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 32.77% | 32.37% ± 5.07% | 32.70% |
| Topology sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | baseline | 35,518 | 61.08% | 60.57% ± 0.00% | 56.08% |
| NAS | completed |  | nas-d3-w16x64x64-k5-conv-h0-drop35 | 133,150 |  |  |  |
| Measurement | completed | mesh | nas-d3-w16x64x64-k5-conv-h0-drop35 | 133,150 | 74.08% | 73.85% ± 0.00% | 70.17% |
| Aggregation sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | nas-d3-w16x64x64-k5-conv-h0-drop35 | 133,150 | 75.08% | 74.64% ± 0.00% | 74.10% |
| Synchronization sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | nas-d3-w16x64x64-k5-conv-h0-drop35 | 133,150 | 74.25% | 72.96% ± 0.00% | 73.32% |
| HPO | completed |  | hpo-adam-lr1e-3-bs64 | 133,150 |  |  |  |
| Measurement | completed | mesh | hpo-adam-lr1e-3-bs64 | 133,150 | 76.81% | 76.06% ± 0.00% | 75.19% |
| APG learned topology | completed | learned | hpo-adam-lr1e-3-bs64 | 133,150 | 59.47% | 59.46% ± 3.67% | 74.81% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 32.77% | 28.30% | 32.37% | 27.74% | – | – | – |
| Topology sweep | topology mesh | 61.08% | 61.08% | 60.57% | 60.57% | +28.31 | +28.31 | yes |
| NAS | architecture nas-d3-w16x64x64-k5-conv-h0-drop35 (133150 params) | 74.08% | 74.08% | 73.85% | 73.85% | +13.00 | +41.31 | yes |
| Aggregation sweep | aggregation metropolis | 75.08% | 75.08% | 74.64% | 74.64% | +1.00 | +42.31 | yes |
| Synchronization sweep | sync sync | 74.25% | 74.25% | 72.96% | 72.96% | -0.83 | +41.48 | no (reverted) |
| HPO | lr 0.001, batch 64 | 76.81% | 76.81% | 76.06% | 76.06% | +2.57 | +44.05 | yes |
| APG learned topology | learned (APG) topology | 59.47% | 54.51% | 59.46% | 54.15% | -17.34 | +26.70 | – |

Agent decisions:

1. optimize_topology chosen by slm: With strong label skew (α = 0.1) the workers learn slowly from their few ring peers; a better topology was the largest gain in earlier runs (about +24.5 points).
1. run_nas chosen by slm: NAS is the largest expected gain left at strong label skew (α = 0.1) (about +6.0 points in earlier runs).
1. optimize_aggregation chosen by slm: This fair run measures every search step; the aggregation sweep is the most useful one left (about +0.7 points in earlier runs at strong label skew (α = 0.1)).
1. optimize_sync chosen by slm: This fair run measures every search step; the sync sweep is the most useful one left (about +0.0 points in earlier runs at strong label skew (α = 0.1)).
1. run_hpo chosen by slm: This fair run measures every search step; HPO is the most useful one left (about -1.2 points in earlier runs at strong label skew (α = 0.1)).
1. learn_topology chosen by slm: This fair run measures every search step; the learned topology (APG) is the most useful one left (about -12.6 points in earlier runs at strong label skew (α = 0.1)).
1. finish_workflow chosen by rule: No further step is available.

Model left on every worker: Measurement (worker1), global val 76.81%, test 76.06%, installed.

### Seed 42 (run `c613599e-dad5-4f91-a2dc-f1fb591f2c2f`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 39.11% | 38.85% ± 4.47% | 54.54% |
| Topology sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | baseline | 35,518 | 66.61% | 66.38% ± 0.00% | 61.21% |
| NAS | completed |  | nas-d2-w64x64-k5-conv-h64-drop35 | 112,830 |  |  |  |
| Measurement | completed | mesh | nas-d2-w64x64-k5-conv-h64-drop35 | 112,830 | 64.41% | 64.70% ± 0.00% | 60.23% |
| Aggregation sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | baseline | 35,518 | 66.28% | 66.80% ± 0.00% | 64.07% |
| Synchronization sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | baseline | 35,518 | 66.41% | 66.68% ± 0.00% | 64.38% |
| HPO | completed |  | hpo-adam-lr3e-3-bs64 | 35,518 |  |  |  |
| Measurement | completed | mesh | hpo-adam-lr3e-3-bs64 | 35,518 | 67.16% | 67.92% ± 0.00% | 64.40% |
| APG learned topology | completed | learned | hpo-adam-lr3e-3-bs64 | 35,518 | 55.40% | 54.99% ± 5.36% | 60.55% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 39.11% | 32.06% | 38.85% | 31.73% | – | – | – |
| Topology sweep | topology mesh | 66.61% | 66.61% | 66.38% | 66.38% | +27.50 | +27.50 | yes |
| NAS | architecture nas-d2-w64x64-k5-conv-h64-drop35 (112830 params) | 64.41% | 64.41% | 64.70% | 64.70% | -2.20 | +25.30 | no (reverted) |
| Aggregation sweep | aggregation uniform | 66.28% | 66.28% | 66.80% | 66.80% | +1.87 | +27.16 | yes |
| Synchronization sweep | sync sync | 66.41% | 66.41% | 66.68% | 66.68% | +0.13 | +27.30 | yes |
| HPO | lr 0.003, batch 64 | 67.16% | 67.16% | 67.92% | 67.92% | +0.75 | +28.05 | yes |
| APG learned topology | learned (APG) topology | 55.40% | 45.11% | 54.99% | 44.26% | -11.76 | +16.28 | – |

Agent decisions:

1. optimize_topology chosen by slm: With strong label skew (α = 0.1) the workers learn slowly from their few ring peers; a better topology was the largest gain in earlier runs (about +24.5 points).
1. run_nas chosen by slm: NAS is the largest expected gain left at strong label skew (α = 0.1) (about +6.0 points in earlier runs).
1. optimize_aggregation chosen by slm: This fair run measures every search step; the aggregation sweep is the most useful one left (about +0.7 points in earlier runs at strong label skew (α = 0.1)).
1. optimize_sync chosen by slm: This fair run measures every search step; the sync sweep is the most useful one left (about +0.0 points in earlier runs at strong label skew (α = 0.1)).
1. run_hpo chosen by slm: HPO is the largest expected gain left at strong label skew (α = 0.1) (about +6.0 points in earlier runs).
1. learn_topology chosen by slm: This fair run measures every search step; the learned topology (APG) is the most useful one left (about +2.3 points in earlier runs at strong label skew (α = 0.1)).
1. finish_workflow chosen by rule: No further step is available.

Model left on every worker: Measurement (worker1), global val 67.16%, test 67.92%, installed.
