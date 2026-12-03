# Agentic end-to-end supervisor runs: FASHION_MNIST, 3 seeds

Generated 2026-12-03 22:41 UTC by `scripts/paper_campaign.py`.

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
| max_experiments | 16 |
| time_budget_minutes | 480 |
| dataset_split | dirichlet_a01 |
| rounds | 10 |
| local_epochs | 5 |
| measure_each_step | True |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 42.36% ± 1.80 |
| Best model test accuracy | 76.22% ± 4.80 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 76.22% ± 4.80 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 40.78% | Measurement | mesh | 51,754 | 75.64% ± 0.00% | n/a | 6 / 1 / 0 | 1.74 h |
| 17 | completed | 41.42% | Measurement | mesh | 129,770 | 82.37% ± 0.00% | n/a | 6 / 1 / 0 | 1.75 h |
| 42 | completed | 44.89% | Measurement | mesh | 28,810 | 70.66% ± 0.00% | n/a | 6 / 1 / 0 | 1.77 h |

### Seed 2026 (run `00e8db1d-2385-4f12-911f-fa79b5c5399c`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 41.17% | 40.78% ± 15.69% | 72.13% |
| Topology sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | baseline | 28,810 | 54.70% | 55.17% ± 0.00% | 48.04% |
| NAS | completed |  | nas-d3-w16x64x64-k3-conv-h64-drop0 | 51,754 |  |  |  |
| Measurement | completed | mesh | nas-d3-w16x64x64-k3-conv-h64-drop0 | 51,754 | 72.53% | 71.79% ± 0.00% | 71.83% |
| Aggregation sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | nas-d3-w16x64x64-k3-conv-h64-drop0 | 51,754 | 73.43% | 73.00% ± 0.00% | 73.63% |
| Synchronization sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | nas-d3-w16x64x64-k3-conv-h64-drop0 | 51,754 | 74.00% | 74.07% ± 0.00% | 74.35% |
| HPO | completed |  | hpo-adam-lr3e-4-bs64 | 51,754 |  |  |  |
| Measurement | completed | mesh | hpo-adam-lr3e-4-bs64 | 51,754 | 75.42% | 75.64% ± 0.00% | 76.04% |
| APG learned topology | completed | learned | hpo-adam-lr3e-4-bs64 | 51,754 | 61.51% | 61.55% ± 7.44% | 85.50% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 41.17% | 21.20% | 40.78% | 21.31% | – | – | – |
| Topology sweep | topology mesh | 54.70% | 54.70% | 55.17% | 55.17% | +13.53 | +13.53 | yes |
| NAS | architecture nas-d3-w16x64x64-k3-conv-h64-drop0 (51754 params) | 72.53% | 72.53% | 71.79% | 71.79% | +17.83 | +31.36 | yes |
| Aggregation sweep | aggregation fedavg | 73.43% | 73.43% | 73.00% | 73.00% | +0.90 | +32.26 | yes |
| Synchronization sweep | sync sync | 74.00% | 74.00% | 74.07% | 74.07% | +0.57 | +32.83 | yes |
| HPO | lr 0.0003, batch 64 | 75.42% | 75.42% | 75.64% | 75.64% | +1.42 | +34.25 | yes |
| APG learned topology | learned (APG) topology | 61.51% | 45.15% | 61.55% | 45.05% | -13.90 | +20.34 | – |

Agent decisions:

1. optimize_topology chosen by slm: With strong label skew (α = 0.1) the workers learn slowly from their few ring peers; a better topology was the largest gain in earlier runs (about +24.5 points).
1. run_nas chosen by slm: NAS is the largest expected gain left at strong label skew (α = 0.1) (about +6.0 points in earlier runs).
1. optimize_aggregation chosen by slm: This fair run measures every search step; the aggregation sweep is the most useful one left (about +0.7 points in earlier runs at strong label skew (α = 0.1)).
1. optimize_sync chosen by slm: This fair run measures every search step; the sync sweep is the most useful one left (about +0.0 points in earlier runs at strong label skew (α = 0.1)).
1. run_hpo chosen by slm: This fair run measures every search step; HPO is the most useful one left (about -1.2 points in earlier runs at strong label skew (α = 0.1)).
1. learn_topology chosen by slm: This fair run measures every search step; the learned topology (APG) is the most useful one left (about +2.3 points in earlier runs at strong label skew (α = 0.1)).
1. finish_workflow chosen by rule: No further step is available.

Model left on every worker: Measurement (worker1), global val 75.42%, test 75.64%, installed.

### Seed 17 (run `8171aee4-2897-41f1-a802-fab4ae08ebe0`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 41.58% | 41.42% ± 7.07% | 71.85% |
| Topology sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | baseline | 28,810 | 50.10% | 49.27% ± 0.00% | 50.37% |
| NAS | completed |  | nas-d3-w16x64x64-k5-conv-h0-drop0 | 129,770 |  |  |  |
| Measurement | completed | mesh | nas-d3-w16x64x64-k5-conv-h0-drop0 | 129,770 | 83.32% | 82.37% ± 0.00% | 83.52% |
| Aggregation sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | nas-d3-w16x64x64-k5-conv-h0-drop0 | 129,770 | 81.23% | 80.11% ± 0.00% | 81.64% |
| Synchronization sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | nas-d3-w16x64x64-k5-conv-h0-drop0 | 129,770 | 82.33% | 81.89% ± 0.00% | 82.82% |
| HPO | completed |  | hpo-adam-lr3e-3-bs32 | 129,770 |  |  |  |
| Measurement | completed | mesh | hpo-adam-lr3e-3-bs32 | 129,770 | 76.78% | 76.15% ± 0.00% | 77.28% |
| APG learned topology | completed | learned | nas-d3-w16x64x64-k5-conv-h0-drop0 | 129,770 | 61.82% | 61.08% ± 9.94% | 82.05% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 41.58% | 33.53% | 41.42% | 33.89% | – | – | – |
| Topology sweep | topology mesh | 50.10% | 50.10% | 49.27% | 49.27% | +8.52 | +8.52 | yes |
| NAS | architecture nas-d3-w16x64x64-k5-conv-h0-drop0 (129770 params) | 83.32% | 83.32% | 82.37% | 82.37% | +33.22 | +41.73 | yes |
| Aggregation sweep | aggregation fedavg | 81.23% | 81.23% | 80.11% | 80.11% | -2.08 | +39.65 | no (reverted) |
| Synchronization sweep | sync semi_sync | 82.33% | 82.33% | 81.89% | 81.89% | +1.10 | +40.75 | no (reverted) |
| HPO | lr 0.003, batch 32 | 76.78% | 76.78% | 76.15% | 76.15% | -5.55 | +35.20 | no (reverted) |
| APG learned topology | learned (APG) topology | 61.82% | 44.08% | 61.08% | 44.31% | -14.96 | +20.24 | – |

Agent decisions:

1. optimize_topology chosen by slm: With strong label skew (α = 0.1) the workers learn slowly from their few ring peers; a better topology was the largest gain in earlier runs (about +24.5 points).
1. run_nas chosen by slm: NAS is the largest expected gain left at strong label skew (α = 0.1) (about +6.0 points in earlier runs).
1. optimize_aggregation chosen by slm: This fair run measures every search step; the aggregation sweep is the most useful one left (about +0.7 points in earlier runs at strong label skew (α = 0.1)).
1. optimize_sync chosen by slm: This fair run measures every search step; the sync sweep is the most useful one left (about +0.0 points in earlier runs at strong label skew (α = 0.1)).
1. run_hpo chosen by slm: This fair run measures every search step; HPO is the most useful one left (about -1.2 points in earlier runs at strong label skew (α = 0.1)).
1. learn_topology chosen by slm: This fair run measures every search step; the learned topology (APG) is the most useful one left (about +2.3 points in earlier runs at strong label skew (α = 0.1)).
1. finish_workflow chosen by rule: No further step is available.

Model left on every worker: Measurement (worker1), global val 83.32%, test 82.37%, installed.

### Seed 42 (run `7733851a-7cd8-4453-ab42-def00401d5e2`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 45.21% | 44.89% ± 8.17% | 46.37% |
| Topology sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | baseline | 28,810 | 64.12% | 63.30% ± 0.00% | 56.28% |
| NAS | completed |  | nas-d2-w16x64-k5-conv-h64-drop35 | 31,210 |  |  |  |
| Measurement | completed | mesh | nas-d2-w16x64-k5-conv-h64-drop35 | 31,210 | 59.68% | 59.27% ± 0.00% | 55.71% |
| Aggregation sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | baseline | 28,810 | 69.08% | 68.31% ± 0.00% | 69.77% |
| Synchronization sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | baseline | 28,810 | 70.45% | 69.71% ± 0.00% | 72.94% |
| HPO | completed |  | hpo-adam-lr3e-4-bs32 | 28,810 |  |  |  |
| Measurement | completed | mesh | hpo-adam-lr3e-4-bs32 | 28,810 | 71.70% | 70.66% ± 0.00% | 75.10% |
| APG learned topology | completed | learned | hpo-adam-lr3e-4-bs32 | 28,810 | 67.78% | 66.94% ± 1.29% | 76.86% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 45.21% | 38.43% | 44.89% | 37.50% | – | – | – |
| Topology sweep | topology mesh | 64.12% | 64.12% | 63.30% | 63.30% | +18.91 | +18.91 | yes |
| NAS | architecture nas-d2-w16x64-k5-conv-h64-drop35 (31210 params) | 59.68% | 59.68% | 59.27% | 59.27% | -4.43 | +14.47 | no (reverted) |
| Aggregation sweep | aggregation trimmed_mean | 69.08% | 69.08% | 68.31% | 68.31% | +9.40 | +23.87 | yes |
| Synchronization sweep | sync sync | 70.45% | 70.45% | 69.71% | 69.71% | +1.37 | +25.24 | yes |
| HPO | lr 0.0003, batch 32 | 71.70% | 71.70% | 70.66% | 70.66% | +1.25 | +26.49 | yes |
| APG learned topology | learned (APG) topology | 67.78% | 66.23% | 66.94% | 64.76% | -3.92 | +22.57 | – |

Agent decisions:

1. optimize_topology chosen by slm: With strong label skew (α = 0.1) the workers learn slowly from their few ring peers; a better topology was the largest gain in earlier runs (about +24.5 points).
1. run_nas chosen by slm: NAS is the largest expected gain left at strong label skew (α = 0.1) (about +6.0 points in earlier runs).
1. optimize_aggregation chosen by slm: This fair run measures every search step; the aggregation sweep is the most useful one left (about +0.7 points in earlier runs at strong label skew (α = 0.1)).
1. optimize_sync chosen by slm: This fair run measures every search step; the sync sweep is the most useful one left (about +0.0 points in earlier runs at strong label skew (α = 0.1)).
1. run_hpo chosen by slm: HPO is the largest expected gain left at strong label skew (α = 0.1) (about +6.0 points in earlier runs).
1. learn_topology chosen by slm: This fair run measures every search step; the learned topology (APG) is the most useful one left (about +2.3 points in earlier runs at strong label skew (α = 0.1)).
1. finish_workflow chosen by rule: No further step is available.

Model left on every worker: Measurement (worker1), global val 71.70%, test 70.66%, installed.
