# Agentic end-to-end supervisor runs: FASHION_MNIST, 3 seeds

Generated 2026-11-30 18:06 UTC by `scripts/paper_campaign.py`.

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
| dataset_split | dirichlet_a05 |
| rounds | 10 |
| local_epochs | 5 |
| measure_each_step | True |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 78.09% ± 2.31 |
| Best model test accuracy | 89.55% ± 0.90 |
| Pruned model test accuracy | 88.29% |
| Model installed on the workers at the end (test) | 89.19% ± 1.10 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 79.18% | Measurement | mesh | 28,554 | 89.37% ± 0.00% | 88.29% (14,107) | 7 / 1 / 0 | 1.69 h |
| 17 | completed | 80.21% | Measurement | mesh | 129,770 | 90.74% ± 0.00% | n/a | 6 / 1 / 0 | 1.25 h |
| 42 | completed | 74.88% | Measurement | mesh | 109,450 | 88.55% ± 0.00% | n/a | 6 / 1 / 0 | 1.31 h |

### Seed 2026 (run `5f52037e-b760-4848-8c62-2408ba9e76f7`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 79.58% | 79.18% ± 1.90% | 86.89% |
| Topology sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | baseline | 28,810 | 89.23% | 88.95% ± 0.00% | 89.53% |
| NAS | completed |  | nas-d3-w16x32x64-k3-conv-h64-drop0 | 28,554 |  |  |  |
| Measurement | completed | mesh | nas-d3-w16x32x64-k3-conv-h64-drop0 | 28,554 | 89.33% | 88.82% ± 0.00% | 89.34% |
| Aggregation sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | nas-d3-w16x32x64-k3-conv-h64-drop0 | 28,554 | 90.02% | 89.37% ± 0.00% | 89.35% |
| Synchronization sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | nas-d3-w16x32x64-k3-conv-h64-drop0 | 28,554 | 89.88% | 89.50% ± 0.00% | 89.86% |
| HPO | completed |  | hpo-adam-lr3e-4-bs32 | 28,554 |  |  |  |
| Measurement | completed | mesh | hpo-adam-lr3e-4-bs32 | 28,554 | 88.22% | 88.16% ± 0.00% | 88.18% |
| APG learned topology | completed | learned | nas-d3-w16x32x64-k3-conv-h64-drop0 | 28,554 | 88.05% | 87.31% ± 0.37% | 89.94% |
| Pruning + fine-tune | completed | mesh | nas-d3-w16x32x64-k3-conv-h64-drop0-pruned30 | 14,107 | 88.67% | 88.29% ± 0.00% | 88.59% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 79.58% | 76.05% | 79.18% | 76.24% | – | – | – |
| Topology sweep | topology mesh | 89.23% | 89.23% | 88.95% | 88.95% | +9.65 | +9.65 | yes |
| NAS | architecture nas-d3-w16x32x64-k3-conv-h64-drop0 (28554 params) | 89.33% | 89.33% | 88.82% | 88.82% | +0.10 | +9.75 | yes |
| Aggregation sweep | aggregation fedavg | 90.02% | 90.02% | 89.37% | 89.37% | +0.68 | +10.43 | yes |
| Synchronization sweep | sync semi_sync | 89.88% | 89.88% | 89.50% | 89.50% | -0.13 | +10.30 | yes |
| HPO | lr 0.0003, batch 32 | 88.22% | 88.22% | 88.16% | 88.16% | -1.67 | +8.63 | no (reverted) |
| APG learned topology | learned (APG) topology | 88.05% | 87.68% | 87.31% | 86.88% | -0.17 | +8.46 | – |
| Pruning + fine-tune | 30% channels pruned (14107 params) | 88.67% | 88.67% | 88.29% | 88.29% | +0.62 | +9.08 | – |

Agent decisions:

1. optimize_topology chosen by slm: With moderate label skew (α = 0.5) the workers learn slowly from their few ring peers; a better topology was the largest gain in earlier runs (about +6.1 points).
1. run_nas chosen by slm: NAS is the largest expected gain left at moderate label skew (α = 0.5) (about +3.4 points in earlier runs).
1. optimize_aggregation chosen by slm: This fair run measures every search step; the aggregation sweep is the most useful one left (about +0.0 points in earlier runs at moderate label skew (α = 0.5)).
1. optimize_sync chosen by slm: This fair run measures every search step; the sync sweep is the most useful one left (about +0.0 points in earlier runs at moderate label skew (α = 0.5)).
1. run_hpo chosen by slm: This fair run measures every search step; HPO is the most useful one left (about -0.3 points in earlier runs at moderate label skew (α = 0.5)).
1. learn_topology chosen by slm: This fair run measures every search step; the learned topology (APG) is the most useful one left (about +2.3 points in earlier runs at moderate label skew (α = 0.5)).
1. prune_model chosen by slm: With moderate label skew (α = 0.5) the best model (90.0%) is already good enough to compress; the pruning run is the largest expected gain left (about +2.3 points in earlier runs at this label skew).
1. finish_workflow chosen by rule: No further step is available.

Pruning attempts: 30% → 88.67% (kept).

Model left on every worker: Pruning + fine-tune (worker1), global val 88.67%, test 88.29%, installed.

### Seed 17 (run `7743d4ee-c36c-47c6-8b1b-4cf714475a3c`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 80.77% | 80.21% ± 3.17% | 83.58% |
| Topology sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | baseline | 28,810 | 88.78% | 87.95% ± 0.00% | 88.86% |
| NAS | completed |  | nas-d3-w16x64x64-k5-conv-h0-drop0 | 129,770 |  |  |  |
| Measurement | completed | mesh | nas-d3-w16x64x64-k5-conv-h0-drop0 | 129,770 | 91.43% | 90.79% ± 0.00% | 91.73% |
| Aggregation sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | nas-d3-w16x64x64-k5-conv-h0-drop0 | 129,770 | 91.90% | 90.68% ± 0.00% | 91.32% |
| Synchronization sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | nas-d3-w16x64x64-k5-conv-h0-drop0 | 129,770 | 92.08% | 90.74% ± 0.00% | 91.53% |
| HPO | completed |  | hpo-adam-lr3e-4-bs32 | 129,770 |  |  |  |
| Measurement | completed | mesh | hpo-adam-lr3e-4-bs32 | 129,770 | 91.40% | 90.18% ± 0.00% | 90.82% |
| APG learned topology | completed | learned | nas-d3-w16x64x64-k5-conv-h0-drop0 | 129,770 | 89.10% | 88.57% ± 0.66% | 91.22% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 80.77% | 75.47% | 80.21% | 74.11% | – | – | – |
| Topology sweep | topology mesh | 88.78% | 88.78% | 87.95% | 87.95% | +8.01 | +8.01 | yes |
| NAS | architecture nas-d3-w16x64x64-k5-conv-h0-drop0 (129770 params) | 91.43% | 91.43% | 90.79% | 90.79% | +2.65 | +10.66 | yes |
| Aggregation sweep | aggregation fedavg | 91.90% | 91.90% | 90.68% | 90.68% | +0.47 | +11.13 | yes |
| Synchronization sweep | sync sync | 92.08% | 92.08% | 90.74% | 90.74% | +0.18 | +11.31 | yes |
| HPO | lr 0.0003, batch 32 | 91.40% | 91.40% | 90.18% | 90.18% | -0.68 | +10.63 | no (reverted) |
| APG learned topology | learned (APG) topology | 89.10% | 87.52% | 88.57% | 87.30% | -2.30 | +8.33 | – |

Agent decisions:

1. optimize_topology chosen by slm: With moderate label skew (α = 0.5) the workers learn slowly from their few ring peers; a better topology was the largest gain in earlier runs (about +6.1 points).
1. run_nas chosen by slm: NAS is the largest expected gain left at moderate label skew (α = 0.5) (about +3.4 points in earlier runs).
1. optimize_aggregation chosen by slm: This fair run measures every search step; the aggregation sweep is the most useful one left (about +0.0 points in earlier runs at moderate label skew (α = 0.5)).
1. optimize_sync chosen by slm: This fair run measures every search step; the sync sweep is the most useful one left (about -0.2 points in earlier runs at moderate label skew (α = 0.5)).
1. run_hpo chosen by slm: This fair run measures every search step; HPO is the most useful one left (about -0.3 points in earlier runs at moderate label skew (α = 0.5)).
1. learn_topology chosen by slm: This fair run measures every search step; the learned topology (APG) is the most useful one left (about +2.3 points in earlier runs at moderate label skew (α = 0.5)).
1. finish_workflow chosen by rule: No further step is available.

Model left on every worker: Measurement (worker1), global val 92.08%, test 90.74%, installed.

### Seed 42 (run `9d3237ce-2b31-4e85-8b43-1abbca29a745`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 74.84% | 74.88% ± 4.58% | 85.98% |
| Topology sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | baseline | 28,810 | 84.55% | 84.48% ± 0.00% | 84.75% |
| NAS | completed |  | nas-d2-w64x64-k5-conv-h64-drop35 | 109,450 |  |  |  |
| Measurement | completed | mesh | nas-d2-w64x64-k5-conv-h64-drop35 | 109,450 | 88.00% | 87.76% ± 0.00% | 88.48% |
| Aggregation sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | nas-d2-w64x64-k5-conv-h64-drop35 | 109,450 | 88.10% | 87.61% ± 0.00% | 88.29% |
| Synchronization sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | nas-d2-w64x64-k5-conv-h64-drop35 | 109,450 | 88.03% | 87.84% ± 0.00% | 88.77% |
| HPO | completed |  | hpo-adam-lr3e-4-bs32 | 109,450 |  |  |  |
| Measurement | completed | mesh | hpo-adam-lr3e-4-bs32 | 109,450 | 88.70% | 88.55% ± 0.00% | 89.14% |
| APG learned topology | completed | learned | hpo-adam-lr3e-4-bs32 | 109,450 | 85.21% | 85.02% ± 2.01% | 91.36% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 74.84% | 65.60% | 74.88% | 65.91% | – | – | – |
| Topology sweep | topology mesh | 84.55% | 84.55% | 84.48% | 84.48% | +9.71 | +9.71 | yes |
| NAS | architecture nas-d2-w64x64-k5-conv-h64-drop35 (109450 params) | 88.00% | 88.00% | 87.76% | 87.76% | +3.45 | +13.16 | yes |
| Aggregation sweep | aggregation uniform | 88.10% | 88.10% | 87.61% | 87.61% | +0.10 | +13.26 | yes |
| Synchronization sweep | sync semi_sync | 88.03% | 88.03% | 87.84% | 87.84% | -0.07 | +13.19 | yes |
| HPO | lr 0.0003, batch 32 | 88.70% | 88.70% | 88.55% | 88.55% | +0.67 | +13.86 | yes |
| APG learned topology | learned (APG) topology | 85.21% | 82.25% | 85.02% | 82.01% | -3.49 | +10.37 | – |

Agent decisions:

1. optimize_topology chosen by slm: With moderate label skew (α = 0.5) the workers learn slowly from their few ring peers; a better topology was the largest gain in earlier runs (about +6.1 points).
1. run_nas chosen by slm: NAS is the largest expected gain left at moderate label skew (α = 0.5) (about +3.4 points in earlier runs).
1. optimize_aggregation chosen by slm: This fair run measures every search step; the aggregation sweep is the most useful one left (about +0.0 points in earlier runs at moderate label skew (α = 0.5)).
1. optimize_sync chosen by slm: This fair run measures every search step; the sync sweep is the most useful one left (about +0.0 points in earlier runs at moderate label skew (α = 0.5)).
1. run_hpo chosen by slm: This fair run measures every search step; HPO is the most useful one left (about -0.3 points in earlier runs at moderate label skew (α = 0.5)).
1. learn_topology chosen by slm: This fair run measures every search step; the learned topology (APG) is the most useful one left (about +2.3 points in earlier runs at moderate label skew (α = 0.5)).
1. finish_workflow chosen by rule: No further step is available.

Model left on every worker: Measurement (worker1), global val 88.70%, test 88.55%, installed.
