# Agentic end-to-end supervisor runs: FASHION_MNIST, 3 seeds

Generated 2026-12-02 03:09 UTC by `scripts/paper_campaign.py`.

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
| Baseline test accuracy | 78.79% ± 2.85 |
| Best model test accuracy | 89.18% ± 1.41 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 89.18% ± 1.41 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 79.90% | Measurement | mesh | 28,554 | 89.04% ± 0.00% | n/a | 3 / 1 / 0 | 1.05 h |
| 17 | completed | 81.59% | Measurement | mesh | 129,770 | 90.97% ± 0.00% | n/a | 3 / 1 / 0 | 0.84 h |
| 42 | completed | 74.89% | Measurement | mesh | 109,450 | 87.52% ± 0.00% | n/a | 3 / 1 / 0 | 0.88 h |

### Seed 2026 (run `26163f49-524b-43ce-bea6-a47377b3536e`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 80.10% | 79.90% ± 2.64% | 85.46% |
| Topology sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | baseline | 28,810 | 89.35% | 88.66% ± 0.00% | 89.32% |
| NAS | completed |  | nas-d3-w16x32x64-k3-conv-h64-drop0 | 28,554 |  |  |  |
| Measurement | completed | mesh | nas-d3-w16x32x64-k3-conv-h64-drop0 | 28,554 | 90.00% | 89.58% ± 0.00% | 89.74% |
| Aggregation sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | nas-d3-w16x32x64-k3-conv-h64-drop0 | 28,554 | 90.02% | 89.04% ± 0.00% | 89.44% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 80.10% | 75.83% | 79.90% | 75.76% | – | – | – |
| Topology sweep | topology mesh | 89.35% | 89.35% | 88.66% | 88.66% | +9.25 | +9.25 | yes |
| NAS | architecture nas-d3-w16x32x64-k3-conv-h64-drop0 (28554 params) | 90.00% | 90.00% | 89.58% | 89.58% | +0.65 | +9.90 | yes |
| Aggregation sweep | aggregation fedavg | 90.02% | 90.02% | 89.04% | 89.04% | +0.02 | +9.91 | yes |

Agent decisions:

1. optimize_topology chosen by slm: With moderate label skew (α = 0.5) the workers learn slowly from their few ring peers; a better topology was the largest gain in earlier runs (about +6.1 points).
1. run_nas chosen by slm: NAS is the largest expected gain left at moderate label skew (α = 0.5) (about +3.4 points in earlier runs).
1. optimize_aggregation chosen by slm: This fair run measures every search step; the aggregation sweep is the most useful one left (about +0.0 points in earlier runs at moderate label skew (α = 0.5)).
1. finish_workflow chosen by rule: No further step is available.

Model left on every worker: Measurement (worker1), global val 90.02%, test 89.04%, installed.

### Seed 17 (run `97bc14f3-8cd7-4a1e-b1a7-d89ff5f9488e`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 82.62% | 81.59% ± 2.05% | 85.31% |
| Topology sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | baseline | 28,810 | 89.32% | 88.44% ± 0.00% | 89.26% |
| NAS | completed |  | nas-d3-w16x64x64-k5-conv-h0-drop35 | 129,770 |  |  |  |
| Measurement | completed | mesh | nas-d3-w16x64x64-k5-conv-h0-drop35 | 129,770 | 91.33% | 90.73% ± 0.00% | 91.45% |
| Aggregation sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | nas-d3-w16x64x64-k5-conv-h0-drop35 | 129,770 | 91.92% | 90.97% ± 0.00% | 91.34% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 82.62% | 79.90% | 81.59% | 78.73% | – | – | – |
| Topology sweep | topology mesh | 89.32% | 89.32% | 88.44% | 88.44% | +6.69 | +6.69 | yes |
| NAS | architecture nas-d3-w16x64x64-k5-conv-h0-drop35 (129770 params) | 91.33% | 91.33% | 90.73% | 90.73% | +2.02 | +8.71 | yes |
| Aggregation sweep | aggregation trimmed_mean | 91.92% | 91.92% | 90.97% | 90.97% | +0.58 | +9.29 | yes |

Agent decisions:

1. optimize_topology chosen by slm: With moderate label skew (α = 0.5) the workers learn slowly from their few ring peers; a better topology was the largest gain in earlier runs (about +6.1 points).
1. run_nas chosen by slm: NAS is the largest expected gain left at moderate label skew (α = 0.5) (about +3.4 points in earlier runs).
1. optimize_aggregation chosen by slm: This fair run measures every search step; the aggregation sweep is the most useful one left (about +0.0 points in earlier runs at moderate label skew (α = 0.5)).
1. finish_workflow chosen by rule: No further step is available.

Model left on every worker: Measurement (worker1), global val 91.92%, test 90.97%, installed.

### Seed 42 (run `08aa3e99-4f25-4fe1-a209-61bb0542835c`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 75.08% | 74.89% ± 4.81% | 86.08% |
| Topology sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | baseline | 28,810 | 86.88% | 86.62% ± 0.00% | 87.37% |
| NAS | completed |  | nas-d2-w64x64-k5-conv-h64-drop35 | 109,450 |  |  |  |
| Measurement | completed | mesh | nas-d2-w64x64-k5-conv-h64-drop35 | 109,450 | 87.18% | 86.67% ± 0.00% | 87.45% |
| Aggregation sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | nas-d2-w64x64-k5-conv-h64-drop35 | 109,450 | 87.97% | 87.52% ± 0.00% | 88.26% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 75.08% | 68.43% | 74.89% | 68.07% | – | – | – |
| Topology sweep | topology mesh | 86.88% | 86.88% | 86.62% | 86.62% | +11.80 | +11.80 | yes |
| NAS | architecture nas-d2-w64x64-k5-conv-h64-drop35 (109450 params) | 87.18% | 87.18% | 86.67% | 86.67% | +0.30 | +12.10 | yes |
| Aggregation sweep | aggregation uniform | 87.97% | 87.97% | 87.52% | 87.52% | +0.78 | +12.89 | yes |

Agent decisions:

1. optimize_topology chosen by slm: With moderate label skew (α = 0.5) the workers learn slowly from their few ring peers; a better topology was the largest gain in earlier runs (about +6.1 points).
1. run_nas chosen by slm: NAS is the largest expected gain left at moderate label skew (α = 0.5) (about +3.4 points in earlier runs).
1. optimize_aggregation chosen by slm: This fair run measures every search step; the aggregation sweep is the most useful one left (about +0.0 points in earlier runs at moderate label skew (α = 0.5)).
1. finish_workflow chosen by rule: No further step is available.

Model left on every worker: Measurement (worker1), global val 87.97%, test 87.52%, installed.
