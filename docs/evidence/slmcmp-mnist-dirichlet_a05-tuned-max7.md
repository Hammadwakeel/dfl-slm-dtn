# Agentic end-to-end supervisor runs: MNIST, 3 seeds

Generated 2026-12-01 21:38 UTC by `scripts/paper_campaign.py`.

Each seed is one independent run of the autonomous supervisor on the real
8-Jetson cluster. The on-device SLM (Qwen3.5 4B on the master Jetson) chooses
every improvement step from the allowed tools; fixed rules only start the
baseline, compress a model that met the target and stop the run. Accuracy is
the coordinator's global evaluation of every worker's model on the official
test split (mean over the 8 workers); decisions use the global validation split.

## Goal

| Setting | Value |
|---|---|
| dataset | mnist |
| target_accuracy | 0.995 |
| max_experiments | 7 |
| time_budget_minutes | 360 |
| dataset_split | dirichlet_a05 |
| rounds | 5 |
| local_epochs | 3 |
| measure_each_step | True |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 94.31% ± 1.97 |
| Best model test accuracy | 97.35% ± 1.20 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 98.51% ± 0.39 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 96.47% | Measurement | directed_ring | 22,682 | 96.80% ± 0.90% | n/a | 3 / 1 / 0 | 0.78 h |
| 17 | completed | 91.72% | Measurement | mesh | 129,770 | 99.02% ± 0.00% | n/a | 3 / 1 / 0 | 0.82 h |
| 42 | completed | 94.76% | Measurement | chain | 32,794 | 96.23% ± 2.19% | n/a | 3 / 1 / 0 | 0.90 h |

### Seed 2026 (run `75de8bc8-5b9c-4088-929c-324ece69878b`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 96.05% | 96.47% ± 0.81% | 97.74% |
| Topology sweep | completed | directed_ring |  |  |  |  |  |
| Measurement | completed | directed_ring | baseline | 32,794 | 95.56% | 96.11% ± 1.55% | 97.85% |
| NAS | completed |  | nas-d3-w16x16x32-k5-conv-h64-drop20 | 22,682 |  |  |  |
| Measurement | completed | directed_ring | nas-d3-w16x16x32-k5-conv-h64-drop20 | 22,682 | 96.38% | 96.80% ± 0.90% | 98.32% |
| Aggregation sweep | completed | directed_ring |  |  |  |  |  |
| Measurement | completed | directed_ring | nas-d3-w16x16x32-k5-conv-h64-drop20 | 22,682 | 95.96% | 96.67% ± 1.29% | 97.96% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 96.05% | 95.00% | 96.47% | 95.46% | – | – | – |
| Topology sweep | topology directed_ring | 95.56% | 92.40% | 96.11% | 92.56% | -0.49 | -0.49 | yes |
| NAS | architecture nas-d3-w16x16x32-k5-conv-h64-drop20 (22682 params) | 96.38% | 94.53% | 96.80% | 95.34% | +0.82 | +0.34 | yes |
| Aggregation sweep | aggregation fedavg | 95.96% | 92.75% | 96.67% | 93.63% | -0.42 | -0.09 | yes |

Agent decisions:

1. optimize_topology chosen by slm: With moderate label skew (α = 0.5) the workers learn slowly from their few ring peers; a better topology was the largest gain in earlier runs (about +6.1 points).
1. run_nas chosen by slm: NAS is the largest expected gain left at moderate label skew (α = 0.5) (about +3.4 points in earlier runs).
1. optimize_aggregation chosen by slm: This fair run measures every search step; the aggregation sweep is the most useful one left (about +0.0 points in earlier runs at moderate label skew (α = 0.5)).
1. finish_workflow chosen by rule: No further step is available.

Model left on every worker: Measurement (worker2), global val 97.75%, test 98.06%, installed.

### Seed 17 (run `9c008b26-e1f0-419c-8861-50184d184c56`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 91.58% | 91.72% ± 3.75% | 96.66% |
| Topology sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | baseline | 32,794 | 98.60% | 98.67% ± 0.00% | 98.59% |
| NAS | completed |  | nas-d3-w16x64x64-k5-conv-h0-drop0 | 129,770 |  |  |  |
| Measurement | completed | mesh | nas-d3-w16x64x64-k5-conv-h0-drop0 | 129,770 | 99.05% | 99.02% ± 0.00% | 98.97% |
| Aggregation sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | nas-d3-w16x64x64-k5-conv-h0-drop0 | 129,770 | 98.97% | 99.10% ± 0.00% | 98.95% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 91.58% | 86.43% | 91.72% | 86.69% | – | – | – |
| Topology sweep | topology mesh | 98.60% | 98.60% | 98.67% | 98.67% | +7.02 | +7.02 | yes |
| NAS | architecture nas-d3-w16x64x64-k5-conv-h0-drop0 (129770 params) | 99.05% | 99.05% | 99.02% | 99.02% | +0.45 | +7.47 | yes |
| Aggregation sweep | aggregation fedavg | 98.97% | 98.97% | 99.10% | 99.10% | -0.08 | +7.38 | yes |

Agent decisions:

1. optimize_topology chosen by slm: With moderate label skew (α = 0.5) the workers learn slowly from their few ring peers; a better topology was the largest gain in earlier runs (about +6.1 points).
1. run_nas chosen by slm: NAS is the largest expected gain left at moderate label skew (α = 0.5) (about +3.4 points in earlier runs).
1. optimize_aggregation chosen by slm: This fair run measures every search step; the aggregation sweep is the most useful one left (about +0.0 points in earlier runs at moderate label skew (α = 0.5)).
1. finish_workflow chosen by rule: No further step is available.

Model left on every worker: Measurement (worker1), global val 99.05%, test 99.02%, installed.

### Seed 42 (run `bc75403a-1dc1-4df0-bcf6-6c0300ba1582`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 94.43% | 94.76% ± 3.40% | 95.88% |
| Topology sweep | completed | chain |  |  |  |  |  |
| Measurement | completed | chain | baseline | 32,794 | 95.95% | 96.20% ± 2.27% | 96.78% |
| NAS | completed |  | seed-baseline | 32,794 |  |  |  |
| Measurement | completed | chain | seed-baseline | 32,794 | 95.87% | 96.04% ± 2.60% | 96.86% |
| Aggregation sweep | completed | chain |  |  |  |  |  |
| Measurement | completed | chain | seed-baseline | 32,794 | 96.02% | 96.23% ± 2.19% | 96.30% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 94.43% | 86.23% | 94.76% | 87.21% | – | – | – |
| Topology sweep | topology chain | 95.95% | 91.35% | 96.20% | 91.76% | +1.52 | +1.52 | yes |
| NAS | architecture seed-baseline (32794 params) | 95.87% | 91.13% | 96.04% | 91.13% | -0.07 | +1.45 | yes |
| Aggregation sweep | aggregation fedavg | 96.02% | 92.40% | 96.23% | 92.51% | +0.15 | +1.59 | yes |

Agent decisions:

1. optimize_topology chosen by slm: With moderate label skew (α = 0.5) the workers learn slowly from their few ring peers; a better topology was the largest gain in earlier runs (about +6.1 points).
1. run_nas chosen by slm: NAS is the largest expected gain left at moderate label skew (α = 0.5) (about +3.4 points in earlier runs).
1. optimize_aggregation chosen by slm: This fair run measures every search step; the aggregation sweep is the most useful one left (about +0.0 points in earlier runs at moderate label skew (α = 0.5)).
1. finish_workflow chosen by rule: No further step is available.

Model left on every worker: Measurement (worker6), global val 98.20%, test 98.45%, installed.
