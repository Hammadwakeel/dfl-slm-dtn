# Agentic end-to-end supervisor runs: CIFAR10, 3 seeds

Generated 2026-12-01 16:42 UTC by `scripts/paper_campaign.py`.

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
| max_experiments | 16 |
| time_budget_minutes | 1080 |
| dataset_split | dirichlet_a05 |
| rounds | 20 |
| local_epochs | 5 |
| measure_each_step | True |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 69.06% ± 1.09 |
| Best model test accuracy | 83.97% ± 1.20 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 83.97% ± 1.20 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 67.99% | Measurement | mesh | 324,394 | 82.54% ± 0.00% | n/a | 6 / 1 / 0 | 5.18 h |
| 17 | completed | 68.64% | Measurement | mesh | 324,394 | 83.90% ± 0.00% | n/a | 6 / 1 / 0 | 7.54 h |
| 42 | completed | 70.56% | Measurement | mesh | 297,706 | 85.48% ± 0.00% | n/a | 6 / 1 / 0 | 4.55 h |

### Seed 2026 (run `9d2b9e04-c9eb-4195-939c-c180de329e91`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 324,394 | 68.24% | 67.99% ± 2.57% | 75.30% |
| Topology sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | baseline | 324,394 | 84.14% | 83.14% ± 0.00% | 83.74% |
| NAS | completed |  | nas-d2-w32x128-k3-conv-h0-drop35-c2 | 197,290 |  |  |  |
| Measurement | completed | mesh | nas-d2-w32x128-k3-conv-h0-drop35-c2 | 197,290 | 81.42% | 80.52% ± 0.00% | 81.07% |
| Aggregation sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | baseline | 324,394 | 84.48% | 82.54% ± 0.00% | 83.17% |
| Synchronization sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | baseline | 324,394 | 83.68% | 83.07% ± 0.00% | 82.82% |
| HPO | completed |  | hpo-adam-lr3e-4-bs8 | 324,394 |  |  |  |
| Measurement | completed | mesh | hpo-adam-lr3e-4-bs8 | 324,394 | 83.58% | 82.26% ± 0.00% | 82.37% |
| APG learned topology | completed | learned | baseline | 324,394 | 79.71% | 78.59% ± 2.74% | 84.04% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 68.24% | 63.06% | 67.99% | 62.86% | – | – | – |
| Topology sweep | topology mesh | 84.14% | 84.14% | 83.14% | 83.14% | +15.90 | +15.90 | yes |
| NAS | architecture nas-d2-w32x128-k3-conv-h0-drop35-c2 (197290 params) | 81.42% | 81.42% | 80.52% | 80.52% | -2.72 | +13.18 | no (reverted) |
| Aggregation sweep | aggregation trimmed_mean | 84.48% | 84.48% | 82.54% | 82.54% | +3.06 | +16.24 | yes |
| Synchronization sweep | sync sync | 83.68% | 83.68% | 83.07% | 83.07% | -0.80 | +15.44 | no (reverted) |
| HPO | lr 0.0003, batch 8 | 83.58% | 83.58% | 82.26% | 82.26% | -0.10 | +15.34 | no (reverted) |
| APG learned topology | learned (APG) topology | 79.71% | 76.14% | 78.59% | 75.53% | -3.87 | +11.47 | – |

Agent decisions:

1. optimize_topology chosen by slm: With moderate label skew (α = 0.5) the workers learn slowly from their few ring peers; a better topology was the largest gain in earlier runs (about +6.1 points).
1. run_nas chosen by slm: NAS is the largest expected gain left at moderate label skew (α = 0.5) (about +3.4 points in earlier runs).
1. optimize_aggregation chosen by slm: This fair run measures every search step; the aggregation sweep is the most useful one left (about +0.0 points in earlier runs at moderate label skew (α = 0.5)).
1. optimize_sync chosen by slm: This fair run measures every search step; the sync sweep is the most useful one left (about +0.0 points in earlier runs at moderate label skew (α = 0.5)).
1. run_hpo chosen by slm: HPO is the largest expected gain left at moderate label skew (α = 0.5) (about +2.3 points in earlier runs).
1. learn_topology chosen by slm: This fair run measures every search step; the learned topology (APG) is the most useful one left (about +2.3 points in earlier runs at moderate label skew (α = 0.5)).
1. finish_workflow chosen by rule: No further step is available.

Model left on every worker: Measurement (worker1), global val 84.48%, test 82.54%, installed.

### Seed 17 (run `bec97372-d981-4216-b807-84fe344aea6b`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 324,394 | 68.83% | 68.64% ± 6.01% | 78.28% |
| Topology sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | baseline | 324,394 | 83.94% | 82.73% ± 0.00% | 84.49% |
| NAS | completed |  | seed-baseline | 324,394 |  |  |  |
| Measurement | completed | mesh | seed-baseline | 324,394 | 84.44% | 83.90% ± 0.00% | 85.31% |
| Aggregation sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | seed-baseline | 324,394 | 83.38% | 83.13% ± 0.00% | 84.58% |
| Synchronization sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | seed-baseline | 324,394 | 84.06% | 83.43% ± 0.00% | 84.41% |
| HPO | completed |  | hpo-adam-lr3e-4-bs8 | 324,394 |  |  |  |
| Measurement | completed | mesh | hpo-adam-lr3e-4-bs8 | 324,394 | 83.70% | 83.24% ± 0.00% | 84.98% |
| APG learned topology | completed | learned | seed-baseline | 324,394 | 80.12% | 80.32% ± 1.55% | 86.75% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 68.83% | 58.60% | 68.64% | 58.04% | – | – | – |
| Topology sweep | topology mesh | 83.94% | 83.94% | 82.73% | 82.73% | +15.11 | +15.11 | yes |
| NAS | architecture seed-baseline (324394 params) | 84.44% | 84.44% | 83.90% | 83.90% | +0.50 | +15.61 | yes |
| Aggregation sweep | aggregation trimmed_mean | 83.38% | 83.38% | 83.13% | 83.13% | -1.06 | +14.55 | no (reverted) |
| Synchronization sweep | sync sync | 84.06% | 84.06% | 83.43% | 83.43% | +0.68 | +15.23 | yes |
| HPO | lr 0.0003, batch 8 | 83.70% | 83.70% | 83.24% | 83.24% | -0.36 | +14.87 | no (reverted) |
| APG learned topology | learned (APG) topology | 80.12% | 78.36% | 80.32% | 78.27% | -3.58 | +11.29 | – |

Agent decisions:

1. optimize_topology chosen by slm: With moderate label skew (α = 0.5) the workers learn slowly from their few ring peers; a better topology was the largest gain in earlier runs (about +6.1 points).
1. run_nas chosen by slm: NAS is the largest expected gain left at moderate label skew (α = 0.5) (about +3.4 points in earlier runs).
1. optimize_aggregation chosen by slm: This fair run measures every search step; the aggregation sweep is the most useful one left (about +0.0 points in earlier runs at moderate label skew (α = 0.5)).
1. optimize_sync chosen by slm: This fair run measures every search step; the sync sweep is the most useful one left (about +0.0 points in earlier runs at moderate label skew (α = 0.5)).
1. run_hpo chosen by slm: HPO is the largest expected gain left at moderate label skew (α = 0.5) (about +2.3 points in earlier runs).
1. learn_topology chosen by slm: This fair run measures every search step; the learned topology (APG) is the most useful one left (about +2.3 points in earlier runs at moderate label skew (α = 0.5)).
1. finish_workflow chosen by rule: No further step is available.

Model left on every worker: Measurement (worker1), global val 84.44%, test 83.90%, installed.

### Seed 42 (run `f18879a1-57d0-4619-8401-e4e7f4dc1737`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 324,394 | 70.97% | 70.56% ± 3.68% | 82.02% |
| Topology sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | baseline | 324,394 | 84.88% | 84.26% ± 0.00% | 83.77% |
| NAS | completed |  | nas-d3-w32x64x128-k3-conv-h64-drop0-c2 | 297,706 |  |  |  |
| Measurement | completed | mesh | nas-d3-w32x64x128-k3-conv-h64-drop0-c2 | 297,706 | 85.06% | 85.27% ± 0.00% | 84.75% |
| Aggregation sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | nas-d3-w32x64x128-k3-conv-h64-drop0-c2 | 297,706 | 86.44% | 85.48% ± 0.00% | 85.33% |
| Synchronization sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | nas-d3-w32x64x128-k3-conv-h64-drop0-c2 | 297,706 | 85.48% | 85.09% ± 0.00% | 84.72% |
| HPO | completed |  | hpo-adam-lr3e-3-bs32 | 297,706 |  |  |  |
| Measurement | completed | mesh | hpo-adam-lr3e-3-bs32 | 297,706 | 85.70% | 84.53% ± 0.00% | 84.37% |
| APG learned topology | completed | learned | nas-d3-w32x64x128-k3-conv-h64-drop0-c2 | 297,706 | 81.52% | 80.87% ± 1.37% | 86.81% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 70.97% | 62.94% | 70.56% | 61.85% | – | – | – |
| Topology sweep | topology mesh | 84.88% | 84.88% | 84.26% | 84.26% | +13.91 | +13.91 | yes |
| NAS | architecture nas-d3-w32x64x128-k3-conv-h64-drop0-c2 (297706 params) | 85.06% | 85.06% | 85.27% | 85.27% | +0.18 | +14.09 | yes |
| Aggregation sweep | aggregation fedavg | 86.44% | 86.44% | 85.48% | 85.48% | +1.38 | +15.47 | yes |
| Synchronization sweep | sync sync | 85.48% | 85.48% | 85.09% | 85.09% | -0.96 | +14.51 | no (reverted) |
| HPO | lr 0.003, batch 32 | 85.70% | 85.70% | 84.53% | 84.53% | +0.22 | +14.73 | no (reverted) |
| APG learned topology | learned (APG) topology | 81.52% | 79.12% | 80.87% | 78.09% | -4.18 | +10.55 | – |

Agent decisions:

1. optimize_topology chosen by slm: With moderate label skew (α = 0.5) the workers learn slowly from their few ring peers; a better topology was the largest gain in earlier runs (about +6.1 points).
1. run_nas chosen by slm: NAS is the largest expected gain left at moderate label skew (α = 0.5) (about +3.4 points in earlier runs).
1. optimize_aggregation chosen by slm: This fair run measures every search step; the aggregation sweep is the most useful one left (about +0.0 points in earlier runs at moderate label skew (α = 0.5)).
1. optimize_sync chosen by slm: This fair run measures every search step; the sync sweep is the most useful one left (about +0.0 points in earlier runs at moderate label skew (α = 0.5)).
1. run_hpo chosen by slm: This fair run measures every search step; HPO is the most useful one left (about -0.3 points in earlier runs at moderate label skew (α = 0.5)).
1. learn_topology chosen by slm: This fair run measures every search step; the learned topology (APG) is the most useful one left (about +2.3 points in earlier runs at moderate label skew (α = 0.5)).
1. finish_workflow chosen by rule: No further step is available.

Model left on every worker: Measurement (worker1), global val 86.44%, test 85.48%, installed.
