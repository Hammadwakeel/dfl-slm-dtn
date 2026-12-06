# Agentic end-to-end supervisor runs: CIFAR10, 3 seeds

Generated 2026-12-05 23:54 UTC by `scripts/paper_campaign.py`.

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
| dataset_split | dirichlet_a01 |
| rounds | 20 |
| local_epochs | 5 |
| measure_each_step | True |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 41.17% ± 8.26 |
| Best model test accuracy | 63.66% ± 7.79 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 63.66% ± 7.79 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 39.83% | Measurement | mesh | 187,914 | 69.64% ± 0.00% | n/a | 6 / 1 / 0 | 3.84 h |
| 17 | completed | 51.89% | Measurement | mesh | 324,394 | 68.68% ± 0.00% | n/a | 6 / 1 / 0 | 8.02 h |
| 42 | completed | 31.79% | Measurement | mesh | 95,434 | 52.66% ± 0.00% | n/a | 6 / 1 / 0 | 3.88 h |

### Seed 2026 (run `11716d83-0598-4cc9-8b07-ab69bc1459fa`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 324,394 | 39.79% | 39.83% ± 7.28% | 51.33% |
| Topology sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | baseline | 324,394 | 66.30% | 66.50% ± 0.00% | 61.31% |
| NAS | completed |  | nas-d3-w32x128x128-k3-conv-h0-drop35 | 187,914 |  |  |  |
| Measurement | completed | mesh | nas-d3-w32x128x128-k3-conv-h0-drop35 | 187,914 | 69.24% | 69.64% ± 0.00% | 69.95% |
| Aggregation sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | nas-d3-w32x128x128-k3-conv-h0-drop35 | 187,914 | 67.54% | 68.46% ± 0.00% | 73.08% |
| Synchronization sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | nas-d3-w32x128x128-k3-conv-h0-drop35 | 187,914 | 64.42% | 64.18% ± 0.00% | 62.17% |
| HPO | completed |  | hpo-adam-lr3e-3-bs32 | 187,914 |  |  |  |
| Measurement | completed | mesh | hpo-adam-lr3e-3-bs32 | 187,914 | 60.06% | 60.23% ± 0.00% | 57.63% |
| APG learned topology | completed | learned | nas-d3-w32x128x128-k3-conv-h0-drop35 | 187,914 | 52.92% | 52.86% ± 2.73% | 72.71% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 39.79% | 27.44% | 39.83% | 27.46% | – | – | – |
| Topology sweep | topology mesh | 66.30% | 66.30% | 66.50% | 66.50% | +26.51 | +26.51 | yes |
| NAS | architecture nas-d3-w32x128x128-k3-conv-h0-drop35 (187914 params) | 69.24% | 69.24% | 69.64% | 69.64% | +2.94 | +29.45 | yes |
| Aggregation sweep | aggregation uniform | 67.54% | 67.54% | 68.46% | 68.46% | -1.70 | +27.75 | no (reverted) |
| Synchronization sweep | sync semi_sync | 64.42% | 64.42% | 64.18% | 64.18% | -3.12 | +24.63 | no (reverted) |
| HPO | lr 0.003, batch 32 | 60.06% | 60.06% | 60.23% | 60.23% | -4.36 | +20.27 | no (reverted) |
| APG learned topology | learned (APG) topology | 52.92% | 49.42% | 52.86% | 49.83% | -7.14 | +13.13 | – |

Agent decisions:

1. optimize_topology chosen by slm: With strong label skew (α = 0.1) the workers learn slowly from their few ring peers; a better topology was the largest gain in earlier runs (about +24.5 points).
1. run_nas chosen by slm: NAS is the largest expected gain left at strong label skew (α = 0.1) (about +6.0 points in earlier runs).
1. optimize_aggregation chosen by slm: This fair run measures every search step; the aggregation sweep is the most useful one left (about +0.7 points in earlier runs at strong label skew (α = 0.1)).
1. optimize_sync chosen by slm: This fair run measures every search step; the sync sweep is the most useful one left (about +0.7 points in earlier runs at strong label skew (α = 0.1)).
1. run_hpo chosen by slm: This fair run measures every search step; HPO is the most useful one left (about -1.2 points in earlier runs at strong label skew (α = 0.1)).
1. learn_topology chosen by slm: This fair run measures every search step; the learned topology (APG) is the most useful one left (about +2.3 points in earlier runs at strong label skew (α = 0.1)).
1. finish_workflow chosen by rule: No further step is available.

Model left on every worker: Measurement (worker1), global val 69.24%, test 69.64%, installed.

### Seed 17 (run `c9d05cf4-3eae-4711-8aa0-edb652c6e827`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 324,394 | 52.15% | 51.89% ± 10.37% | 60.18% |
| Topology sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | baseline | 324,394 | 69.82% | 68.68% ± 0.00% | 66.89% |
| NAS | completed |  | nas-d3-w32x32x64-k3-conv-h0-drop0 | 29,802 |  |  |  |
| Measurement | completed | mesh | nas-d3-w32x32x64-k3-conv-h0-drop0 | 29,802 | 57.40% | 57.25% ± 0.00% | 52.69% |
| Aggregation sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | baseline | 324,394 | 69.44% | 69.99% ± 0.00% | 71.53% |
| Synchronization sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | baseline | 324,394 | 68.62% | 68.85% ± 0.00% | 71.09% |
| HPO | completed |  | hpo-adam-lr1e-3-bs8 | 324,394 |  |  |  |
| Measurement | completed | mesh | hpo-adam-lr1e-3-bs8 | 324,394 | 69.50% | 69.35% ± 0.00% | 71.40% |
| APG learned topology | completed | learned | hpo-adam-lr1e-3-bs8 | 324,394 | 50.95% | 51.14% ± 5.95% | 73.54% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 52.15% | 38.72% | 51.89% | 38.93% | – | – | – |
| Topology sweep | topology mesh | 69.82% | 69.82% | 68.68% | 68.68% | +17.67 | +17.67 | yes |
| NAS | architecture nas-d3-w32x32x64-k3-conv-h0-drop0 (29802 params) | 57.40% | 57.40% | 57.25% | 57.25% | -12.42 | +5.25 | no (reverted) |
| Aggregation sweep | aggregation uniform | 69.44% | 69.44% | 69.99% | 69.99% | +12.04 | +17.29 | yes |
| Synchronization sweep | sync semi_sync | 68.62% | 68.62% | 68.85% | 68.85% | -0.82 | +16.47 | no (reverted) |
| HPO | lr 0.001, batch 8 | 69.50% | 69.50% | 69.35% | 69.35% | +0.88 | +17.35 | yes |
| APG learned topology | learned (APG) topology | 50.95% | 42.88% | 51.14% | 43.00% | -18.55 | -1.20 | – |

Agent decisions:

1. optimize_topology chosen by slm: With strong label skew (α = 0.1) the workers learn slowly from their few ring peers; a better topology was the largest gain in earlier runs (about +24.5 points).
1. run_nas chosen by slm: NAS is the largest expected gain left at strong label skew (α = 0.1) (about +6.0 points in earlier runs).
1. optimize_aggregation chosen by slm: This fair run measures every search step; the aggregation sweep is the most useful one left (about +0.0 points in earlier runs at strong label skew (α = 0.1)).
1. optimize_sync chosen by slm: This fair run measures every search step; the sync sweep is the most useful one left (about +0.0 points in earlier runs at strong label skew (α = 0.1)).
1. run_hpo chosen by slm: HPO is the largest expected gain left at strong label skew (α = 0.1) (about +6.0 points in earlier runs).
1. learn_topology chosen by slm: This fair run measures every search step; the learned topology (APG) is the most useful one left (about +3.8 points in earlier runs at strong label skew (α = 0.1)).
1. finish_workflow chosen by rule: No further step is available.

Model left on every worker: Measurement (worker1), global val 69.82%, test 68.68%, installed.

### Seed 42 (run `bd31ce68-1344-4799-a658-f3727d702492`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 324,394 | 31.71% | 31.79% ± 9.53% | 36.71% |
| Topology sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | baseline | 324,394 | 52.22% | 52.97% ± 0.00% | 50.02% |
| NAS | completed |  | nas-d3-w32x64x128-k3-conv-h0-drop35 | 95,434 |  |  |  |
| Measurement | completed | mesh | nas-d3-w32x64x128-k3-conv-h0-drop35 | 95,434 | 52.80% | 52.39% ± 0.00% | 49.62% |
| Aggregation sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | nas-d3-w32x64x128-k3-conv-h0-drop35 | 95,434 | 51.44% | 51.68% ± 0.00% | 49.21% |
| Synchronization sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | nas-d3-w32x64x128-k3-conv-h0-drop35 | 95,434 | 51.24% | 51.61% ± 0.00% | 49.07% |
| HPO | completed |  | hpo-adam-lr1e-3-bs32 | 95,434 |  |  |  |
| Measurement | completed | mesh | hpo-adam-lr1e-3-bs32 | 95,434 | 53.78% | 52.66% ± 0.00% | 51.70% |
| APG learned topology | completed | learned | hpo-adam-lr1e-3-bs32 | 95,434 | 42.14% | 42.51% ± 6.73% | 47.97% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 31.71% | 10.54% | 31.79% | 10.68% | – | – | – |
| Topology sweep | topology mesh | 52.22% | 52.22% | 52.97% | 52.97% | +20.51 | +20.51 | yes |
| NAS | architecture nas-d3-w32x64x128-k3-conv-h0-drop35 (95434 params) | 52.80% | 52.80% | 52.39% | 52.39% | +0.58 | +21.09 | yes |
| Aggregation sweep | aggregation fedavg | 51.44% | 51.44% | 51.68% | 51.68% | -1.36 | +19.73 | no (reverted) |
| Synchronization sweep | sync semi_sync | 51.24% | 51.24% | 51.61% | 51.61% | -0.20 | +19.53 | no (reverted) |
| HPO | lr 0.001, batch 32 | 53.78% | 53.78% | 52.66% | 52.66% | +2.54 | +22.07 | yes |
| APG learned topology | learned (APG) topology | 42.14% | 32.50% | 42.51% | 32.68% | -11.63 | +10.43 | – |

Agent decisions:

1. optimize_topology chosen by slm: With strong label skew (α = 0.1) the workers learn slowly from their few ring peers; a better topology was the largest gain in earlier runs (about +24.5 points).
1. run_nas chosen by slm: NAS is the largest expected gain left at strong label skew (α = 0.1) (about +6.0 points in earlier runs).
1. optimize_aggregation chosen by slm: This fair run measures every search step; the aggregation sweep is the most useful one left (about +0.7 points in earlier runs at strong label skew (α = 0.1)).
1. optimize_sync chosen by slm: This fair run measures every search step; the sync sweep is the most useful one left (about +0.0 points in earlier runs at strong label skew (α = 0.1)).
1. run_hpo chosen by slm: This fair run measures every search step; HPO is the most useful one left (about -2.3 points in earlier runs at strong label skew (α = 0.1)).
1. learn_topology chosen by slm: This fair run measures every search step; the learned topology (APG) is the most useful one left (about +2.3 points in earlier runs at strong label skew (α = 0.1)).
1. finish_workflow chosen by rule: No further step is available.

Model left on every worker: Measurement (worker1), global val 53.78%, test 52.66%, installed.
