# Agentic end-to-end supervisor runs: MNIST, 3 seeds

Generated 2026-12-03 11:56 UTC by `scripts/paper_campaign.py`.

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
| max_experiments | 16 |
| time_budget_minutes | 360 |
| dataset_split | dirichlet_a01 |
| rounds | 5 |
| local_epochs | 3 |
| measure_each_step | True |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 53.03% ± 5.96 |
| Best model test accuracy | 88.02% ± 8.45 |
| Pruned model test accuracy | 79.58% |
| Model installed on the workers at the end (test) | 91.48% ± 4.99 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 58.74% | Measurement | mesh | 22,682 | 96.47% ± 0.00% | n/a | 6 / 1 / 0 | 1.01 h |
| 17 | completed | 44.81% | Pruning + fine-tune | learned | 64,240 | 79.58% ± 3.58% | 79.58% (64,240) | 7 / 1 / 0 | 1.09 h |
| 42 | completed | 55.55% | Measurement | mesh | 32,794 | n/a ± n/a | n/a | 6 / 1 / 0 | 1.80 h |

### Seed 2026 (run `a97a4711-cd75-464a-ab8a-315cdd229a88`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 58.22% | 58.74% ± 7.76% | 69.21% |
| Topology sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | baseline | 32,794 | 95.10% | 95.94% ± 0.00% | 95.55% |
| NAS | completed |  | nas-d3-w16x16x32-k5-conv-h64-drop20 | 22,682 |  |  |  |
| Measurement | completed | mesh | nas-d3-w16x16x32-k5-conv-h64-drop20 | 22,682 | 95.03% | 95.62% ± 0.00% | 95.82% |
| Aggregation sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | nas-d3-w16x16x32-k5-conv-h64-drop20 | 22,682 | 95.92% | 96.47% ± 0.00% | 96.43% |
| Synchronization sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | nas-d3-w16x16x32-k5-conv-h64-drop20 | 22,682 | 94.73% | 95.22% ± 0.00% | 95.29% |
| HPO | completed |  | hpo-adam-lr3e-4-bs32 | 22,682 |  |  |  |
| Measurement | completed | mesh | hpo-adam-lr3e-4-bs32 | 22,682 | 93.28% | 93.71% ± 0.00% | 93.37% |
| APG learned topology | completed | learned | nas-d3-w16x16x32-k5-conv-h64-drop20 | 22,682 | 80.31% | 80.98% ± 7.84% | 94.28% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 58.22% | 45.82% | 58.74% | 46.35% | – | – | – |
| Topology sweep | topology mesh | 95.10% | 95.10% | 95.94% | 95.94% | +36.88 | +36.88 | yes |
| NAS | architecture nas-d3-w16x16x32-k5-conv-h64-drop20 (22682 params) | 95.03% | 95.03% | 95.62% | 95.62% | -0.07 | +36.81 | yes |
| Aggregation sweep | aggregation fedavg | 95.92% | 95.92% | 96.47% | 96.47% | +0.88 | +37.70 | yes |
| Synchronization sweep | sync semi_sync | 94.73% | 94.73% | 95.22% | 95.22% | -1.18 | +36.51 | no (reverted) |
| HPO | lr 0.0003, batch 32 | 93.28% | 93.28% | 93.71% | 93.71% | -1.45 | +35.06 | no (reverted) |
| APG learned topology | learned (APG) topology | 80.31% | 65.91% | 80.98% | 66.18% | -12.98 | +22.09 | – |

Agent decisions:

1. optimize_topology chosen by slm: With strong label skew (α = 0.1) the workers learn slowly from their few ring peers; a better topology was the largest gain in earlier runs (about +24.5 points).
1. run_nas chosen by slm: NAS is the largest expected gain left at strong label skew (α = 0.1) (about +6.0 points in earlier runs).
1. optimize_aggregation chosen by slm: This fair run measures every search step; the aggregation sweep is the most useful one left (about +0.7 points in earlier runs at strong label skew (α = 0.1)).
1. optimize_sync chosen by slm: This fair run measures every search step; the sync sweep is the most useful one left (about +0.0 points in earlier runs at strong label skew (α = 0.1)).
1. run_hpo chosen by slm: This fair run measures every search step; HPO is the most useful one left (about -2.3 points in earlier runs at strong label skew (α = 0.1)).
1. learn_topology chosen by slm: This fair run measures every search step; the learned topology (APG) is the most useful one left (about +2.3 points in earlier runs at strong label skew (α = 0.1)).
1. finish_workflow chosen by rule: No further step is available.

Model left on every worker: Measurement (worker1), global val 95.92%, test 96.47%, installed.

### Seed 17 (run `7e6520b5-f16f-4296-a886-430c033e6266`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 44.57% | 44.81% ± 6.33% | 63.92% |
| Topology sweep | completed | directed_ring |  |  |  |  |  |
| Measurement | completed | directed_ring | baseline | 32,794 | 45.73% | 45.88% ± 7.21% | 62.43% |
| NAS | completed |  | nas-d3-w16x64x64-k5-conv-h0-drop35 | 129,770 |  |  |  |
| Measurement | completed | directed_ring | nas-d3-w16x64x64-k5-conv-h0-drop35 | 129,770 | 52.61% | 52.60% ± 6.71% | 74.76% |
| Aggregation sweep | completed | directed_ring |  |  |  |  |  |
| Measurement | completed | directed_ring | nas-d3-w16x64x64-k5-conv-h0-drop35 | 129,770 | 51.99% | 52.03% ± 5.60% | 68.66% |
| Synchronization sweep | completed | directed_ring |  |  |  |  |  |
| Measurement | completed | directed_ring | nas-d3-w16x64x64-k5-conv-h0-drop35 | 129,770 | 49.68% | 49.70% ± 6.22% | 89.42% |
| HPO | completed |  | hpo-adam-lr1e-3-bs64 | 129,770 |  |  |  |
| Measurement | completed | directed_ring | hpo-adam-lr1e-3-bs64 | 129,770 | 52.01% | 52.17% ± 6.97% | 76.00% |
| APG learned topology | completed | learned | nas-d3-w16x64x64-k5-conv-h0-drop35 | 129,770 | 70.24% | 70.29% ± 7.81% | 95.17% |
| Pruning + fine-tune | completed | learned | nas-d3-w16x64x64-k5-conv-h0-drop35-pruned30 | 64,240 | 79.56% | 79.58% ± 3.58% | 97.51% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 44.57% | 37.32% | 44.81% | 37.39% | – | – | – |
| Topology sweep | topology directed_ring | 45.73% | 36.49% | 45.88% | 36.68% | +1.16 | +1.16 | yes |
| NAS | architecture nas-d3-w16x64x64-k5-conv-h0-drop35 (129770 params) | 52.61% | 39.91% | 52.60% | 39.98% | +6.88 | +8.04 | yes |
| Aggregation sweep | aggregation uniform | 51.99% | 45.62% | 52.03% | 45.61% | -0.62 | +7.42 | no (reverted) |
| Synchronization sweep | sync async | 49.68% | 38.16% | 49.70% | 38.05% | -2.31 | +5.10 | no (reverted) |
| HPO | lr 0.001, batch 64 | 52.01% | 39.01% | 52.17% | 38.96% | +2.33 | +7.43 | no (reverted) |
| APG learned topology | learned (APG) topology | 70.24% | 53.26% | 70.29% | 53.42% | +18.23 | +25.66 | – |
| Pruning + fine-tune | 30% channels pruned (64240 params) | 79.56% | 75.50% | 79.58% | 75.38% | +9.32 | +34.99 | – |

Agent decisions:

1. optimize_topology chosen by slm: With strong label skew (α = 0.1) the workers learn slowly from their few ring peers; a better topology was the largest gain in earlier runs (about +24.5 points).
1. run_nas chosen by slm: NAS is the largest expected gain left at strong label skew (α = 0.1) (about +6.0 points in earlier runs).
1. optimize_aggregation chosen by slm: This fair run measures every search step; the aggregation sweep is the most useful one left (about +0.7 points in earlier runs at strong label skew (α = 0.1)).
1. optimize_sync chosen by slm: This fair run measures every search step; the sync sweep is the most useful one left (about +0.0 points in earlier runs at strong label skew (α = 0.1)).
1. run_hpo chosen by slm: This fair run measures every search step; HPO is the most useful one left (about -1.2 points in earlier runs at strong label skew (α = 0.1)).
1. learn_topology chosen by slm: This fair run measures every search step; the learned topology (APG) is the most useful one left (about +2.3 points in earlier runs at strong label skew (α = 0.1)).
1. prune_model chosen by slm: With strong label skew (α = 0.1) the best model reaches 70.2%; compressing it by 30% is the largest expected gain left (about +6 points in earlier runs).
1. finish_workflow chosen by rule: No further step is available.

Pruning attempts: 30% → 79.56% (kept).

Model left on every worker: Pruning + fine-tune (worker3), global val 86.38%, test 86.50%, installed.

### Seed 42 (run `04226f4c-de20-4e60-ae7e-a1bf49f45a29`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 55.47% | 55.55% ± 6.40% | 78.80% |
| Topology sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | baseline | 32,794 | 87.58% | 87.28% ± 0.00% | 87.64% |
| NAS | completed |  | seed-baseline | 32,794 |  |  |  |
| Measurement | completed | mesh | seed-baseline | 32,794 | 91.96% |  | 91.96% |
| Aggregation sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | seed-baseline | 32,794 | 82.81% | 82.09% ± 0.00% | 88.52% |
| Synchronization sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | seed-baseline | 32,794 | 90.06% | 90.81% ± 0.00% | 89.34% |
| HPO | completed |  | hpo-adam-lr3e-4-bs32 | 32,794 |  |  |  |
| Measurement | completed | mesh | hpo-adam-lr3e-4-bs32 | 32,794 | 85.58% | 85.60% ± 0.00% | 84.69% |
| APG learned topology | completed | learned | seed-baseline | 32,794 | 59.74% | 59.65% ± 3.99% | 78.73% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 55.47% | 38.94% | 55.55% | 38.87% | – | – | – |
| Topology sweep | topology mesh | 87.58% | 87.58% | 87.28% | 87.28% | +32.12 | +32.12 | yes |
| NAS | architecture seed-baseline (32794 params) | 91.96% | n/a | n/a | n/a | +4.38 | +36.50 | yes |
| Aggregation sweep | aggregation metropolis | 82.81% | 82.81% | 82.09% | 82.09% | -9.15 | +27.35 | no (reverted) |
| Synchronization sweep | sync sync | 90.06% | 90.06% | 90.81% | 90.81% | +7.25 | +34.60 | no (reverted) |
| HPO | lr 0.0003, batch 32 | 85.58% | 85.58% | 85.60% | 85.60% | -4.48 | +30.12 | no (reverted) |
| APG learned topology | learned (APG) topology | 59.74% | 52.11% | 59.65% | 52.26% | -25.84 | +4.27 | – |

Agent decisions:

1. optimize_topology chosen by slm: With strong label skew (α = 0.1) the workers learn slowly from their few ring peers; a better topology was the largest gain in earlier runs (about +24.5 points).
1. run_nas chosen by slm: NAS is the largest expected gain left at strong label skew (α = 0.1) (about +6.0 points in earlier runs).
1. optimize_aggregation chosen by slm: This fair run measures every search step; the aggregation sweep is the most useful one left (about +0.7 points in earlier runs at strong label skew (α = 0.1)).
1. optimize_sync chosen by slm: This fair run measures every search step; the sync sweep is the most useful one left (about +0.0 points in earlier runs at strong label skew (α = 0.1)).
1. run_hpo chosen by slm: HPO is the largest expected gain left at strong label skew (α = 0.1) (about +6.0 points in earlier runs).
1. learn_topology chosen by slm: This fair run measures every search step; the learned topology (APG) is the most useful one left (about +2.3 points in earlier runs at strong label skew (α = 0.1)).
1. finish_workflow chosen by rule: No further step is available.

Model left on every worker: Measurement (worker2), global val n/a, test n/a, installed.
