# Agentic end-to-end supervisor runs: MNIST, 3 seeds

Generated 2026-11-30 13:50 UTC by `scripts/paper_campaign.py`.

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
| dataset_split | dirichlet_a05 |
| rounds | 5 |
| local_epochs | 3 |
| measure_each_step | True |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 94.35% ± 1.67 |
| Best model test accuracy | 98.37% ± 0.42 |
| Pruned model test accuracy | 98.45% ± 0.42 |
| Model installed on the workers at the end (test) | 98.59% ± 0.34 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 96.30% | APG learned topology | learned | 22,682 | 98.38% ± 0.30% | 98.03% (11,065) | 7 / 1 / 0 | 1.10 h |
| 17 | completed | 92.22% | Pruning + fine-tune | learned | 64,240 | 98.87% ± 0.14% | 98.87% (64,240) | 7 / 1 / 0 | 1.15 h |
| 42 | completed | 94.53% | APG learned topology | learned | 32,794 | 97.85% ± 0.63% | n/a | 6 / 1 / 0 | 1.33 h |

### Seed 2026 (run `d9fc78bb-de9b-4422-9a51-0ef531ee1d36`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 95.60% | 96.30% ± 2.00% | 97.63% |
| Topology sweep | completed | directed_ring |  |  |  |  |  |
| Measurement | completed | directed_ring | baseline | 32,794 | 95.88% | 96.47% ± 1.46% | 97.97% |
| NAS | completed |  | nas-d3-w16x16x32-k5-conv-h64-drop20 | 22,682 |  |  |  |
| Measurement | completed | directed_ring | nas-d3-w16x16x32-k5-conv-h64-drop20 | 22,682 | 95.73% | 96.30% ± 1.81% | 97.79% |
| Aggregation sweep | completed | directed_ring |  |  |  |  |  |
| Measurement | completed | directed_ring | nas-d3-w16x16x32-k5-conv-h64-drop20 | 22,682 | 95.25% | 95.84% ± 1.67% | 97.85% |
| Synchronization sweep | completed | directed_ring |  |  |  |  |  |
| Measurement | completed | directed_ring | nas-d3-w16x16x32-k5-conv-h64-drop20 | 22,682 | 96.30% | 96.94% ± 0.81% | 98.11% |
| HPO | completed |  | hpo-adam-lr1e-3-bs64 | 22,682 |  |  |  |
| Measurement | completed | directed_ring | hpo-adam-lr1e-3-bs64 | 22,682 | 95.61% | 96.18% ± 1.29% | 97.89% |
| APG learned topology | completed | learned | nas-d3-w16x16x32-k5-conv-h64-drop20 | 22,682 | 97.90% | 98.38% ± 0.30% | 98.63% |
| Pruning + fine-tune | completed | learned | nas-d3-w16x16x32-k5-conv-h64-drop20-pruned30 | 11,065 | 97.63% | 98.03% ± 0.62% | 98.63% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 95.60% | 91.17% | 96.30% | 91.16% | – | – | – |
| Topology sweep | topology directed_ring | 95.88% | 91.97% | 96.47% | 92.91% | +0.28 | +0.28 | yes |
| NAS | architecture nas-d3-w16x16x32-k5-conv-h64-drop20 (22682 params) | 95.73% | 91.08% | 96.30% | 91.92% | -0.15 | +0.13 | yes |
| Aggregation sweep | aggregation fedavg | 95.25% | 91.95% | 95.84% | 92.81% | -0.48 | -0.35 | no (reverted) |
| Synchronization sweep | sync semi_sync | 96.30% | 94.97% | 96.94% | 95.30% | +1.05 | +0.70 | yes |
| HPO | lr 0.001, batch 64 | 95.61% | 93.63% | 96.18% | 94.32% | -0.70 | +0.01 | no (reverted) |
| APG learned topology | learned (APG) topology | 97.90% | 97.43% | 98.38% | 98.00% | +2.30 | +2.30 | – |
| Pruning + fine-tune | 30% channels pruned (11065 params) | 97.63% | 96.78% | 98.03% | 97.14% | -0.27 | +2.03 | – |

Agent decisions:

1. optimize_topology chosen by slm: With moderate label skew (α = 0.5) the workers learn slowly from their few ring peers; a better topology was the largest gain in earlier runs (about +6.1 points).
1. run_nas chosen by slm: NAS is the largest expected gain left at moderate label skew (α = 0.5) (about +3.4 points in earlier runs).
1. optimize_aggregation chosen by slm: This fair run measures every search step; the aggregation sweep is the most useful one left (about +0.0 points in earlier runs at moderate label skew (α = 0.5)).
1. optimize_sync chosen by slm: This fair run measures every search step; the sync sweep is the most useful one left (about +0.0 points in earlier runs at moderate label skew (α = 0.5)).
1. run_hpo chosen by slm: This fair run measures every search step; HPO is the most useful one left (about -0.3 points in earlier runs at moderate label skew (α = 0.5)).
1. learn_topology chosen by slm: This fair run measures every search step; the learned topology (APG) is the most useful one left (about +2.3 points in earlier runs at moderate label skew (α = 0.5)).
1. prune_model chosen by slm: With moderate label skew (α = 0.5) the best model reaches 97.9%; pruning removes the least important 30% of channels and fine-tunes it on all workers, which is the largest expected gain left in about 298 minutes.
1. finish_workflow chosen by rule: No further step is available.

Pruning attempts: 30% → 97.63% (kept).

Model left on every worker: Pruning + fine-tune (worker4), global val 98.32%, test 98.55%, installed.

### Seed 17 (run `b5aebead-56da-41b3-a800-0aaf41c6c9b9`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 91.95% | 92.22% ± 3.09% | 97.22% |
| Topology sweep | completed | bidirectional_ring |  |  |  |  |  |
| Measurement | completed | bidirectional_ring | baseline | 32,794 | 94.63% | 94.78% ± 2.95% | 97.67% |
| NAS | completed |  | nas-d3-w16x64x64-k5-conv-h0-drop0 | 129,770 |  |  |  |
| Measurement | completed | bidirectional_ring | nas-d3-w16x64x64-k5-conv-h0-drop0 | 129,770 | 96.31% | 96.45% ± 1.99% | 98.70% |
| Aggregation sweep | completed | bidirectional_ring |  |  |  |  |  |
| Measurement | completed | bidirectional_ring | nas-d3-w16x64x64-k5-conv-h0-drop0 | 129,770 | 96.68% | 96.83% ± 1.65% | 98.80% |
| Synchronization sweep | completed | bidirectional_ring |  |  |  |  |  |
| Measurement | completed | bidirectional_ring | nas-d3-w16x64x64-k5-conv-h0-drop0 | 129,770 | 96.23% | 96.46% ± 1.72% | 98.84% |
| HPO | completed |  | hpo-adam-lr3e-3-bs32 | 129,770 |  |  |  |
| Measurement | completed | bidirectional_ring | hpo-adam-lr3e-3-bs32 | 129,770 | 95.76% | 95.81% ± 2.40% | 98.65% |
| APG learned topology | completed | learned | nas-d3-w16x64x64-k5-conv-h0-drop0 | 129,770 | 98.39% | 98.53% ± 0.18% | 98.90% |
| Pruning + fine-tune | completed | learned | nas-d3-w16x64x64-k5-conv-h0-drop0-pruned30 | 64,240 | 98.79% | 98.87% ± 0.14% | 98.98% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 91.95% | 86.36% | 92.22% | 86.30% | – | – | – |
| Topology sweep | topology bidirectional_ring | 94.63% | 89.56% | 94.78% | 89.42% | +2.68 | +2.68 | yes |
| NAS | architecture nas-d3-w16x64x64-k5-conv-h0-drop0 (129770 params) | 96.31% | 91.98% | 96.45% | 92.02% | +1.68 | +4.35 | yes |
| Aggregation sweep | aggregation fedavg | 96.68% | 93.25% | 96.83% | 93.22% | +0.38 | +4.73 | yes |
| Synchronization sweep | sync sync | 96.23% | 92.47% | 96.46% | 92.91% | -0.45 | +4.28 | yes |
| HPO | lr 0.003, batch 32 | 95.76% | 90.35% | 95.81% | 90.67% | -0.48 | +3.80 | no (reverted) |
| APG learned topology | learned (APG) topology | 98.39% | 97.93% | 98.53% | 98.22% | +2.63 | +6.43 | – |
| Pruning + fine-tune | 30% channels pruned (64240 params) | 98.79% | 98.58% | 98.87% | 98.64% | +0.40 | +6.84 | – |

Agent decisions:

1. optimize_topology chosen by slm: With moderate label skew (α = 0.5) the workers learn slowly from their few ring peers; a better topology was the largest gain in earlier runs (about +6.1 points).
1. run_nas chosen by slm: NAS is the largest expected gain left at moderate label skew (α = 0.5) (about +3.4 points in earlier runs).
1. optimize_aggregation chosen by slm: This fair run measures every search step; the aggregation sweep is the most useful one left (about +0.0 points in earlier runs at moderate label skew (α = 0.5)).
1. optimize_sync chosen by slm: This fair run measures every search step; the sync sweep is the most useful one left (about +0.0 points in earlier runs at moderate label skew (α = 0.5)).
1. run_hpo chosen by slm: This fair run measures every search step; HPO is the most useful one left (about -0.3 points in earlier runs at moderate label skew (α = 0.5)).
1. learn_topology chosen by slm: This fair run measures every search step; the learned topology (APG) is the most useful one left (about +2.3 points in earlier runs at moderate label skew (α = 0.5)).
1. prune_model chosen by slm: With moderate label skew (α = 0.5) the best model reaches 98.4%; compressing it by 30% is the largest expected gain left in about 294 minutes.
1. finish_workflow chosen by rule: No further step is available.

Pruning attempts: 30% → 98.79% (kept).

Model left on every worker: Pruning + fine-tune (worker6), global val 98.90%, test 99.02%, installed.

### Seed 42 (run `a99fe3b4-2bfa-47cd-9dd7-29f215d0b8c4`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 94.26% | 94.53% ± 4.94% | 94.37% |
| Topology sweep | completed | directed_ring |  |  |  |  |  |
| Measurement | completed | directed_ring | baseline | 32,794 | 92.79% | 92.97% ± 4.76% | 94.34% |
| NAS | completed |  | seed-baseline | 32,794 |  |  |  |
| Measurement | completed | directed_ring | seed-baseline | 32,794 | 95.24% | 95.43% ± 2.17% | 96.56% |
| Aggregation sweep | completed | directed_ring |  |  |  |  |  |
| Measurement | completed | directed_ring | seed-baseline | 32,794 | 95.44% | 95.64% ± 2.18% | 96.62% |
| Synchronization sweep | completed | directed_ring |  |  |  |  |  |
| Measurement | completed | directed_ring | seed-baseline | 32,794 | 95.36% | 95.67% ± 2.39% | 95.89% |
| HPO | completed |  | hpo-adam-lr1e-3-bs32 | 32,794 |  |  |  |
| Measurement | completed | directed_ring | hpo-adam-lr1e-3-bs32 | 32,794 | 94.78% | 95.20% ± 2.03% | 95.38% |
| APG learned topology | completed | learned | seed-baseline | 32,794 | 97.83% | 97.85% ± 0.63% | 98.38% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 94.26% | 81.63% | 94.53% | 82.31% | – | – | – |
| Topology sweep | topology directed_ring | 92.79% | 81.85% | 92.97% | 82.42% | -1.47 | -1.47 | no (reverted) |
| NAS | architecture seed-baseline (32794 params) | 95.24% | 91.18% | 95.43% | 91.59% | +2.45 | +0.98 | yes |
| Aggregation sweep | aggregation trimmed_mean | 95.44% | 91.50% | 95.64% | 91.61% | +0.20 | +1.18 | yes |
| Synchronization sweep | sync sync | 95.36% | 91.63% | 95.67% | 91.33% | -0.07 | +1.10 | yes |
| HPO | lr 0.001, batch 32 | 94.78% | 90.48% | 95.20% | 91.58% | -0.58 | +0.52 | no (reverted) |
| APG learned topology | learned (APG) topology | 97.83% | 96.38% | 97.85% | 96.29% | +3.05 | +3.57 | – |

Agent decisions:

1. optimize_topology chosen by slm: With moderate label skew (α = 0.5) the workers learn slowly from their few ring peers; a better topology was the largest gain in earlier runs (about +6.1 points).
1. run_nas chosen by slm: NAS is the largest expected gain left at moderate label skew (α = 0.5) (about +2.3 points in earlier runs).
1. optimize_aggregation chosen by slm: This fair run measures every search step; the aggregation sweep is the most useful one left (about +0.0 points in earlier runs at moderate label skew (α = 0.5)).
1. optimize_sync chosen by slm: This fair run measures every search step; the sync sweep is the most useful one left (about -0.3 points in earlier runs at moderate label skew (α = 0.5)).
1. run_hpo chosen by slm: This fair run measures every search step; HPO is the most useful one left (about -0.3 points in earlier runs at moderate label skew (α = 0.5)).
1. learn_topology chosen by slm: This fair run measures every search step; the learned topology (APG) is the most useful one left (about +2.3 points in earlier runs at moderate label skew (α = 0.5)).
1. finish_workflow chosen by rule: No further step is available.

Model left on every worker: APG learned topology (worker2), global val 98.32%, test 98.19%, installed.
