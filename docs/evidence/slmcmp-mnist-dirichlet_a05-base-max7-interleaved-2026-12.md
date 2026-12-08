# Agentic end-to-end supervisor runs: MNIST, 3 seeds

Generated 2026-12-08 12:35 UTC by `scripts/paper_campaign.py`.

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
| decision_policy | slm |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 93.69% ± 1.29 |
| Best model test accuracy | 98.89% ± 0.09 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 98.89% ± 0.09 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 95.05% | Measurement | mesh | 22,682 | 98.88% ± 0.00% | n/a | 3 / 1 / 0 | 0.76 h |
| 17 | completed | 91.96% | Measurement | mesh | 129,770 | 99.01% ± 0.00% | n/a | 3 / 1 / 0 | 0.79 h |
| 42 | completed | 94.06% | Measurement | mesh | 32,794 | 98.79% ± 0.00% | n/a | 3 / 1 / 0 | 1.29 h |

### Seed 2026 (run `941d43f5-d8b9-4515-80ec-3a80c4764b36`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 94.35% | 95.05% ± 1.84% | 97.70% |
| NAS | completed |  | nas-d3-w16x16x32-k5-conv-h64-drop20 | 22,682 |  |  |  |
| Measurement | completed | directed_ring | nas-d3-w16x16x32-k5-conv-h64-drop20 | 22,682 | 96.26% | 96.98% ± 1.17% | 98.13% |
| Topology sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | nas-d3-w16x16x32-k5-conv-h64-drop20 | 22,682 | 98.25% | 98.76% ± 0.00% | 98.59% |
| Synchronization sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | nas-d3-w16x16x32-k5-conv-h64-drop20 | 22,682 | 98.32% | 98.88% ± 0.00% | 98.37% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 94.35% | 90.70% | 95.05% | 91.32% | – | – | – |
| NAS | architecture nas-d3-w16x16x32-k5-conv-h64-drop20 (22682 params) | 96.26% | 93.18% | 96.98% | 94.13% | +1.92 | +1.92 | yes |
| Topology sweep | topology mesh | 98.25% | 98.25% | 98.76% | 98.76% | +1.99 | +3.90 | yes |
| Synchronization sweep | sync semi_sync | 98.32% | 98.32% | 98.88% | 98.88% | +0.07 | +3.97 | yes |

Agent decisions:

1. run_nas chosen by slm: Search for a better CNN architecture on worker data to improve validation accuracy from 0.943 to target 0.995.
1. optimize_topology chosen by slm: Improve accuracy on non-IID Dirichlet data with 8 workers; current directed_ring achieved 0.96264, need to reach 0.995 target within 334 minutes and 4 experiments.
1. optimize_sync chosen by slm: Select the best synchronization mode (sync, semi_sync, async) to handle slow peers and maximize validation accuracy on non-IID data with 322 minutes remaining.
1. finish_workflow chosen by rule: No further step is available.

Model left on every worker: Measurement (worker1), global val 98.32%, test 98.88%, installed.

### Seed 17 (run `1c7eb44a-cdc4-4890-957e-7e3f1fbabdd5`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 91.74% | 91.96% ± 3.50% | 96.94% |
| NAS | completed |  | nas-d3-w16x64x64-k5-conv-h0-drop0 | 129,770 |  |  |  |
| Measurement | completed | directed_ring | nas-d3-w16x64x64-k5-conv-h0-drop0 | 129,770 | 95.09% | 95.25% ± 2.25% | 98.69% |
| Topology sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | nas-d3-w16x64x64-k5-conv-h0-drop0 | 129,770 | 99.00% | 99.10% ± 0.00% | 99.04% |
| Aggregation sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | nas-d3-w16x64x64-k5-conv-h0-drop0 | 129,770 | 99.08% | 99.01% ± 0.00% | 98.98% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 91.74% | 87.85% | 91.96% | 87.73% | – | – | – |
| NAS | architecture nas-d3-w16x64x64-k5-conv-h0-drop0 (129770 params) | 95.09% | 91.70% | 95.25% | 91.63% | +3.35 | +3.35 | yes |
| Topology sweep | topology mesh | 99.00% | 99.00% | 99.10% | 99.10% | +3.91 | +7.26 | yes |
| Aggregation sweep | aggregation fedavg | 99.08% | 99.08% | 99.01% | 99.01% | +0.08 | +7.34 | yes |

Agent decisions:

1. run_nas chosen by slm: Search a better small CNN on every worker's own data and validation split to improve baseline accuracy from 0.9174 towards target 0.995.
1. optimize_topology chosen by slm: Improve accuracy on non-IID Dirichlet data with 8 workers; current directed_ring achieved 0.9509, target is 0.995
1. optimize_aggregation chosen by slm: Workers' models may disagree on non-IID Dirichlet data; need to find best aggregation rule (fedavg, uniform, metropolis, trimmed_mean) for mesh topology to maximize validation accuracy toward 0.995 target.
1. finish_workflow chosen by rule: No further step is available.

Model left on every worker: Measurement (worker1), global val 99.08%, test 99.01%, installed.

### Seed 42 (run `ad0fd277-100d-401e-b690-ebac4ca87484`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 93.76% | 94.06% ± 4.45% | 94.89% |
| NAS | completed |  | seed-baseline | 32,794 |  |  |  |
| Measurement | completed | directed_ring | seed-baseline | 32,794 | 94.91% | 95.20% ± 2.61% | 95.64% |
| Topology sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | seed-baseline | 32,794 | 98.65% | 98.79% ± 0.00% | 98.72% |
| Aggregation sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | seed-baseline | 32,794 | 98.48% | 98.42% ± 0.00% | 98.38% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 93.76% | 83.35% | 94.06% | 84.63% | – | – | – |
| NAS | architecture seed-baseline (32794 params) | 94.91% | 90.47% | 95.20% | 90.93% | +1.15 | +1.15 | yes |
| Topology sweep | topology mesh | 98.65% | 98.65% | 98.79% | 98.79% | +3.74 | +4.89 | yes |
| Aggregation sweep | aggregation trimmed_mean | 98.48% | 98.48% | 98.42% | 98.42% | -0.17 | +4.72 | yes |

Agent decisions:

1. run_nas chosen by slm: Search a better small CNN on every worker's own data and validation split since baseline accuracy (0.9376) is far from target (0.995) and NAS may find a more effective architecture.
1. optimize_topology chosen by slm: Improve accuracy on non-IID Dirichlet data with 331 minutes remaining and 4 experiments left.
1. optimize_aggregation chosen by slm: Workers' models may disagree on non-IID Dirichlet data; need to find best aggregation rule (fedavg, uniform, metropolis, trimmed_mean) to maximize validation accuracy before final training.
1. finish_workflow chosen by rule: No further step is available.

Model left on every worker: Measurement (worker1), global val 98.65%, test 98.79%, installed.
