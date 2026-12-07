# Agentic end-to-end supervisor runs: FEMNIST, 2 seeds

Generated 2026-12-07 03:47 UTC by `scripts/paper_campaign.py`.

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
| max_experiments | 7 |
| time_budget_minutes | 720 |
| dataset_split | dirichlet_a05 |
| rounds | 15 |
| local_epochs | 5 |
| measure_each_step | True |
| decision_policy | greedy |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 69.57% ± 0.42 |
| Best model test accuracy | 83.36% ± 0.22 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 83.36% ± 0.22 |
| Target met (seeds) | 0 / 2 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 42 | completed | 69.16% | Measurement | mesh | 112,830 | 83.15% ± 0.00% | n/a | 0 / 1 / 0 | 1.24 h |
| 17 | completed | 69.99% | Measurement | mesh | 133,150 | 83.58% ± 0.00% | n/a | 0 / 1 / 0 | 1.19 h |

### Seed 42 (run `6598e838-8208-46ee-83d5-ef8f7a398a77`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 69.54% | 69.16% ± 3.32% | 77.82% |
| Topology sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | baseline | 35,518 | 81.70% | 81.75% ± 0.00% | 80.73% |
| NAS | completed |  | nas-d2-w64x64-k5-conv-h64-drop35 | 112,830 |  |  |  |
| Measurement | completed | mesh | nas-d2-w64x64-k5-conv-h64-drop35 | 112,830 | 83.16% | 83.15% ± 0.00% | 83.17% |
| Aggregation sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | nas-d2-w64x64-k5-conv-h64-drop35 | 112,830 | 82.91% | 82.98% ± 0.00% | 82.69% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 69.54% | 61.74% | 69.16% | 61.68% | – | – | – |
| Topology sweep | topology mesh | 81.70% | 81.70% | 81.75% | 81.75% | +12.15 | +12.15 | yes |
| NAS | architecture nas-d2-w64x64-k5-conv-h64-drop35 (112830 params) | 83.16% | 83.16% | 83.15% | 83.15% | +1.47 | +13.62 | yes |
| Aggregation sweep | aggregation uniform | 82.91% | 82.91% | 82.98% | 82.98% | -0.25 | +13.37 | yes |

Agent decisions:

1. optimize_topology chosen by policy_greedy: Greedy by mean measured gain: optimize_topology (+6.12 points).
1. run_nas chosen by policy_greedy: Greedy by mean measured gain: run_nas (+3.35 points).
1. optimize_aggregation chosen by policy_greedy: Greedy by mean measured gain: optimize_aggregation (-0.01 points).
1. finish_workflow chosen by rule: No further step is available.

Model left on every worker: Measurement (worker1), global val 83.16%, test 83.15%, installed.

### Seed 17 (run `b98ff16b-2d27-4546-aa0e-f586c28fabb2`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 70.18% | 69.99% ± 2.13% | 75.82% |
| Topology sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | baseline | 35,518 | 79.68% | 79.33% ± 0.00% | 78.51% |
| NAS | completed |  | nas-d3-w16x64x64-k5-conv-h0-drop35 | 133,150 |  |  |  |
| Measurement | completed | mesh | nas-d3-w16x64x64-k5-conv-h0-drop35 | 133,150 | 83.11% | 83.37% ± 0.00% | 82.68% |
| Aggregation sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | nas-d3-w16x64x64-k5-conv-h0-drop35 | 133,150 | 83.75% | 83.58% ± 0.00% | 83.16% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 70.18% | 66.74% | 69.99% | 67.14% | – | – | – |
| Topology sweep | topology mesh | 79.68% | 79.68% | 79.33% | 79.33% | +9.50 | +9.50 | yes |
| NAS | architecture nas-d3-w16x64x64-k5-conv-h0-drop35 (133150 params) | 83.11% | 83.11% | 83.37% | 83.37% | +3.43 | +12.93 | yes |
| Aggregation sweep | aggregation trimmed_mean | 83.75% | 83.75% | 83.58% | 83.58% | +0.63 | +13.57 | yes |

Agent decisions:

1. optimize_topology chosen by policy_greedy: Greedy by mean measured gain: optimize_topology (+6.12 points).
1. run_nas chosen by policy_greedy: Greedy by mean measured gain: run_nas (+3.35 points).
1. optimize_aggregation chosen by policy_greedy: Greedy by mean measured gain: optimize_aggregation (-0.01 points).
1. finish_workflow chosen by rule: No further step is available.

Model left on every worker: Measurement (worker1), global val 83.75%, test 83.58%, installed.
