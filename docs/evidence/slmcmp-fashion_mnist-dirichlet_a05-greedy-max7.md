# Agentic end-to-end supervisor runs: FASHION_MNIST, 3 seeds

Generated 2026-12-06 22:39 UTC by `scripts/paper_campaign.py`.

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
| decision_policy | greedy |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 78.28% ± 1.82 |
| Best model test accuracy | 88.87% ± 1.86 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 88.87% ± 1.86 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 78.76% | Measurement | mesh | 22,682 | 89.60% ± 0.00% | n/a | 0 / 1 / 0 | 1.05 h |
| 17 | completed | 80.23% | Measurement | mesh | 129,770 | 90.70% ± 0.00% | n/a | 0 / 1 / 0 | 0.83 h |
| 42 | completed | 75.85% | Measurement | mesh | 28,810 | 86.32% ± 0.00% | n/a | 0 / 1 / 0 | 0.85 h |

### Seed 2026 (run `ce00f244-d550-4ac6-b8f5-a3e88499ac3e`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 78.78% | 78.76% ± 3.28% | 85.60% |
| Topology sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | baseline | 28,810 | 89.08% | 88.81% ± 0.00% | 88.56% |
| NAS | completed |  | nas-d3-w16x16x32-k5-conv-h64-drop20 | 22,682 |  |  |  |
| Measurement | completed | mesh | nas-d3-w16x16x32-k5-conv-h64-drop20 | 22,682 | 89.98% | 89.32% ± 0.00% | 90.22% |
| Aggregation sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | nas-d3-w16x16x32-k5-conv-h64-drop20 | 22,682 | 90.03% | 89.60% ± 0.00% | 89.69% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 78.78% | 72.93% | 78.76% | 72.91% | – | – | – |
| Topology sweep | topology mesh | 89.08% | 89.08% | 88.81% | 88.81% | +10.30 | +10.30 | yes |
| NAS | architecture nas-d3-w16x16x32-k5-conv-h64-drop20 (22682 params) | 89.98% | 89.98% | 89.32% | 89.32% | +0.90 | +11.20 | yes |
| Aggregation sweep | aggregation trimmed_mean | 90.03% | 90.03% | 89.60% | 89.60% | +0.05 | +11.25 | yes |

Agent decisions:

1. optimize_topology chosen by policy_greedy: Greedy by mean measured gain: optimize_topology (+6.12 points).
1. run_nas chosen by policy_greedy: Greedy by mean measured gain: run_nas (+3.35 points).
1. optimize_aggregation chosen by policy_greedy: Greedy by mean measured gain: optimize_aggregation (-0.01 points).
1. finish_workflow chosen by rule: No further step is available.

Model left on every worker: Measurement (worker1), global val 90.03%, test 89.60%, installed.

### Seed 17 (run `3090ef89-48e7-43d6-98ec-cb46686733d5`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 80.88% | 80.23% ± 2.54% | 82.28% |
| Topology sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | baseline | 28,810 | 88.93% | 88.01% ± 0.00% | 88.88% |
| NAS | completed |  | nas-d3-w16x64x64-k5-conv-h0-drop35 | 129,770 |  |  |  |
| Measurement | completed | mesh | nas-d3-w16x64x64-k5-conv-h0-drop35 | 129,770 | 91.82% | 90.70% ± 0.00% | 91.60% |
| Aggregation sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | nas-d3-w16x64x64-k5-conv-h0-drop35 | 129,770 | 91.43% | 91.04% ± 0.00% | 91.43% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 80.88% | 77.03% | 80.23% | 77.08% | – | – | – |
| Topology sweep | topology mesh | 88.93% | 88.93% | 88.01% | 88.01% | +8.05 | +8.05 | yes |
| NAS | architecture nas-d3-w16x64x64-k5-conv-h0-drop35 (129770 params) | 91.82% | 91.82% | 90.70% | 90.70% | +2.88 | +10.94 | yes |
| Aggregation sweep | aggregation uniform | 91.43% | 91.43% | 91.04% | 91.04% | -0.38 | +10.55 | yes |

Agent decisions:

1. optimize_topology chosen by policy_greedy: Greedy by mean measured gain: optimize_topology (+6.12 points).
1. run_nas chosen by policy_greedy: Greedy by mean measured gain: run_nas (+3.35 points).
1. optimize_aggregation chosen by policy_greedy: Greedy by mean measured gain: optimize_aggregation (-0.01 points).
1. finish_workflow chosen by rule: No further step is available.

Model left on every worker: Measurement (worker1), global val 91.82%, test 90.70%, installed.

### Seed 42 (run `5550c44a-581a-4f3a-85f5-1ccabd542da8`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 76.06% | 75.85% ± 6.74% | 86.82% |
| Topology sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | baseline | 28,810 | 86.15% | 85.32% ± 0.00% | 85.84% |
| NAS | completed |  | seed-baseline | 28,810 |  |  |  |
| Measurement | completed | mesh | seed-baseline | 28,810 | 85.87% | 85.62% ± 0.00% | 86.19% |
| Aggregation sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | seed-baseline | 28,810 | 86.87% | 86.32% ± 0.00% | 87.23% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 76.06% | 62.35% | 75.85% | 62.02% | – | – | – |
| Topology sweep | topology mesh | 86.15% | 86.15% | 85.32% | 85.32% | +10.09 | +10.09 | yes |
| NAS | architecture seed-baseline (28810 params) | 85.87% | 85.87% | 85.62% | 85.62% | -0.28 | +9.80 | yes |
| Aggregation sweep | aggregation fedavg | 86.87% | 86.87% | 86.32% | 86.32% | +1.00 | +10.80 | yes |

Agent decisions:

1. optimize_topology chosen by policy_greedy: Greedy by mean measured gain: optimize_topology (+6.12 points).
1. run_nas chosen by policy_greedy: Greedy by mean measured gain: run_nas (+3.35 points).
1. optimize_aggregation chosen by policy_greedy: Greedy by mean measured gain: optimize_aggregation (-0.01 points).
1. finish_workflow chosen by rule: No further step is available.

Model left on every worker: Measurement (worker1), global val 86.87%, test 86.32%, installed.
