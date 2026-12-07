# Agentic end-to-end supervisor runs: MNIST, 3 seeds

Generated 2026-12-06 13:19 UTC by `scripts/paper_campaign.py`.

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
| decision_policy | greedy |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 94.57% ± 1.85 |
| Best model test accuracy | 97.02% ± 1.45 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 98.38% ± 0.44 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 96.38% | Measurement | directed_ring | 22,682 | 96.53% ± 1.43% | n/a | 0 / 1 / 0 | 0.77 h |
| 17 | completed | 92.03% | Measurement | mesh | 129,770 | 98.99% ± 0.00% | n/a | 0 / 1 / 0 | 0.79 h |
| 42 | completed | 95.29% | Measurement | directed_ring | 32,794 | 95.54% ± 2.36% | n/a | 0 / 1 / 0 | 0.88 h |

### Seed 2026 (run `ea3cd326-6641-4fd9-9a2a-8fcffbf5d6c1`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 95.73% | 96.38% ± 0.96% | 97.60% |
| Topology sweep | completed | directed_ring |  |  |  |  |  |
| Measurement | completed | directed_ring | baseline | 32,794 | 95.24% | 95.73% ± 1.64% | 97.87% |
| NAS | completed |  | nas-d3-w16x16x32-k5-conv-h64-drop20 | 22,682 |  |  |  |
| Measurement | completed | directed_ring | nas-d3-w16x16x32-k5-conv-h64-drop20 | 22,682 | 95.64% | 96.24% ± 1.38% | 97.91% |
| Aggregation sweep | completed | directed_ring |  |  |  |  |  |
| Measurement | completed | directed_ring | nas-d3-w16x16x32-k5-conv-h64-drop20 | 22,682 | 95.87% | 96.53% ± 1.43% | 98.08% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 95.73% | 93.38% | 96.38% | 94.07% | – | – | – |
| Topology sweep | topology directed_ring | 95.24% | 92.80% | 95.73% | 93.28% | -0.50 | -0.50 | yes |
| NAS | architecture nas-d3-w16x16x32-k5-conv-h64-drop20 (22682 params) | 95.64% | 93.17% | 96.24% | 93.78% | +0.40 | -0.10 | yes |
| Aggregation sweep | aggregation fedavg | 95.87% | 92.68% | 96.53% | 93.49% | +0.24 | +0.14 | yes |

Agent decisions:

1. optimize_topology chosen by policy_greedy: Greedy by mean measured gain: optimize_topology (+6.12 points).
1. run_nas chosen by policy_greedy: Greedy by mean measured gain: run_nas (+3.35 points).
1. optimize_aggregation chosen by policy_greedy: Greedy by mean measured gain: optimize_aggregation (-0.01 points).
1. finish_workflow chosen by rule: No further step is available.

Model left on every worker: Measurement (worker2), global val 97.60%, test 98.17%, installed.

### Seed 17 (run `123c0dc9-bb90-4166-a3de-3751f969152c`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 91.83% | 92.03% ± 3.25% | 97.39% |
| Topology sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | baseline | 32,794 | 98.45% | 98.51% ± 0.00% | 98.46% |
| NAS | completed |  | nas-d3-w16x64x64-k5-conv-h0-drop35 | 129,770 |  |  |  |
| Measurement | completed | mesh | nas-d3-w16x64x64-k5-conv-h0-drop35 | 129,770 | 98.93% | 98.99% ± 0.00% | 98.93% |
| Aggregation sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | nas-d3-w16x64x64-k5-conv-h0-drop35 | 129,770 | 98.90% | 98.92% ± 0.00% | 98.87% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 91.83% | 88.13% | 92.03% | 88.30% | – | – | – |
| Topology sweep | topology mesh | 98.45% | 98.45% | 98.51% | 98.51% | +6.62 | +6.62 | yes |
| NAS | architecture nas-d3-w16x64x64-k5-conv-h0-drop35 (129770 params) | 98.93% | 98.93% | 98.99% | 98.99% | +0.48 | +7.11 | yes |
| Aggregation sweep | aggregation fedavg | 98.90% | 98.90% | 98.92% | 98.92% | -0.03 | +7.07 | yes |

Agent decisions:

1. optimize_topology chosen by policy_greedy: Greedy by mean measured gain: optimize_topology (+6.12 points).
1. run_nas chosen by policy_greedy: Greedy by mean measured gain: run_nas (+3.35 points).
1. optimize_aggregation chosen by policy_greedy: Greedy by mean measured gain: optimize_aggregation (-0.01 points).
1. finish_workflow chosen by rule: No further step is available.

Model left on every worker: Measurement (worker1), global val 98.93%, test 98.99%, installed.

### Seed 42 (run `9dcc6bb5-c856-46e2-bd67-aa8c899e840f`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 94.98% | 95.29% ± 2.43% | 95.80% |
| Topology sweep | completed | directed_ring |  |  |  |  |  |
| Measurement | completed | directed_ring | baseline | 32,794 | 95.27% | 95.54% ± 2.36% | 96.11% |
| NAS | completed |  | seed-baseline | 32,794 |  |  |  |
| Measurement | completed | directed_ring | seed-baseline | 32,794 | 94.54% | 94.76% ± 3.21% | 96.01% |
| Aggregation sweep | completed | directed_ring |  |  |  |  |  |
| Measurement | completed | directed_ring | baseline | 32,794 | 95.03% | 95.25% ± 3.10% | 96.11% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 94.98% | 91.17% | 95.29% | 91.24% | – | – | – |
| Topology sweep | topology directed_ring | 95.27% | 91.32% | 95.54% | 91.31% | +0.29 | +0.29 | yes |
| NAS | architecture seed-baseline (32794 params) | 94.54% | 87.55% | 94.76% | 88.04% | -0.73 | -0.44 | no (reverted) |
| Aggregation sweep | aggregation fedavg | 95.03% | 88.10% | 95.25% | 88.49% | +0.49 | +0.04 | yes |

Agent decisions:

1. optimize_topology chosen by policy_greedy: Greedy by mean measured gain: optimize_topology (+6.12 points).
1. run_nas chosen by policy_greedy: Greedy by mean measured gain: run_nas (+3.35 points).
1. optimize_aggregation chosen by policy_greedy: Greedy by mean measured gain: optimize_aggregation (-0.01 points).
1. finish_workflow chosen by rule: No further step is available.

Model left on every worker: Measurement (worker7), global val 97.72%, test 97.99%, installed.
