# Agentic end-to-end supervisor runs: FASHION_MNIST, 3 seeds

Generated 2026-12-06 21:36 UTC by `scripts/paper_campaign.py`.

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
| decision_policy | rules |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 78.05% ± 2.30 |
| Best model test accuracy | 89.59% ± 1.30 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 89.59% ± 1.30 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 80.18% | Measurement | mesh | 28,554 | 89.49% ± 0.00% | n/a | 0 / 1 / 0 | 1.00 h |
| 17 | completed | 79.12% | Measurement | mesh | 129,770 | 91.23% ± 0.00% | n/a | 0 / 1 / 0 | 0.81 h |
| 42 | completed | 74.85% | Measurement | mesh | 109,450 | 88.06% ± 0.00% | n/a | 0 / 1 / 0 | 0.85 h |

### Seed 2026 (run `273df23d-fb5f-46f4-8c6e-af379282bd0b`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 80.35% | 80.18% ± 2.17% | 87.32% |
| Topology sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | baseline | 28,810 | 88.57% | 88.63% ± 0.00% | 88.55% |
| Aggregation sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | baseline | 28,810 | 88.92% | 88.96% ± 0.00% | 89.33% |
| NAS | completed |  | nas-d3-w16x32x64-k3-conv-h64-drop0 | 28,554 |  |  |  |
| Measurement | completed | mesh | nas-d3-w16x32x64-k3-conv-h64-drop0 | 28,554 | 89.65% | 89.49% ± 0.00% | 89.85% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 80.35% | 76.60% | 80.18% | 76.91% | – | – | – |
| Topology sweep | topology mesh | 88.57% | 88.57% | 88.63% | 88.63% | +8.22 | +8.22 | yes |
| Aggregation sweep | aggregation trimmed_mean | 88.92% | 88.92% | 88.96% | 88.96% | +0.35 | +8.57 | yes |
| NAS | architecture nas-d3-w16x32x64-k3-conv-h64-drop0 (28554 params) | 89.65% | 89.65% | 89.49% | 89.49% | +0.73 | +9.30 | yes |

Agent decisions:

1. optimize_topology chosen by policy_rules: Rule: non-IID data: peer consensus first.
1. optimize_aggregation chosen by policy_rules: Rule: optimize_topology gained +8.22 points: stay in this family.
1. run_nas chosen by policy_rules: Rule: optimize_aggregation gained +0.35 points: switch family.
1. finish_workflow chosen by rule: No further step is available.

Model left on every worker: Measurement (worker1), global val 89.65%, test 89.49%, installed.

### Seed 17 (run `b5ae3be5-53a2-4b2d-b659-257b660b5892`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 79.74% | 79.12% ± 3.97% | 81.37% |
| Topology sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | baseline | 28,810 | 89.17% | 88.55% ± 0.00% | 89.29% |
| Aggregation sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | baseline | 28,810 | 89.78% | 88.63% ± 0.00% | 89.75% |
| NAS | completed |  | nas-d3-w16x64x64-k5-conv-h0-drop0 | 129,770 |  |  |  |
| Measurement | completed | mesh | nas-d3-w16x64x64-k5-conv-h0-drop0 | 129,770 | 91.85% | 91.23% ± 0.00% | 91.62% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 79.74% | 71.63% | 79.12% | 71.38% | – | – | – |
| Topology sweep | topology mesh | 89.17% | 89.17% | 88.55% | 88.55% | +9.42 | +9.42 | yes |
| Aggregation sweep | aggregation trimmed_mean | 89.78% | 89.78% | 88.63% | 88.63% | +0.62 | +10.04 | yes |
| NAS | architecture nas-d3-w16x64x64-k5-conv-h0-drop0 (129770 params) | 91.85% | 91.85% | 91.23% | 91.23% | +2.07 | +12.11 | yes |

Agent decisions:

1. optimize_topology chosen by policy_rules: Rule: non-IID data: peer consensus first.
1. optimize_aggregation chosen by policy_rules: Rule: optimize_topology gained +9.42 points: stay in this family.
1. run_nas chosen by policy_rules: Rule: optimize_aggregation gained +0.62 points: switch family.
1. finish_workflow chosen by rule: No further step is available.

Model left on every worker: Measurement (worker1), global val 91.85%, test 91.23%, installed.

### Seed 42 (run `705d8a39-845a-4f92-aee3-c59a6c166e91`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 75.09% | 74.85% ± 4.99% | 86.14% |
| Topology sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | baseline | 28,810 | 87.50% | 86.70% ± 0.00% | 87.92% |
| Aggregation sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | baseline | 28,810 | 87.57% | 87.22% ± 0.00% | 88.29% |
| NAS | completed |  | nas-d2-w64x64-k5-conv-h64-drop35 | 109,450 |  |  |  |
| Measurement | completed | mesh | nas-d2-w64x64-k5-conv-h64-drop35 | 109,450 | 87.92% | 88.06% ± 0.00% | 88.72% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 75.09% | 64.77% | 74.85% | 63.87% | – | – | – |
| Topology sweep | topology mesh | 87.50% | 87.50% | 86.70% | 86.70% | +12.41 | +12.41 | yes |
| Aggregation sweep | aggregation uniform | 87.57% | 87.57% | 87.22% | 87.22% | +0.07 | +12.48 | yes |
| NAS | architecture nas-d2-w64x64-k5-conv-h64-drop35 (109450 params) | 87.92% | 87.92% | 88.06% | 88.06% | +0.35 | +12.83 | yes |

Agent decisions:

1. optimize_topology chosen by policy_rules: Rule: non-IID data: peer consensus first.
1. optimize_aggregation chosen by policy_rules: Rule: optimize_topology gained +12.41 points: stay in this family.
1. run_nas chosen by policy_rules: Rule: optimize_aggregation gained +0.07 points: switch family.
1. finish_workflow chosen by rule: No further step is available.

Model left on every worker: Measurement (worker1), global val 87.92%, test 88.06%, installed.
