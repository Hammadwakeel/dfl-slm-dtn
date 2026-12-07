# Agentic end-to-end supervisor runs: MNIST, 3 seeds

Generated 2026-12-06 12:33 UTC by `scripts/paper_campaign.py`.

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
| decision_policy | rules |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 94.35% ± 1.99 |
| Best model test accuracy | 97.03% ± 1.53 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 98.54% ± 0.37 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 96.10% | Measurement | directed_ring | 22,682 | 96.64% ± 1.57% | n/a | 0 / 1 / 0 | 0.76 h |
| 17 | completed | 91.56% | Measurement | mesh | 129,770 | 99.07% ± 0.00% | n/a | 0 / 1 / 0 | 0.83 h |
| 42 | completed | 95.38% | Baseline | directed_ring | 32,794 | 95.38% ± 2.85% | n/a | 0 / 1 / 0 | 0.87 h |

### Seed 2026 (run `d5615a6d-401d-475c-a0ad-185ccbe59245`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 95.57% | 96.10% ± 1.50% | 97.79% |
| Topology sweep | completed | directed_ring |  |  |  |  |  |
| Measurement | completed | directed_ring | baseline | 32,794 | 95.32% | 95.80% ± 2.40% | 97.54% |
| NAS | completed |  | nas-d3-w16x16x32-k5-conv-h64-drop20 | 22,682 |  |  |  |
| Measurement | completed | directed_ring | nas-d3-w16x16x32-k5-conv-h64-drop20 | 22,682 | 96.13% | 96.64% ± 1.57% | 98.00% |
| Aggregation sweep | completed | directed_ring |  |  |  |  |  |
| Measurement | completed | directed_ring | nas-d3-w16x16x32-k5-conv-h64-drop20 | 22,682 | 95.80% | 96.34% ± 1.39% | 97.93% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 95.57% | 92.65% | 96.10% | 93.10% | – | – | – |
| Topology sweep | topology directed_ring | 95.32% | 89.21% | 95.80% | 89.99% | -0.25 | -0.25 | yes |
| NAS | architecture nas-d3-w16x16x32-k5-conv-h64-drop20 (22682 params) | 96.13% | 92.37% | 96.64% | 93.08% | +0.81 | +0.56 | yes |
| Aggregation sweep | aggregation trimmed_mean | 95.80% | 92.67% | 96.34% | 93.01% | -0.32 | +0.23 | yes |

Agent decisions:

1. optimize_topology chosen by policy_rules: Rule: non-IID data: peer consensus first.
1. run_nas chosen by policy_rules: Rule: optimize_topology gained -0.25 points: switch family.
1. optimize_aggregation chosen by policy_rules: Rule: run_nas gained +0.56 points: switch family.
1. finish_workflow chosen by rule: No further step is available.

Model left on every worker: Measurement (worker2), global val 97.65%, test 98.26%, installed.

### Seed 17 (run `39678314-65a0-4815-a9cd-4e60ec088281`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 91.43% | 91.56% ± 3.80% | 96.76% |
| Topology sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | baseline | 32,794 | 98.58% | 98.55% ± 0.00% | 98.52% |
| Aggregation sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | baseline | 32,794 | 98.57% | 98.53% ± 0.00% | 98.65% |
| NAS | completed |  | nas-d3-w16x64x64-k5-conv-h0-drop0 | 129,770 |  |  |  |
| Measurement | completed | mesh | nas-d3-w16x64x64-k5-conv-h0-drop0 | 129,770 | 99.02% | 99.07% ± 0.00% | 98.94% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 91.43% | 86.70% | 91.56% | 86.63% | – | – | – |
| Topology sweep | topology mesh | 98.58% | 98.58% | 98.55% | 98.55% | +7.15 | +7.15 | yes |
| Aggregation sweep | aggregation fedavg | 98.57% | 98.57% | 98.53% | 98.53% | -0.02 | +7.14 | yes |
| NAS | architecture nas-d3-w16x64x64-k5-conv-h0-drop0 (129770 params) | 99.02% | 99.02% | 99.07% | 99.07% | +0.45 | +7.59 | yes |

Agent decisions:

1. optimize_topology chosen by policy_rules: Rule: non-IID data: peer consensus first.
1. optimize_aggregation chosen by policy_rules: Rule: optimize_topology gained +7.15 points: stay in this family.
1. run_nas chosen by policy_rules: Rule: optimize_aggregation gained -0.02 points: switch family.
1. finish_workflow chosen by rule: No further step is available.

Model left on every worker: Measurement (worker1), global val 99.02%, test 99.07%, installed.

### Seed 42 (run `a058e0df-729a-4e7b-8b57-3c6bd4511527`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 95.18% | 95.38% ± 2.85% | 96.52% |
| Topology sweep | completed | directed_ring |  |  |  |  |  |
| Measurement | completed | directed_ring | baseline | 32,794 | 94.88% | 95.11% ± 2.89% | 95.87% |
| NAS | completed |  | seed-baseline | 32,794 |  |  |  |
| Measurement | completed | directed_ring | seed-baseline | 32,794 | 94.79% | 94.94% ± 2.28% | 95.46% |
| Aggregation sweep | completed | directed_ring |  |  |  |  |  |
| Measurement | completed | directed_ring | seed-baseline | 32,794 | 95.03% | 95.39% ± 1.79% | 96.18% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 95.18% | 90.06% | 95.38% | 89.39% | – | – | – |
| Topology sweep | topology directed_ring | 94.88% | 88.80% | 95.11% | 89.83% | -0.31 | -0.31 | yes |
| NAS | architecture seed-baseline (32794 params) | 94.79% | 90.75% | 94.94% | 90.98% | -0.09 | -0.39 | yes |
| Aggregation sweep | aggregation trimmed_mean | 95.03% | 92.08% | 95.39% | 92.15% | +0.24 | -0.15 | yes |

Agent decisions:

1. optimize_topology chosen by policy_rules: Rule: non-IID data: peer consensus first.
1. run_nas chosen by policy_rules: Rule: optimize_topology gained -0.31 points: switch family.
1. optimize_aggregation chosen by policy_rules: Rule: run_nas gained -0.39 points: switch family.
1. finish_workflow chosen by rule: No further step is available.

Model left on every worker: Baseline (worker7), global val 97.90%, test 98.30%, installed.
