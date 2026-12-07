# Agentic end-to-end supervisor runs: FEMNIST, 3 seeds

Generated 2026-12-07 08:23 UTC by `scripts/paper_campaign.py`.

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
| decision_policy | rules |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 70.15% ± 0.18 |
| Best model test accuracy | 82.41% ± 0.81 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 82.41% ± 0.81 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | failed | n/a | None | None | n/a | n/a ± n/a | n/a | 0 / 0 / 0 | 0.09 h |
| 17 | completed | 70.33% | Measurement | mesh | 35,518 | 81.61% ± 0.00% | n/a | 0 / 1 / 0 | 1.03 h |
| 42 | completed | 69.96% | Measurement | mesh | 112,830 | 83.22% ± 0.00% | n/a | 0 / 1 / 0 | 1.16 h |

### Seed 2026 (run `4afac5cf-3ade-465b-be54-24453daead9b`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|

Agent decisions:

(none)

Errors recorded during the run:

- initial_model failed: Could not reach worker8 to verify initial model: timed out
- initial_model failed: Could not reach worker3 to check training status: <urlopen error timed out>

### Seed 17 (run `e2c403e2-9219-4bc7-8f71-8a1c56114ece`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 70.71% | 70.33% ± 1.71% | 76.51% |
| Topology sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | baseline | 35,518 | 78.60% | 78.51% ± 0.00% | 77.91% |
| Aggregation sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | baseline | 35,518 | 80.88% | 80.44% ± 0.00% | 80.32% |
| Synchronization sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | baseline | 35,518 | 81.56% | 81.61% ± 0.00% | 80.96% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 70.71% | 67.04% | 70.33% | 66.59% | – | – | – |
| Topology sweep | topology mesh | 78.60% | 78.60% | 78.51% | 78.51% | +7.88 | +7.88 | yes |
| Aggregation sweep | aggregation uniform | 80.88% | 80.88% | 80.44% | 80.44% | +2.28 | +10.17 | yes |
| Synchronization sweep | sync sync | 81.56% | 81.56% | 81.61% | 81.61% | +0.68 | +10.85 | yes |

Agent decisions:

1. optimize_topology chosen by policy_rules: Rule: non-IID data: peer consensus first.
1. optimize_aggregation chosen by policy_rules: Rule: optimize_topology gained +7.88 points: stay in this family.
1. optimize_sync chosen by policy_rules: Rule: optimize_aggregation gained +2.28 points: stay in this family.
1. finish_workflow chosen by rule: No further step is available.

Model left on every worker: Measurement (worker1), global val 81.56%, test 81.61%, installed.

### Seed 42 (run `1a969a19-9059-42ca-96f0-640ba0f878c3`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 70.40% | 69.96% ± 3.63% | 79.08% |
| Topology sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | baseline | 35,518 | 81.45% | 81.77% ± 0.00% | 80.76% |
| Aggregation sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | baseline | 35,518 | 80.75% | 80.67% ± 0.00% | 80.01% |
| NAS | completed |  | nas-d2-w64x64-k5-conv-h64-drop35 | 112,830 |  |  |  |
| Measurement | completed | mesh | nas-d2-w64x64-k5-conv-h64-drop35 | 112,830 | 82.98% | 83.22% ± 0.00% | 82.78% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 70.40% | 61.76% | 69.96% | 61.82% | – | – | – |
| Topology sweep | topology mesh | 81.45% | 81.45% | 81.77% | 81.77% | +11.05 | +11.05 | yes |
| Aggregation sweep | aggregation metropolis | 80.75% | 80.75% | 80.67% | 80.67% | -0.70 | +10.35 | no (reverted) |
| NAS | architecture nas-d2-w64x64-k5-conv-h64-drop35 (112830 params) | 82.98% | 82.98% | 83.22% | 83.22% | +2.23 | +12.59 | yes |

Agent decisions:

1. optimize_topology chosen by policy_rules: Rule: non-IID data: peer consensus first.
1. optimize_aggregation chosen by policy_rules: Rule: optimize_topology gained +11.05 points: stay in this family.
1. run_nas chosen by policy_rules: Rule: optimize_aggregation gained -0.70 points: switch family.
1. finish_workflow chosen by rule: No further step is available.

Model left on every worker: Measurement (worker6), global val 82.98%, test 83.22%, installed.
