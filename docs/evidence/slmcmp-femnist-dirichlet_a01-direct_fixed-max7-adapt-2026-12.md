# Agentic end-to-end supervisor runs: FEMNIST, 3 seeds

Generated 2026-12-11 09:46 UTC by `scripts/paper_campaign.py`.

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
| dataset_split | dirichlet_a01 |
| rounds | 15 |
| local_epochs | 5 |
| measure_each_step | True |
| decision_policy | direct_fixed |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 37.63% ± 3.70 |
| Best model test accuracy | 72.51% ± 2.87 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 72.52% ± 2.88 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 41.74% | ablation_training | mesh | 133,150 | 75.38% ± 0.02% | n/a | 0 / 0 / 0 | 0.23 h |
| 17 | completed | 32.78% | ablation_training | mesh | 133,150 | 73.55% ± 0.01% | n/a | 0 / 0 / 0 | 0.28 h |
| 42 | completed | 38.37% | ablation_training | mesh | 133,150 | 68.59% ± 0.03% | n/a | 0 / 0 / 0 | 0.31 h |

### Seed 2026 (run `aef03a21-d78e-49c3-a849-44d02e0bf350`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 41.79% | 41.74% ± 1.37% | 59.40% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs64 | 133,150 | 75.12% | 75.38% ± 0.02% | 74.70% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 41.79% | 39.44% | 41.74% | 39.85% | – | – | – |
| ablation_training | ablation_training | 75.12% | 75.08% | 75.38% | 75.36% | +33.33 | +33.33 | – |

Agent decisions:

1. ablation_training chosen by policy_direct_fixed: Fixed configuration (the SLM Agent's most frequent first choice), no feedback.
1. finish_workflow chosen by policy_direct_fixed: 1 of 1 configurations trained (direct_fixed).

Model left on every worker: ablation_training (worker4), global val 75.20%, test 75.41%, installed.

### Seed 17 (run `d0555a80-dbbf-4cf5-aa10-b241e6cdcf3b`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 32.92% | 32.78% ± 5.26% | 33.36% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs64 | 133,150 | 73.66% | 73.55% ± 0.01% | 69.89% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 32.92% | 26.65% | 32.78% | 26.66% | – | – | – |
| ablation_training | ablation_training | 73.66% | 73.61% | 73.55% | 73.53% | +40.74 | +40.74 | – |

Agent decisions:

1. ablation_training chosen by policy_direct_fixed: Fixed configuration (the SLM Agent's most frequent first choice), no feedback.
1. finish_workflow chosen by policy_direct_fixed: 1 of 1 configurations trained (direct_fixed).

Model left on every worker: ablation_training (worker5), global val 73.70%, test 73.57%, installed.

### Seed 42 (run `92178c8a-bc59-4485-ac4f-db00a13c1baf`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 38.33% | 38.37% ± 5.80% | 56.07% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs64 | 133,150 | 68.79% | 68.59% ± 0.03% | 63.44% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 38.33% | 31.44% | 38.37% | 31.30% | – | – | – |
| ablation_training | ablation_training | 68.79% | 68.73% | 68.59% | 68.53% | +30.46 | +30.46 | – |

Agent decisions:

1. ablation_training chosen by policy_direct_fixed: Fixed configuration (the SLM Agent's most frequent first choice), no feedback.
1. finish_workflow chosen by policy_direct_fixed: 1 of 1 configurations trained (direct_fixed).

Model left on every worker: ablation_training (worker7), global val 68.86%, test 68.60%, installed.
