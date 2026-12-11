# Agentic end-to-end supervisor runs: FASHION_MNIST, 3 seeds

Generated 2026-12-11 07:31 UTC by `scripts/paper_campaign.py`.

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
| dataset_split | dirichlet_a01 |
| rounds | 10 |
| local_epochs | 5 |
| measure_each_step | True |
| decision_policy | direct_fixed |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 41.39% ± 2.31 |
| Best model test accuracy | 79.42% ± 2.89 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 79.43% ± 2.90 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 38.39% | ablation_training | mesh | 129,770 | 75.76% ± 0.03% | n/a | 0 / 0 / 0 | 0.21 h |
| 17 | completed | 41.77% | ablation_training | mesh | 129,770 | 82.83% ± 0.05% | n/a | 0 / 0 / 0 | 0.19 h |
| 42 | completed | 44.02% | ablation_training | mesh | 129,770 | 79.67% ± 0.03% | n/a | 0 / 0 / 0 | 0.24 h |

### Seed 2026 (run `c498705f-4b73-4164-a04e-a39995a5e0b8`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 38.72% | 38.39% ± 14.97% | 66.64% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs64 | 129,770 | 76.36% | 75.76% ± 0.03% | 78.65% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 38.72% | 19.05% | 38.39% | 18.58% | – | – | – |
| ablation_training | ablation_training | 76.36% | 76.28% | 75.76% | 75.72% | +37.64 | +37.64 | – |

Agent decisions:

1. ablation_training chosen by policy_direct_fixed: Fixed configuration (the SLM Agent's most frequent first choice), no feedback.
1. finish_workflow chosen by policy_direct_fixed: 1 of 1 configurations trained (direct_fixed).

Model left on every worker: ablation_training (worker1), global val 76.45%, test 75.74%, installed.

### Seed 17 (run `6813c376-f4da-4c09-a72f-8d2589b89ea5`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 41.91% | 41.77% ± 8.38% | 73.13% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs64 | 129,770 | 83.32% | 82.83% ± 0.05% | 84.11% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 41.91% | 32.60% | 41.77% | 32.48% | – | – | – |
| ablation_training | ablation_training | 83.32% | 83.22% | 82.83% | 82.72% | +41.41 | +41.41 | – |

Agent decisions:

1. ablation_training chosen by policy_direct_fixed: Fixed configuration (the SLM Agent's most frequent first choice), no feedback.
1. finish_workflow chosen by policy_direct_fixed: 1 of 1 configurations trained (direct_fixed).

Model left on every worker: ablation_training (worker1), global val 83.38%, test 82.83%, installed.

### Seed 42 (run `d1e91475-773c-49b2-9729-1d6224ae00cb`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 44.39% | 44.02% ± 7.81% | 46.13% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs64 | 129,770 | 79.19% | 79.67% ± 0.03% | 82.43% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 44.39% | 34.42% | 44.02% | 33.92% | – | – | – |
| ablation_training | ablation_training | 79.19% | 79.13% | 79.67% | 79.64% | +34.80 | +34.80 | – |

Agent decisions:

1. ablation_training chosen by policy_direct_fixed: Fixed configuration (the SLM Agent's most frequent first choice), no feedback.
1. finish_workflow chosen by policy_direct_fixed: 1 of 1 configurations trained (direct_fixed).

Model left on every worker: ablation_training (worker6), global val 79.22%, test 79.73%, installed.
