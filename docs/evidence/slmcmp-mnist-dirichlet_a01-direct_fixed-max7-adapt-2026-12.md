# Agentic end-to-end supervisor runs: MNIST, 3 seeds

Generated 2026-12-11 05:48 UTC by `scripts/paper_campaign.py`.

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
| dataset_split | dirichlet_a01 |
| rounds | 5 |
| local_epochs | 3 |
| measure_each_step | True |
| decision_policy | direct_fixed |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 52.38% ± 6.59 |
| Best model test accuracy | 88.28% ± 6.35 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 88.30% ± 6.34 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 59.03% | ablation_training | mesh | 129,770 | 96.32% ± 0.01% | n/a | 0 / 0 / 0 | 0.17 h |
| 17 | completed | 43.39% | ablation_training | mesh | 129,770 | 80.80% ± 0.03% | n/a | 0 / 0 / 0 | 0.19 h |
| 42 | completed | 54.71% | ablation_training | mesh | 129,770 | 87.71% ± 0.03% | n/a | 0 / 0 / 0 | 0.23 h |

### Seed 2026 (run `7182e480-e291-469e-9bf0-6793c2ce6b57`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 58.30% | 59.03% ± 8.97% | 68.33% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs64 | 129,770 | 96.06% | 96.32% ± 0.01% | 95.88% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 58.30% | 46.44% | 59.03% | 46.82% | – | – | – |
| ablation_training | ablation_training | 96.06% | 96.05% | 96.32% | 96.32% | +37.76 | +37.76 | – |

Agent decisions:

1. ablation_training chosen by policy_direct_fixed: Fixed configuration (the SLM Agent's most frequent first choice), no feedback.
1. finish_workflow chosen by policy_direct_fixed: 1 of 1 configurations trained (direct_fixed).

Model left on every worker: ablation_training (worker2), global val 96.07%, test 96.32%, installed.

### Seed 17 (run `e453fe46-2d6e-43ec-ba31-9dd3335fabf9`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 43.11% | 43.39% ± 6.98% | 62.30% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs64 | 129,770 | 81.03% | 80.80% ± 0.03% | 82.04% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 43.11% | 33.39% | 43.39% | 34.68% | – | – | – |
| ablation_training | ablation_training | 81.03% | 80.95% | 80.80% | 80.74% | +37.92 | +37.92 | – |

Agent decisions:

1. ablation_training chosen by policy_direct_fixed: Fixed configuration (the SLM Agent's most frequent first choice), no feedback.
1. finish_workflow chosen by policy_direct_fixed: 1 of 1 configurations trained (direct_fixed).

Model left on every worker: ablation_training (worker1), global val 81.10%, test 80.82%, installed.

### Seed 42 (run `202bc061-77bf-4d4e-84fa-d330bb9c60e9`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 54.60% | 54.71% ± 7.61% | 78.37% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs64 | 129,770 | 87.98% | 87.71% ± 0.03% | 79.57% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 54.60% | 34.76% | 54.71% | 34.92% | – | – | – |
| ablation_training | ablation_training | 87.98% | 87.93% | 87.71% | 87.66% | +33.37 | +33.37 | – |

Agent decisions:

1. ablation_training chosen by policy_direct_fixed: Fixed configuration (the SLM Agent's most frequent first choice), no feedback.
1. finish_workflow chosen by policy_direct_fixed: 1 of 1 configurations trained (direct_fixed).

Model left on every worker: ablation_training (worker2), global val 88.10%, test 87.77%, installed.
