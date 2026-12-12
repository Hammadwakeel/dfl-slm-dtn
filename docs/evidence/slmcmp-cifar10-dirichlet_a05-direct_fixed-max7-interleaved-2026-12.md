# Agentic end-to-end supervisor runs: CIFAR10, 3 seeds

Generated 2026-12-12 03:05 UTC by `scripts/paper_campaign.py`.

Each seed is one independent run of the autonomous supervisor on the real
8-Jetson cluster. The on-device SLM (Qwen3.5 4B on the master Jetson) chooses
every improvement step from the allowed tools; fixed rules only start the
baseline, compress a model that met the target and stop the run. Accuracy is
the coordinator's global evaluation of every worker's model on the official
test split (mean over the 8 workers); decisions use the global validation split.

## Goal

| Setting | Value |
|---|---|
| dataset | cifar10 |
| target_accuracy | 0.995 |
| max_experiments | 7 |
| time_budget_minutes | 1080 |
| dataset_split | dirichlet_a05 |
| rounds | 20 |
| local_epochs | 5 |
| measure_each_step | True |
| decision_policy | direct_fixed |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 68.85% ± 0.45 |
| Best model test accuracy | 77.10% ± 0.40 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 77.10% ± 0.40 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 68.26% | ablation_training | mesh | 130,570 | 76.84% ± 0.03% | n/a | 0 / 0 / 0 | 0.86 h |
| 17 | completed | 68.95% | ablation_training | mesh | 130,570 | 76.79% ± 0.02% | n/a | 0 / 0 / 0 | 1.12 h |
| 42 | completed | 69.34% | ablation_training | mesh | 130,570 | 77.67% ± 0.03% | n/a | 0 / 0 / 0 | 1.21 h |

### Seed 2026 (run `73be2f2f-d489-44df-9d0e-cd24fe5389db`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 324,394 | 68.39% | 68.26% ± 3.11% | 74.90% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs64 | 130,570 | 77.73% | 76.84% ± 0.03% | 76.73% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 68.39% | 61.90% | 68.26% | 61.58% | – | – | – |
| ablation_training | ablation_training | 77.73% | 77.66% | 76.84% | 76.78% | +9.33 | +9.33 | – |

Agent decisions:

1. ablation_training chosen by policy_direct_fixed: Fixed configuration (the SLM Agent's most frequent first choice), no feedback.
1. finish_workflow chosen by policy_direct_fixed: 1 of 1 configurations trained (direct_fixed).

Model left on every worker: ablation_training (worker6), global val 77.80%, test 76.85%, installed.

### Seed 17 (run `df26d00d-decf-4740-853e-67b7f23d4238`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 324,394 | 68.98% | 68.95% ± 5.78% | 77.62% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs64 | 130,570 | 76.57% | 76.79% ± 0.02% | 78.09% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 68.98% | 59.24% | 68.95% | 59.35% | – | – | – |
| ablation_training | ablation_training | 76.57% | 76.54% | 76.79% | 76.75% | +7.59 | +7.59 | – |

Agent decisions:

1. ablation_training chosen by policy_direct_fixed: Fixed configuration (the SLM Agent's most frequent first choice), no feedback.
1. finish_workflow chosen by policy_direct_fixed: 1 of 1 configurations trained (direct_fixed).

Model left on every worker: ablation_training (worker3), global val 76.60%, test 76.79%, installed.

### Seed 42 (run `2011353a-80f0-471f-9717-8348d986b429`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 324,394 | 70.04% | 69.34% ± 4.77% | 82.56% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs64 | 130,570 | 78.04% | 77.67% ± 0.03% | 77.29% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 70.04% | 63.24% | 69.34% | 62.55% | – | – | – |
| ablation_training | ablation_training | 78.04% | 77.96% | 77.67% | 77.61% | +8.00 | +8.00 | – |

Agent decisions:

1. ablation_training chosen by policy_direct_fixed: Fixed configuration (the SLM Agent's most frequent first choice), no feedback.
1. finish_workflow chosen by policy_direct_fixed: 1 of 1 configurations trained (direct_fixed).

Model left on every worker: ablation_training (worker6), global val 78.08%, test 77.67%, installed.
