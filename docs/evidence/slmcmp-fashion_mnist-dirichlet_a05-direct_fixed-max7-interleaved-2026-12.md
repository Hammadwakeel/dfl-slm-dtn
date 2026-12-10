# Agentic end-to-end supervisor runs: FASHION_MNIST, 3 seeds

Generated 2026-12-10 13:57 UTC by `scripts/paper_campaign.py`.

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
| decision_policy | direct_fixed |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 78.27% ± 1.67 |
| Best model test accuracy | 90.50% ± 0.26 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 90.50% ± 0.26 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 78.85% | ablation_training | mesh | 129,770 | 90.59% ± 0.01% | n/a | 0 / 0 / 0 | 0.19 h |
| 17 | completed | 79.96% | ablation_training | mesh | 129,770 | 90.76% ± 0.02% | n/a | 0 / 0 / 0 | 0.16 h |
| 42 | completed | 75.99% | ablation_training | mesh | 129,770 | 90.15% ± 0.02% | n/a | 0 / 0 / 0 | 0.18 h |

### Seed 2026 (run `a7629ee8-7b72-49e9-a528-5a6507ae111b`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 78.89% | 78.85% ± 2.54% | 85.70% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs64 | 129,770 | 90.84% | 90.59% ± 0.01% | 91.05% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 78.89% | 72.40% | 78.85% | 72.63% | – | – | – |
| ablation_training | ablation_training | 90.84% | 90.80% | 90.59% | 90.57% | +11.94 | +11.94 | – |

Agent decisions:

1. ablation_training chosen by policy_direct_fixed: Fixed configuration (the SLM Agent's most frequent first choice), no feedback.
1. finish_workflow chosen by policy_direct_fixed: 1 of 1 configurations trained (direct_fixed).

Model left on every worker: ablation_training (worker3), global val 90.87%, test 90.59%, installed.

### Seed 17 (run `a8387c28-ac84-484c-a18b-57b24c4b8b44`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 80.54% | 79.96% ± 3.15% | 81.98% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs64 | 129,770 | 91.57% | 90.76% ± 0.02% | 91.44% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 80.54% | 75.05% | 79.96% | 74.43% | – | – | – |
| ablation_training | ablation_training | 91.57% | 91.57% | 90.76% | 90.75% | +11.03 | +11.03 | – |

Agent decisions:

1. ablation_training chosen by policy_direct_fixed: Fixed configuration (the SLM Agent's most frequent first choice), no feedback.
1. finish_workflow chosen by policy_direct_fixed: 1 of 1 configurations trained (direct_fixed).

Model left on every worker: ablation_training (worker1), global val 91.57%, test 90.76%, installed.

### Seed 42 (run `eefea57e-38c0-4b12-9b03-52fabfb28d02`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 76.20% | 75.99% ± 3.62% | 87.12% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs64 | 129,770 | 89.91% | 90.15% ± 0.02% | 90.97% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 76.20% | 70.00% | 75.99% | 69.93% | – | – | – |
| ablation_training | ablation_training | 89.91% | 89.90% | 90.15% | 90.11% | +13.71 | +13.71 | – |

Agent decisions:

1. ablation_training chosen by policy_direct_fixed: Fixed configuration (the SLM Agent's most frequent first choice), no feedback.
1. finish_workflow chosen by policy_direct_fixed: 1 of 1 configurations trained (direct_fixed).

Model left on every worker: ablation_training (worker8), global val 89.93%, test 90.15%, installed.
