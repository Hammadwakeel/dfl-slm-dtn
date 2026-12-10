# Agentic end-to-end supervisor runs: FASHION_MNIST, 3 seeds

Generated 2026-12-10 04:29 UTC by `scripts/paper_campaign.py`.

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
| decision_policy | slm_direct |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 77.70% ± 1.80 |
| Best model test accuracy | 90.51% ± 0.20 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 90.52% ± 0.22 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 79.17% | ablation_training | mesh | 129,770 | 90.31% ± 0.02% | n/a | 0 / 0 / 0 | 0.31 h |
| 17 | completed | 78.77% | ablation_training | mesh | 129,770 | 90.79% ± 0.01% | n/a | 0 / 0 / 0 | 0.27 h |
| 42 | completed | 75.17% | ablation_training | mesh | 129,770 | 90.45% ± 0.01% | n/a | 0 / 0 / 0 | 0.27 h |

### Seed 2026 (run `e5c1b02a-43b9-4b9c-92fb-885b0e6c6d2c`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 79.47% | 79.17% ± 2.48% | 86.57% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs64 | 129,770 | 90.74% | 90.31% ± 0.02% | 90.52% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs64 | 129,770 | 90.28% | 90.12% ± 0.01% | 90.73% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 79.47% | 75.33% | 79.17% | 75.36% | – | – | – |
| ablation_training | ablation_training | 90.74% | 90.73% | 90.31% | 90.28% | +11.27 | +11.27 | – |
| ablation_training | ablation_training | 90.28% | 90.23% | 90.12% | 90.10% | -0.47 | +10.80 | – |

Agent decisions:

1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing the large model on the most accurate mesh topology with increased batch size to see if it can beat the baseline within the 0.005 threshold.
1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing trimmed_mean aggregation on the best-performing configuration to see if it improves accuracy over fedavg without significantly increasing communication cost.
1. finish_workflow chosen by policy_slm_direct: SLM Agent: finish. No further configuration changes are likely to improve validation accuracy by at least 0.005 given the current best result of 0.9074.

Model left on every worker: ablation_training (worker3), global val 90.77%, test 90.29%, installed.

Errors recorded during the run:

- initial_model failed: Could not reach worker6 to check training status: <urlopen error timed out>

### Seed 17 (run `9804cc60-d683-49fa-83f4-bd5db16af229`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 79.12% | 78.77% ± 4.22% | 81.51% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs64 | 129,770 | 91.45% | 90.79% ± 0.01% | 91.10% |
| ablation_training | completed | mesh | large-cnn3-lr3x-bs64 | 129,770 | 91.27% | 90.35% ± 0.02% | 91.40% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 79.12% | 69.98% | 78.77% | 69.91% | – | – | – |
| ablation_training | ablation_training | 91.45% | 91.43% | 90.79% | 90.77% | +12.33 | +12.33 | – |
| ablation_training | ablation_training | 91.27% | 91.20% | 90.35% | 90.32% | -0.18 | +12.16 | – |

Agent decisions:

1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing the large model on the most accurate mesh topology with increased batch size to see if it can beat the baseline within the accuracy threshold.
1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing a higher learning rate on the best-performing configuration to see if it can further improve accuracy without exceeding the 0.005 threshold.
1. finish_workflow chosen by policy_slm_direct: SLM Agent: finish. Further trials are unlikely to improve accuracy by at least 0.005 given that the current best configuration already outperforms all tested variations and the budget is exhausted.

Model left on every worker: ablation_training (worker6), global val 91.48%, test 90.81%, installed.

### Seed 42 (run `818b82a4-5d77-4d3b-b4c7-c1d67aa5f525`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 75.36% | 75.17% ± 7.00% | 86.46% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs64 | 129,770 | 90.28% | 90.45% ± 0.01% | 90.87% |
| ablation_training | completed | mesh | large-cnn3-lr3x-bs64 | 129,770 | 89.73% | 89.23% ± 0.01% | 89.76% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 75.36% | 60.45% | 75.17% | 60.17% | – | – | – |
| ablation_training | ablation_training | 90.28% | 90.27% | 90.45% | 90.43% | +14.91 | +14.91 | – |
| ablation_training | ablation_training | 89.73% | 89.70% | 89.23% | 89.20% | -0.55 | +14.36 | – |

Agent decisions:

1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing the large model on the most accurate mesh topology to establish a new baseline before exploring cheaper or slower configurations.
1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing a higher learning rate on the current best configuration to see if it can push validation accuracy above 0.9028.
1. finish_workflow chosen by policy_slm_direct: SLM Agent: finish. No further configuration changes are likely to improve validation accuracy by at least 0.005 given the diminishing returns of increasing lr_factor and the high cost of other variations.

Model left on every worker: ablation_training (worker6), global val 90.30%, test 90.46%, installed.
