# Agentic end-to-end supervisor runs: CIFAR10, 3 seeds

Generated 2026-12-13 09:14 UTC by `scripts/paper_campaign.py`.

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
| decision_policy | slm_direct |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 69.18% ± 0.21 |
| Best model test accuracy | 78.34% ± 4.63 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 78.53% ± 4.50 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 69.11% | ablation_training | mesh | 130,570 | 75.00% ± 0.55% | n/a | 0 / 0 / 0 | 1.81 h |
| 17 | completed | 68.97% | ablation_training | mesh | 130,570 | 75.14% ± 0.03% | n/a | 0 / 0 / 0 | 2.43 h |
| 42 | completed | 69.46% | ablation_training | mesh | 324,394 | 84.88% ± 0.04% | n/a | 0 / 0 / 0 | 2.88 h |

### Seed 2026 (run `24024484-be41-4058-9808-6db974955fda`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 324,394 | 69.37% | 69.11% ± 3.38% | 75.26% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs8 | 130,570 | 75.87% | 75.00% ± 0.55% | 74.60% |
| ablation_training | completed | mesh | large-cnn3-lr3x-bs8 | 130,570 | 73.98% | 73.69% ± 0.06% | 73.67% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 69.37% | 62.40% | 69.11% | 62.02% | – | – | – |
| ablation_training | ablation_training | 75.87% | 74.72% | 75.00% | 73.90% | +6.50 | +6.50 | – |
| ablation_training | ablation_training | 73.98% | 73.86% | 73.69% | 73.60% | -1.89 | +4.61 | – |

Agent decisions:

1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing the large model on the mesh topology to see if it achieves higher accuracy despite sending more data, as dense graphs are known to mix better under non-IID conditions.
1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing a higher learning rate on the current best configuration to see if it can further improve accuracy without exceeding the 0.005 threshold.
1. finish_workflow chosen by policy_slm_direct: SLM Agent: finish. Further trials are unlikely to improve accuracy by at least 0.005 given that the current best configuration already outperforms all tested variations and the budget is exhausted.

Model left on every worker: ablation_training (worker5), global val 76.46%, test 75.58%, installed.

### Seed 17 (run `46f23967-d102-4553-a35b-700e3952fb24`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 324,394 | 69.39% | 68.97% ± 5.92% | 76.91% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs8 | 130,570 | 75.31% | 75.56% ± 0.06% | 77.28% |
| ablation_training | completed | mesh | large-cnn3-lr3x-bs8 | 130,570 | 75.57% | 75.14% ± 0.03% | 75.96% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 69.39% | 59.64% | 68.97% | 59.22% | – | – | – |
| ablation_training | ablation_training | 75.31% | 75.18% | 75.56% | 75.46% | +5.92 | +5.92 | – |
| ablation_training | ablation_training | 75.57% | 75.48% | 75.14% | 75.10% | +0.26 | +6.18 | – |

Agent decisions:

1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing the large model on the mesh topology to see if it can match or exceed the baseline accuracy while sending significantly less data (146 MB vs 363 MB).
1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing a higher learning rate on the best-performing configuration to see if it can further improve accuracy without exceeding the 0.005 threshold.
1. finish_workflow chosen by policy_slm_direct: SLM Agent: finish. No further configuration changes are likely to improve validation accuracy by at least 0.005 given the diminishing returns of hyperparameter tuning and the high cost of additional trials.

Model left on every worker: ablation_training (worker4), global val 75.68%, test 75.12%, installed.

### Seed 42 (run `7066823c-d2cb-46d4-8d1d-f9d936493988`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 324,394 | 70.01% | 69.46% ± 4.59% | 83.00% |
| ablation_training | completed | mesh | large-cnn3-lr3x-bs8 | 130,570 | 75.34% | 75.23% ± 0.04% | 73.83% |
| ablation_training | completed | mesh | baseline-lr1x-bs8 | 324,394 | 85.76% | 84.88% ± 0.04% | 84.25% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 70.01% | 64.12% | 69.46% | 61.99% | – | – | – |
| ablation_training | ablation_training | 75.34% | 75.28% | 75.23% | 75.17% | +5.33 | +5.33 | – |
| ablation_training | ablation_training | 85.76% | 85.70% | 84.88% | 84.80% | +10.42 | +15.74 | – |

Agent decisions:

1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing the large model on the most accurate mesh topology with higher learning rate to see if it can beat the baseline despite sending more data.
1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing the small model on the mesh topology with baseline learning rate to see if it matches the large model's accuracy while sending significantly less data.
1. finish_workflow chosen by policy_slm_direct: SLM Agent: finish. Further trials are unlikely to improve validation accuracy by at least 0.005 given the current best result of 0.8576.

Model left on every worker: ablation_training (worker3), global val 85.88%, test 84.88%, installed.
