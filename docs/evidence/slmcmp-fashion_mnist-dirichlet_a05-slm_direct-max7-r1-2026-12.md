# Agentic end-to-end supervisor runs: FASHION_MNIST, 3 seeds

Generated 2026-12-17 12:44 UTC by `scripts/paper_campaign.py`.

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
| Baseline test accuracy | 77.04% ± 3.09 |
| Best model test accuracy | 90.37% ± 0.28 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 90.35% ± 0.28 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 79.64% | ablation_training | mesh | 129,770 | 90.32% ± 0.02% | n/a | 0 / 0 / 0 | 0.29 h |
| 17 | completed | 78.79% | ablation_training | mesh | 129,770 | 90.74% ± 0.02% | n/a | 0 / 0 / 0 | 0.25 h |
| 42 | completed | 72.70% | ablation_training | mesh | 129,770 | 90.06% ± 0.02% | n/a | 0 / 0 / 0 | 0.25 h |

### Seed 2026 (run `f5bca2ca-c245-4e27-8de1-e88c69db02d4`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 79.95% | 79.64% ± 2.80% | 86.61% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs64 | 129,770 | 90.66% | 90.32% ± 0.02% | 90.24% |
| ablation_training | completed | mesh | large-cnn3-lr3x-bs32 | 129,770 | 90.48% | 90.72% ± 0.01% | 90.82% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 79.95% | 76.35% | 79.64% | 75.80% | – | – | – |
| ablation_training | ablation_training | 90.66% | 90.63% | 90.32% | 90.29% | +10.71 | +10.71 | – |
| ablation_training | ablation_training | 90.48% | 90.43% | 90.72% | 90.70% | -0.18 | +10.53 | – |

Agent decisions:

1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing the large model on the mesh topology to see if it can beat the baseline accuracy despite higher data transfer costs.
1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing a higher learning rate and smaller batch size on the best-performing configuration to see if it can further improve accuracy without exceeding the 0.005 threshold.
1. finish_workflow chosen by policy_slm_direct: SLM Agent: finish. Further trials are unlikely to improve accuracy by at least 0.005 given the current best performance and the cost of testing additional configurations.

Model left on every worker: ablation_training (worker2), global val 90.68%, test 90.29%, installed.

### Seed 17 (run `fc5ba3b0-88a3-42a0-8574-12e3b300fda1`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 79.48% | 78.79% ± 3.44% | 81.25% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs64 | 129,770 | 91.58% | 90.74% ± 0.02% | 91.13% |
| ablation_training | completed | mesh | large-cnn3-lr3x-bs64 | 129,770 | 91.38% | 90.61% ± 0.01% | 91.47% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 79.48% | 76.18% | 78.79% | 75.10% | – | – | – |
| ablation_training | ablation_training | 91.58% | 91.55% | 90.74% | 90.72% | +12.10 | +12.10 | – |
| ablation_training | ablation_training | 91.38% | 91.33% | 90.61% | 90.59% | -0.20 | +11.90 | – |

Agent decisions:

1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing the large model on the mesh topology to see if it can beat the baseline accuracy despite higher data transfer costs.
1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing a higher learning rate on the current best configuration to see if it can further improve accuracy without exceeding the 0.005 threshold.
1. finish_workflow chosen by policy_slm_direct: SLM Agent: finish. All remaining configurations are either already tested or unlikely to exceed the current best accuracy of 0.9158 by at least 0.005 given the diminishing returns observed in previous trials.

Model left on every worker: ablation_training (worker2), global val 91.60%, test 90.72%, installed.

### Seed 42 (run `9d7ba51a-6677-4cb4-b5af-62bd97f7fc68`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 72.99% | 72.70% ± 6.53% | 83.92% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs64 | 129,770 | 89.83% | 90.51% ± 0.01% | 90.93% |
| ablation_training | completed | mesh | large-cnn3-lr3x-bs64 | 129,770 | 90.25% | 90.06% ± 0.02% | 90.78% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 72.99% | 59.75% | 72.70% | 59.49% | – | – | – |
| ablation_training | ablation_training | 89.83% | 89.82% | 90.51% | 90.50% | +16.84 | +16.84 | – |
| ablation_training | ablation_training | 90.25% | 90.23% | 90.06% | 90.03% | +0.42 | +17.26 | – |

Agent decisions:

1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing the large model on the most accurate mesh topology with a larger batch size to see if it can beat the baseline within the accuracy threshold.
1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing a higher learning rate and trimmed mean aggregation on the best-performing configuration to see if it can further improve accuracy.
1. finish_workflow chosen by policy_slm_direct: SLM Agent: finish. No further configuration changes are likely to improve validation accuracy by at least 0.005 given the current best result of 0.9025.

Model left on every worker: ablation_training (worker5), global val 90.27%, test 90.04%, installed.
