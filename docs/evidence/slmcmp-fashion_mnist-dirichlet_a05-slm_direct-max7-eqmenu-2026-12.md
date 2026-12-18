# Agentic end-to-end supervisor runs: FASHION_MNIST, 3 seeds

Generated 2026-12-18 19:25 UTC by `scripts/paper_campaign.py`.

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
| Baseline test accuracy | 78.15% ± 1.90 |
| Best model test accuracy | 90.55% ± 0.28 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 90.54% ± 0.28 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 79.81% | ablation_training | mesh | 129,770 | 90.71% ± 0.01% | n/a | 0 / 0 / 0 | 0.28 h |
| 17 | completed | 79.16% | ablation_training | mesh | 129,770 | 90.79% ± 0.01% | n/a | 0 / 0 / 0 | 0.27 h |
| 42 | completed | 75.49% | ablation_training | mesh | 129,770 | 90.15% ± 0.01% | n/a | 0 / 0 / 0 | 0.23 h |

### Seed 2026 (run `d20dac22-8fc5-4b05-966b-365a1323e859`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 80.05% | 79.81% ± 2.94% | 86.19% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs64 | 129,770 | 90.94% | 90.71% ± 0.01% | 90.71% |
| ablation_training | completed | mesh | large-cnn3-lr3x-bs64 | 129,770 | 90.33% | 90.57% ± 0.01% | 90.67% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 80.05% | 74.88% | 79.81% | 74.81% | – | – | – |
| ablation_training | ablation_training | 90.94% | 90.93% | 90.71% | 90.68% | +10.89 | +10.89 | – |
| ablation_training | ablation_training | 90.33% | 90.27% | 90.57% | 90.55% | -0.61 | +10.28 | – |

Agent decisions:

1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing the large model on the mesh topology with a larger batch size to see if it can exceed the current best accuracy of 0.8005.
1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing a higher learning rate on the current best configuration to see if it can further improve accuracy without exceeding the 0.005 threshold.
1. finish_workflow chosen by policy_slm_direct: SLM Agent: finish. No further configuration changes are likely to improve validation accuracy by at least 0.005 given the exhaustive search of model size, topology, aggregation, sync mode, learning rate, and batch size.

Model left on every worker: ablation_training (worker2), global val 90.95%, test 90.70%, installed.

### Seed 17 (run `78695abf-9c9a-4d03-b121-6bd56f2455e6`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 80.06% | 79.16% ± 3.53% | 83.97% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs32 | 129,770 | 91.45% | 90.79% ± 0.01% | 91.22% |
| ablation_training | completed | mesh | large-cnn3-lr3x-bs64 | 129,770 | 91.33% | 90.35% ± 0.01% | 91.26% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 80.06% | 73.88% | 79.16% | 73.05% | – | – | – |
| ablation_training | ablation_training | 91.45% | 91.42% | 90.79% | 90.77% | +11.39 | +11.39 | – |
| ablation_training | ablation_training | 91.33% | 91.28% | 90.35% | 90.34% | -0.12 | +11.27 | – |

Agent decisions:

1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing the large model on the mesh topology to see if it can beat the baseline accuracy despite higher data transfer costs.
1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing a higher learning rate and larger batch size on the best-performing configuration to see if they can push validation accuracy above 0.9145.
1. finish_workflow chosen by policy_slm_direct: SLM Agent: finish. No further configuration changes are likely to improve validation accuracy by at least 0.005 given the diminishing returns of increasing learning rate and batch size.

Model left on every worker: ablation_training (worker6), global val 91.48%, test 90.77%, installed.

### Seed 42 (run `0795c45d-d759-43a8-a3e9-1a181d5744f1`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 75.75% | 75.49% ± 6.00% | 85.05% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs64 | 129,770 | 89.85% | 90.13% ± 0.02% | 90.57% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs32 | 129,770 | 90.29% | 90.15% ± 0.01% | 90.75% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 75.75% | 65.38% | 75.49% | 64.34% | – | – | – |
| ablation_training | ablation_training | 89.85% | 89.83% | 90.13% | 90.11% | +14.10 | +14.10 | – |
| ablation_training | ablation_training | 90.29% | 90.27% | 90.15% | 90.14% | +0.44 | +14.53 | – |

Agent decisions:

1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing the large model on the mesh topology to see if it can achieve higher accuracy than the baseline small model.
1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing batch size 32 on the current best configuration to see if a smaller batch improves generalization without losing accuracy.
1. finish_workflow chosen by policy_slm_direct: SLM Agent: finish. Further trials are unlikely to improve validation accuracy by at least 0.005 given the current best result of 0.9029 and the limited remaining budget.

Model left on every worker: ablation_training (worker5), global val 90.32%, test 90.14%, installed.
