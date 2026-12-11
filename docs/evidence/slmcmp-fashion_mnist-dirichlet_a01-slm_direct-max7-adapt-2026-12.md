# Agentic end-to-end supervisor runs: FASHION_MNIST, 3 seeds

Generated 2026-12-10 22:10 UTC by `scripts/paper_campaign.py`.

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
| decision_policy | slm_direct |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 43.47% ± 3.98 |
| Best model test accuracy | 78.40% ± 5.83 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 78.44% ± 5.86 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 38.92% | ablation_training | mesh | 129,770 | 70.16% ± 0.06% | n/a | 0 / 0 / 0 | 0.32 h |
| 17 | completed | 42.87% | ablation_training | mesh | 129,770 | 82.71% ± 0.05% | n/a | 0 / 0 / 0 | 0.31 h |
| 42 | completed | 48.62% | ablation_training | mesh | 129,770 | 82.33% ± 0.06% | n/a | 0 / 0 / 0 | 0.31 h |

### Seed 2026 (run `a8fcf223-d374-4606-bda2-3be3850a722f`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 39.17% | 38.92% ± 12.65% | 66.05% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs64 | 129,770 | 70.43% | 70.16% ± 0.06% | 72.13% |
| ablation_training | completed | mesh | large-cnn3-lr3x-bs64 | 129,770 | 69.61% | 69.86% ± 0.02% | 71.25% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 39.17% | 22.93% | 38.92% | 22.60% | – | – | – |
| ablation_training | ablation_training | 70.43% | 70.38% | 70.16% | 70.06% | +31.26 | +31.26 | – |
| ablation_training | ablation_training | 69.61% | 69.55% | 69.86% | 69.82% | -0.82 | +30.45 | – |

Agent decisions:

1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing the large model on the most accurate mesh topology with increased batch size to see if it can beat the baseline within the 0.005 threshold.
1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing a higher learning rate on the best-performing configuration to see if it can further improve accuracy without exceeding the 0.005 threshold.
1. finish_workflow chosen by policy_slm_direct: SLM Agent: finish. All remaining configuration changes are unlikely to improve validation accuracy by at least 0.005 given the current best result of 0.7043.

Model left on every worker: ablation_training (worker2), global val 70.47%, test 70.15%, installed.

### Seed 17 (run `429d5184-3bc9-4074-978d-c7457c061e65`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 43.31% | 42.87% ± 6.61% | 66.64% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs64 | 129,770 | 83.97% | 82.71% ± 0.05% | 84.59% |
| ablation_training | completed | mesh | large-cnn3-lr3x-bs64 | 129,770 | 83.81% | 82.93% ± 0.04% | 84.04% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 43.31% | 35.90% | 42.87% | 34.55% | – | – | – |
| ablation_training | ablation_training | 83.97% | 83.85% | 82.71% | 82.59% | +40.67 | +40.67 | – |
| ablation_training | ablation_training | 83.81% | 83.75% | 82.93% | 82.88% | -0.17 | +40.50 | – |

Agent decisions:

1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing the large model on the most accurate mesh topology with increased batch size to see if it can beat the baseline within the 0.005 threshold.
1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing a higher learning rate on the best-performing configuration to see if it can further improve accuracy without exceeding the 0.005 threshold.
1. finish_workflow chosen by policy_slm_direct: SLM Agent: finish. Further trials are unlikely to improve validation accuracy by at least 0.005 given the current best result of 0.8397 and the observed negative impact of changing lr_factor or batch size.

Model left on every worker: ablation_training (worker2), global val 84.07%, test 82.72%, installed.

### Seed 42 (run `82d4d66b-97a2-48c6-a5bb-d72b81f5037f`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 48.75% | 48.62% ± 7.17% | 51.24% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs64 | 129,770 | 81.63% | 82.33% ± 0.06% | 84.70% |
| ablation_training | completed | mesh | large-cnn3-lr3x-bs64 | 129,770 | 81.28% | 81.28% ± 0.02% | 83.60% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 48.75% | 34.08% | 48.62% | 34.35% | – | – | – |
| ablation_training | ablation_training | 81.63% | 81.53% | 82.33% | 82.24% | +32.87 | +32.87 | – |
| ablation_training | ablation_training | 81.28% | 81.23% | 81.28% | 81.26% | -0.35 | +32.52 | – |

Agent decisions:

1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing the large model on the most accurate mesh topology with increased batch size to see if it can beat the baseline within the 0.005 threshold.
1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing a higher learning rate on the best-performing configuration to see if it can further improve accuracy without exceeding the 0.005 threshold.
1. finish_workflow chosen by policy_slm_direct: SLM Agent: finish. All remaining configuration changes are unlikely to improve validation accuracy by at least 0.005 given the current best result of 0.8163.

Model left on every worker: ablation_training (worker6), global val 81.70%, test 82.45%, installed.
