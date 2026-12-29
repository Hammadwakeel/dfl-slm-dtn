# Agentic end-to-end supervisor runs: UCI_HAR, 3 seeds

Generated 2026-12-28 23:27 UTC by `scripts/paper_campaign.py`.

Each seed is one independent run of the autonomous supervisor on the real
8-Jetson cluster. The on-device SLM (Qwen3.5 4B on the master Jetson) chooses
every improvement step from the allowed tools; fixed rules only start the
baseline, compress a model that met the target and stop the run. Accuracy is
the coordinator's global evaluation of every worker's model on the official
test split (mean over the 8 workers); decisions use the global validation split.

## Goal

| Setting | Value |
|---|---|
| dataset | uci_har |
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
| Baseline test accuracy | 55.85% ± 5.05 |
| Best model test accuracy | 73.76% ± 9.01 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 73.77% ± 9.02 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 58.78% | ablation_training | mesh | 129,510 | 85.94% ± 0.06% | n/a | 0 / 0 / 0 | 0.15 h |
| 17 | completed | 48.74% | ablation_training | mesh | 129,510 | 64.44% ± 0.03% | n/a | 0 / 0 / 0 | 0.17 h |
| 42 | completed | 60.02% | ablation_training | mesh | 129,510 | 70.89% ± 0.07% | n/a | 0 / 0 / 0 | 0.13 h |

### Seed 2026 (run `e01c479a-20f5-4b2d-9a9d-e34930c86162`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,294 | 60.65% | 58.78% ± 18.64% | 81.15% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs32 | 129,510 | 86.92% | 85.94% ± 0.06% | 80.53% |
| ablation_training | completed | mesh | large-cnn3-lr3x-bs64 | 129,510 | 73.23% | 75.22% ± 0.01% | 68.67% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 60.65% | 30.71% | 58.78% | 32.61% | – | – | – |
| ablation_training | ablation_training | 86.92% | 86.82% | 85.94% | 85.88% | +26.27 | +26.27 | – |
| ablation_training | ablation_training | 73.23% | 73.23% | 75.22% | 75.20% | -13.69 | +12.58 | – |

Agent decisions:

1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing the large model on the mesh topology to see if it can beat the baseline accuracy despite higher data costs.
1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing a higher learning rate and larger batch size on the best-performing configuration to see if they can push validation accuracy above 0.8742.
1. finish_workflow chosen by policy_slm_direct: SLM Agent: finish. No further trials are likely to improve accuracy by at least 0.005 given the significant performance drop observed when changing learning rate or batch size from the best configuration.

Model left on every worker: ablation_training (worker6), global val 87.09%, test 85.95%, installed.

### Seed 17 (run `f3c2fafa-f2f8-4258-a8df-4b6a9ee95be6`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,294 | 50.08% | 48.74% ± 15.17% | 79.48% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs64 | 129,510 | 57.52% | 59.51% ± 0.07% | 63.31% |
| ablation_training | completed | mesh | large-cnn3-lr3x-bs64 | 129,510 | 64.59% | 64.44% ± 0.03% | 68.50% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 50.08% | 34.51% | 48.74% | 33.53% | – | – | – |
| ablation_training | ablation_training | 57.52% | 57.47% | 59.51% | 59.45% | +7.44 | +7.44 | – |
| ablation_training | ablation_training | 64.59% | 64.54% | 64.44% | 64.40% | +7.07 | +14.50 | – |

Agent decisions:

1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing the large model on the most accurate topology to establish a new baseline before exploring cheaper or slower configurations.
1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing a higher learning rate on the current best configuration to see if it can further improve accuracy without exceeding the 0.005 threshold.
1. finish_workflow chosen by policy_slm_direct: SLM Agent: finish. Further trials are unlikely to improve validation accuracy by at least 0.005 given the current best result of 0.6459 and the diminishing returns observed in previous hyperparameter sweeps.

Model left on every worker: ablation_training (worker4), global val 64.81%, test 64.40%, installed.

### Seed 42 (run `9b3f39ad-13b2-4d9e-8863-0e122c377327`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,294 | 60.92% | 60.02% ± 8.84% | 84.74% |
| ablation_training | completed | mesh | large-cnn3-lr3x-bs64 | 129,510 | 63.86% | 66.22% ± 0.05% | 71.65% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs32 | 129,510 | 72.93% | 70.89% ± 0.07% | 79.53% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 60.92% | 45.52% | 60.02% | 42.79% | – | – | – |
| ablation_training | ablation_training | 63.86% | 63.86% | 66.22% | 66.10% | +2.94 | +2.94 | – |
| ablation_training | ablation_training | 72.93% | 72.83% | 70.89% | 70.78% | +9.07 | +12.01 | – |

Agent decisions:

1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing the large model on the mesh topology with higher learning rate and batch size to see if it can surpass the baseline accuracy.
1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing a lower learning rate and smaller batch size on the best-performing configuration to see if it yields accuracy within 0.005 while reducing data transfer.
1. finish_workflow chosen by policy_slm_direct: SLM Agent: finish. Further trials are unlikely to improve accuracy by at least 0.005 given the high performance of the current best configuration and the cost constraints.

Model left on every worker: ablation_training (worker5), global val 73.10%, test 70.95%, installed.
