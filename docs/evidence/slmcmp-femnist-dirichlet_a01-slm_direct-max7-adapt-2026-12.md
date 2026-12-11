# Agentic end-to-end supervisor runs: FEMNIST, 3 seeds

Generated 2026-12-11 03:00 UTC by `scripts/paper_campaign.py`.

Each seed is one independent run of the autonomous supervisor on the real
8-Jetson cluster. The on-device SLM (Qwen3.5 4B on the master Jetson) chooses
every improvement step from the allowed tools; fixed rules only start the
baseline, compress a model that met the target and stop the run. Accuracy is
the coordinator's global evaluation of every worker's model on the official
test split (mean over the 8 workers); decisions use the global validation split.

## Goal

| Setting | Value |
|---|---|
| dataset | femnist |
| target_accuracy | 0.995 |
| max_experiments | 7 |
| time_budget_minutes | 720 |
| dataset_split | dirichlet_a01 |
| rounds | 15 |
| local_epochs | 5 |
| measure_each_step | True |
| decision_policy | slm_direct |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 37.31% ± 2.51 |
| Best model test accuracy | 72.71% ± 1.62 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 72.72% ± 1.63 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 39.72% | ablation_training | mesh | 133,150 | 74.66% ± 0.01% | n/a | 0 / 0 / 0 | 0.34 h |
| 17 | completed | 33.85% | ablation_training | mesh | 133,150 | 72.78% ± 0.03% | n/a | 0 / 0 / 0 | 0.41 h |
| 42 | completed | 38.37% | ablation_training | mesh | 133,150 | 70.68% ± 0.03% | n/a | 0 / 0 / 0 | 0.54 h |

### Seed 2026 (run `9fa3a52f-eb76-4c98-913d-c3cf240bdeda`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 39.98% | 39.72% ± 3.46% | 56.69% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs64 | 133,150 | 73.59% | 73.80% ± 0.01% | 72.09% |
| ablation_training | completed | mesh | large-cnn3-lr3x-bs64 | 133,150 | 74.06% | 74.66% ± 0.01% | 73.34% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 39.98% | 34.66% | 39.72% | 33.95% | – | – | – |
| ablation_training | ablation_training | 73.59% | 73.55% | 73.80% | 73.78% | +33.61 | +33.61 | – |
| ablation_training | ablation_training | 74.06% | 74.03% | 74.66% | 74.65% | +0.47 | +34.08 | – |

Agent decisions:

1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing the large model on the most accurate mesh topology with increased batch size to see if it can beat the baseline accuracy.
1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing a higher learning rate on the best-performing configuration to see if it can further improve accuracy without exceeding the 0.005 threshold.
1. finish_workflow chosen by policy_slm_direct: SLM Agent: finish. Further trials are unlikely to improve accuracy by at least 0.005 given the diminishing returns of increasing lr_factor and the high cost of testing other configurations.

Model left on every worker: ablation_training (worker1), global val 74.11%, test 74.67%, installed.

### Seed 17 (run `16c26945-2d88-4f41-82ae-551df8594c9d`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 34.08% | 33.85% ± 4.80% | 38.22% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs64 | 133,150 | 72.34% | 72.78% ± 0.03% | 68.92% |
| ablation_training | completed | mesh | large-cnn3-lr3x-bs64 | 133,150 | 71.56% | 71.71% ± 0.03% | 67.43% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 34.08% | 27.77% | 33.85% | 27.51% | – | – | – |
| ablation_training | ablation_training | 72.34% | 72.28% | 72.78% | 72.75% | +38.26 | +38.26 | – |
| ablation_training | ablation_training | 71.56% | 71.53% | 71.71% | 71.66% | -0.77 | +37.49 | – |

Agent decisions:

1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing the large model on the most accurate mesh topology with increased batch size to see if it can beat the baseline accuracy.
1. ablation_training chosen by policy_slm_direct: SLM Agent: Increasing the learning rate by a factor of 3 on the best-performing configuration is the next logical step to explore convergence dynamics without changing the topology or model size.
1. finish_workflow chosen by policy_slm_direct: SLM Agent: finish. Further trials are unlikely to improve accuracy by at least 0.005 given that the current best configuration already outperforms all tested variations and no cheaper topology offers comparable performance.

Model left on every worker: ablation_training (worker8), global val 72.41%, test 72.82%, installed.

### Seed 42 (run `b15f580e-a496-4be7-ab71-d24bf115ff40`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 38.16% | 38.37% ± 5.98% | 53.82% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs32 | 133,150 | 69.63% | 69.70% ± 0.04% | 64.37% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs64 | 133,150 | 70.43% | 70.68% ± 0.03% | 66.07% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 38.16% | 28.70% | 38.37% | 29.11% | – | – | – |
| ablation_training | ablation_training | 69.63% | 69.61% | 69.70% | 69.64% | +31.47 | +31.47 | – |
| ablation_training | ablation_training | 70.43% | 70.41% | 70.68% | 70.62% | +0.80 | +32.27 | – |

Agent decisions:

1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing the large model on the most accurate mesh topology to establish a new baseline before exploring cheaper or slower alternatives.
1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing batch size 64 on the best-performing configuration to see if it gains accuracy without exceeding the 0.005 threshold.
1. finish_workflow chosen by policy_slm_direct: SLM Agent repeated a trained configuration.

Model left on every worker: ablation_training (worker1), global val 70.48%, test 70.67%, installed.
