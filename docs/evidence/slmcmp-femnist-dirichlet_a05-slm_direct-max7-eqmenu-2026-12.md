# Agentic end-to-end supervisor runs: FEMNIST, 3 seeds

Generated 2026-12-18 21:44 UTC by `scripts/paper_campaign.py`.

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
| dataset_split | dirichlet_a05 |
| rounds | 15 |
| local_epochs | 5 |
| measure_each_step | True |
| decision_policy | slm_direct |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 69.24% ± 1.07 |
| Best model test accuracy | 83.06% ± 0.26 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 83.08% ± 0.27 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 67.74% | ablation_training | mesh | 133,150 | 82.69% ± 0.03% | n/a | 0 / 0 / 0 | 0.38 h |
| 17 | completed | 70.09% | ablation_training | mesh | 133,150 | 83.25% ± 0.02% | n/a | 0 / 0 / 0 | 0.33 h |
| 42 | completed | 69.90% | ablation_training | mesh | 133,150 | 83.24% ± 0.02% | n/a | 0 / 0 / 0 | 0.35 h |

### Seed 2026 (run `29536346-c9ac-47a9-a58a-64d2a3f25f86`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 68.25% | 67.74% ± 1.64% | 76.83% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs32 | 133,150 | 83.38% | 82.69% ± 0.03% | 82.44% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs64 | 133,150 | 83.35% | 82.09% ± 0.02% | 82.33% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 68.25% | 65.76% | 67.74% | 65.54% | – | – | – |
| ablation_training | ablation_training | 83.38% | 83.35% | 82.69% | 82.66% | +15.13 | +15.13 | – |
| ablation_training | ablation_training | 83.35% | 83.31% | 82.09% | 82.06% | -0.02 | +15.10 | – |

Agent decisions:

1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing the large model on the mesh topology to see if it can beat the baseline accuracy despite higher data costs.
1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing a larger batch size on the current best configuration to see if it improves accuracy without exceeding the memory limit.
1. finish_workflow chosen by policy_slm_direct: SLM Agent: finish. No further configuration changes are likely to improve validation accuracy by at least 0.005 given the diminishing returns of larger batch sizes and the high cost of alternative topologies.

Model left on every worker: ablation_training (worker4), global val 83.43%, test 82.70%, installed.

### Seed 17 (run `d8eae008-3895-4595-829a-b8c4b034f427`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 70.47% | 70.09% ± 3.21% | 77.54% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs64 | 133,150 | 82.55% | 82.89% ± 0.02% | 82.20% |
| ablation_training | completed | mesh | large-cnn3-lr3x-bs64 | 133,150 | 83.21% | 83.25% ± 0.02% | 82.65% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 70.47% | 65.86% | 70.09% | 65.40% | – | – | – |
| ablation_training | ablation_training | 82.55% | 82.50% | 82.89% | 82.87% | +12.07 | +12.07 | – |
| ablation_training | ablation_training | 83.21% | 83.16% | 83.25% | 83.23% | +0.67 | +12.74 | – |

Agent decisions:

1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing the large model on the most accurate mesh topology to establish a new baseline before exploring cheaper or slower configurations.
1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing a higher learning rate on the best-performing configuration to see if it can further improve accuracy without exceeding the 0.005 threshold.
1. finish_workflow chosen by policy_slm_direct: SLM Agent: finish. No further configuration changes are likely to improve validation accuracy by at least 0.005 given the diminishing returns of increasing lr_factor and the high cost of testing other topologies or models.

Model left on every worker: ablation_training (worker3), global val 83.25%, test 83.29%, installed.

### Seed 42 (run `98804077-773e-4a9e-be21-d95c64a036a4`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 70.26% | 69.90% ± 4.75% | 78.57% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs32 | 133,150 | 83.70% | 83.24% ± 0.02% | 82.96% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs64 | 133,150 | 83.38% | 83.03% ± 0.01% | 82.95% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 70.26% | 59.09% | 69.90% | 59.07% | – | – | – |
| ablation_training | ablation_training | 83.70% | 83.66% | 83.24% | 83.20% | +13.44 | +13.44 | – |
| ablation_training | ablation_training | 83.38% | 83.35% | 83.03% | 83.02% | -0.31 | +13.13 | – |

Agent decisions:

1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing the large model on the mesh topology to see if it can beat the baseline accuracy despite higher data costs.
1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing batch size 64 on the best-performing configuration to see if larger batches improve accuracy without exceeding the 0.005 threshold.
1. finish_workflow chosen by policy_slm_direct: SLM Agent: finish. No further configuration changes are likely to improve validation accuracy by at least 0.005 given the diminishing returns of larger batch sizes and the high cost of alternative topologies.

Model left on every worker: ablation_training (worker6), global val 83.71%, test 83.26%, installed.
