# Agentic end-to-end supervisor runs: FEMNIST, 3 seeds

Generated 2026-12-17 21:52 UTC by `scripts/paper_campaign.py`.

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
| Baseline test accuracy | 69.22% ± 1.32 |
| Best model test accuracy | 82.91% ± 0.37 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 82.91% ± 0.35 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 67.64% | ablation_training | mesh | 133,150 | 82.45% ± 0.02% | n/a | 0 / 0 / 0 | 0.22 h |
| 17 | completed | 70.87% | ablation_training | mesh | 133,150 | 82.92% ± 0.01% | n/a | 0 / 0 / 0 | 0.31 h |
| 42 | completed | 69.15% | ablation_training | mesh | 133,150 | 83.36% ± 0.02% | n/a | 0 / 0 / 0 | 0.37 h |

### Seed 2026 (run `3bf3b076-e46f-4e43-b784-eb711c049848`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 68.14% | 67.64% ± 3.56% | 76.14% |
| ablation_training | completed | mesh | large-cnn3-lr3x-bs64 | 133,150 | 83.21% | 82.45% ± 0.02% | 82.44% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 68.14% | 59.88% | 67.64% | 59.06% | – | – | – |
| ablation_training | ablation_training | 83.21% | 83.18% | 82.45% | 82.41% | +15.07 | +15.07 | – |

Agent decisions:

1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing the large model on the most accurate mesh topology with higher learning rate and batch size to maximize potential accuracy gains.
1. finish_workflow chosen by policy_slm_direct: SLM Agent repeated a trained configuration.

Model left on every worker: ablation_training (worker1), global val 83.23%, test 82.49%, installed.

### Seed 17 (run `2e0807fa-2edd-499f-8c19-e451262dcf86`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 70.89% | 70.87% ± 2.56% | 76.79% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs64 | 133,150 | 82.69% | 82.94% ± 0.02% | 82.55% |
| ablation_training | completed | mesh | large-cnn3-lr3x-bs64 | 133,150 | 82.77% | 82.92% ± 0.01% | 82.82% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 70.89% | 68.01% | 70.87% | 67.69% | – | – | – |
| ablation_training | ablation_training | 82.69% | 82.65% | 82.94% | 82.92% | +11.81 | +11.81 | – |
| ablation_training | ablation_training | 82.77% | 82.75% | 82.92% | 82.90% | +0.08 | +11.89 | – |

Agent decisions:

1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing the large model on the most accurate mesh topology to maximize potential gains before exploring cheaper or slower configurations.
1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing a higher learning rate on the current best configuration to see if it can further improve accuracy without exceeding the 0.005 threshold.
1. finish_workflow chosen by policy_slm_direct: SLM Agent: finish. No further configuration changes are likely to improve validation accuracy by at least 0.005 given the diminishing returns of increasing lr_factor and the high cost of testing other topologies.

Model left on every worker: ablation_training (worker4), global val 82.80%, test 82.90%, installed.

### Seed 42 (run `720700d4-a0d7-47b4-bae2-a435607ae48b`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 69.25% | 69.15% ± 3.97% | 78.10% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs32 | 133,150 | 84.32% | 83.36% ± 0.02% | 82.97% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs64 | 133,150 | 83.32% | 83.04% ± 0.02% | 82.62% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 69.25% | 59.63% | 69.15% | 59.93% | – | – | – |
| ablation_training | ablation_training | 84.32% | 84.30% | 83.36% | 83.33% | +15.07 | +15.07 | – |
| ablation_training | ablation_training | 83.32% | 83.30% | 83.04% | 83.03% | -1.00 | +14.08 | – |

Agent decisions:

1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing the large model on the mesh topology to see if it can beat the baseline accuracy despite higher data costs.
1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing batch size 64 on the best-performing configuration to see if larger batches improve accuracy without exceeding the 0.005 threshold.
1. finish_workflow chosen by policy_slm_direct: SLM Agent: finish. Further trials are unlikely to improve accuracy by at least 0.005 given that larger batch sizes reduced performance and other topologies or models would require significant accuracy gains to justify their higher data costs.

Model left on every worker: ablation_training (worker3), global val 84.33%, test 83.35%, installed.
