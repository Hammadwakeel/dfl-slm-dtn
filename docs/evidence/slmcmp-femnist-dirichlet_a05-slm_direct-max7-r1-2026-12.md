# Agentic end-to-end supervisor runs: FEMNIST, 3 seeds

Generated 2026-12-17 16:00 UTC by `scripts/paper_campaign.py`.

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
| Baseline test accuracy | 69.16% ± 1.06 |
| Best model test accuracy | 82.97% ± 0.16 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 82.99% ± 0.15 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 67.66% | ablation_training | mesh | 133,150 | 82.80% ± 0.02% | n/a | 0 / 0 / 0 | 0.36 h |
| 17 | completed | 69.94% | ablation_training | mesh | 133,150 | 82.93% ± 0.02% | n/a | 0 / 0 / 0 | 0.36 h |
| 42 | completed | 69.88% | ablation_training | mesh | 133,150 | 83.19% ± 0.02% | n/a | 0 / 0 / 0 | 0.38 h |

### Seed 2026 (run `262bf358-3123-4629-9ef7-2d19cf293087`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 68.05% | 67.66% ± 1.89% | 76.35% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs32 | 133,150 | 83.13% | 82.80% ± 0.02% | 82.37% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs64 | 133,150 | 82.80% | 82.00% ± 0.01% | 82.38% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 68.05% | 64.89% | 67.66% | 64.43% | – | – | – |
| ablation_training | ablation_training | 83.13% | 83.08% | 82.80% | 82.76% | +15.08 | +15.08 | – |
| ablation_training | ablation_training | 82.80% | 82.76% | 82.00% | 81.98% | -0.33 | +14.75 | – |

Agent decisions:

1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing the large model on the mesh topology to see if the higher parameter count and data volume can overcome non-IID effects and improve accuracy over the baseline.
1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing batch size 64 on the current best configuration to see if larger batches improve accuracy without exceeding the data budget threshold.
1. finish_workflow chosen by policy_slm_direct: SLM Agent: finish. No further configuration changes are likely to improve validation accuracy by at least 0.005 given the diminishing returns of larger batch sizes and the high cost of testing other topologies or models.

Model left on every worker: ablation_training (worker6), global val 83.18%, test 82.84%, installed.

### Seed 17 (run `40423ae7-87ee-4778-b14a-316e94b5270f`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 69.85% | 69.94% ± 2.21% | 76.11% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs32 | 133,150 | 83.14% | 82.83% ± 0.02% | 82.43% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs64 | 133,150 | 83.41% | 82.93% ± 0.02% | 82.15% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 69.85% | 66.54% | 69.94% | 66.50% | – | – | – |
| ablation_training | ablation_training | 83.14% | 83.10% | 82.83% | 82.81% | +13.29 | +13.29 | – |
| ablation_training | ablation_training | 83.41% | 83.36% | 82.93% | 82.89% | +0.26 | +13.55 | – |

Agent decisions:

1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing the large model on the mesh topology to see if it can beat the baseline accuracy despite higher data costs.
1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing batch size 64 on the best-performing configuration to see if larger batches improve accuracy without exceeding the 0.005 threshold.
1. finish_workflow chosen by policy_slm_direct: SLM Agent: finish. Further trials are unlikely to improve validation accuracy by at least 0.005 given the diminishing returns of larger batch sizes and the high cost of testing other topologies or models.

Model left on every worker: ablation_training (worker2), global val 83.43%, test 82.95%, installed.

### Seed 42 (run `dc41c820-80c8-472d-8a74-0e6c64be3c27`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 70.17% | 69.88% ± 3.80% | 79.22% |
| ablation_training | completed | mesh | large-cnn3-lr3x-bs64 | 133,150 | 83.39% | 83.19% ± 0.02% | 83.11% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs32 | 133,150 | 83.15% | 83.27% ± 0.01% | 83.16% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 70.17% | 62.56% | 69.88% | 62.11% | – | – | – |
| ablation_training | ablation_training | 83.39% | 83.36% | 83.19% | 83.17% | +13.21 | +13.21 | – |
| ablation_training | ablation_training | 83.15% | 83.11% | 83.27% | 83.26% | -0.24 | +12.98 | – |

Agent decisions:

1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing the large model on the most accurate mesh topology with higher learning rate and batch size to maximize potential accuracy gains.
1. ablation_training chosen by policy_slm_direct: SLM Agent: Since the current best trial already achieved 0.8339 accuracy with the largest model, densest topology, and highest learning rate, no further configuration changes are likely to improve validation accuracy by at least 0.005.
1. finish_workflow chosen by policy_slm_direct: SLM Agent: finish. No further configuration changes are likely to improve validation accuracy by at least 0.005 given the trial budget and diminishing returns on hyperparameter tuning.

Model left on every worker: ablation_training (worker3), global val 83.41%, test 83.20%, installed.
