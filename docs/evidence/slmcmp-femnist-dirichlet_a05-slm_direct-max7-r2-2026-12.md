# Agentic end-to-end supervisor runs: FEMNIST, 3 seeds

Generated 2026-12-17 19:24 UTC by `scripts/paper_campaign.py`.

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
| Baseline test accuracy | 69.00% ± 1.14 |
| Best model test accuracy | 83.25% ± 0.51 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 83.25% ± 0.49 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 67.40% | ablation_training | mesh | 133,150 | 82.59% ± 0.01% | n/a | 0 / 0 / 0 | 0.34 h |
| 17 | completed | 69.91% | ablation_training | mesh | 133,150 | 83.32% ± 0.01% | n/a | 0 / 0 / 0 | 0.34 h |
| 42 | completed | 69.70% | ablation_training | mesh | 133,150 | 83.84% ± 0.03% | n/a | 0 / 0 / 0 | 0.37 h |

### Seed 2026 (run `47d78449-1ef7-48fd-8fd5-f970a3eb243a`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 67.87% | 67.40% ± 2.44% | 75.65% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs32 | 133,150 | 83.67% | 82.59% ± 0.01% | 82.89% |
| ablation_training | completed | mesh | large-cnn3-lr3x-bs64 | 133,150 | 83.40% | 82.46% ± 0.02% | 82.38% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 67.87% | 62.44% | 67.40% | 62.21% | – | – | – |
| ablation_training | ablation_training | 83.67% | 83.63% | 82.59% | 82.57% | +15.80 | +15.80 | – |
| ablation_training | ablation_training | 83.40% | 83.36% | 82.46% | 82.44% | -0.28 | +15.53 | – |

Agent decisions:

1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing the large model on the mesh topology to see if it can achieve higher accuracy despite sending significantly more data.
1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing a higher learning rate and larger batch size on the best-performing configuration to see if they yield further accuracy gains.
1. finish_workflow chosen by policy_slm_direct: SLM Agent: finish. No further configuration changes are likely to improve validation accuracy by at least 0.005 given the diminishing returns of increasing learning rate or batch size and the high cost of testing other topologies.

Model left on every worker: ablation_training (worker1), global val 83.73%, test 82.61%, installed.

### Seed 17 (run `c81f4e71-1c51-4b92-91bd-1c2786bdd7bb`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 70.15% | 69.91% ± 1.90% | 76.29% |
| ablation_training | completed | mesh | large-cnn3-lr3x-bs64 | 133,150 | 82.65% | 83.14% ± 0.02% | 82.76% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs32 | 133,150 | 83.38% | 83.32% ± 0.01% | 82.36% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 70.15% | 67.63% | 69.91% | 67.50% | – | – | – |
| ablation_training | ablation_training | 82.65% | 82.61% | 83.14% | 83.11% | +12.50 | +12.50 | – |
| ablation_training | ablation_training | 83.38% | 83.35% | 83.32% | 83.30% | +0.73 | +13.23 | – |

Agent decisions:

1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing the large model on the most accurate mesh topology with higher learning rate and batch size to maximize potential accuracy gains.
1. ablation_training chosen by policy_slm_direct: SLM Agent: Since the current best trial already achieved 0.8265 accuracy with the largest possible model, densest topology, and highest learning rate/batch size, no further configuration changes are likely to improve validation accuracy by at least 0.00
1. finish_workflow chosen by policy_slm_direct: SLM Agent: finish. Further trials are unlikely to improve validation accuracy by at least 0.005 given the current best result of 0.8338 and the diminishing returns observed in previous adjustments.

Model left on every worker: ablation_training (worker1), global val 83.40%, test 83.33%, installed.

### Seed 42 (run `17eed33c-537f-412b-aa02-6399c530f719`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 70.18% | 69.70% ± 3.39% | 78.80% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs64 | 133,150 | 83.23% | 82.78% ± 0.02% | 82.13% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs32 | 133,150 | 84.11% | 83.84% ± 0.03% | 82.91% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 70.18% | 62.96% | 69.70% | 62.60% | – | – | – |
| ablation_training | ablation_training | 83.23% | 83.20% | 82.78% | 82.76% | +13.05 | +13.05 | – |
| ablation_training | ablation_training | 84.11% | 84.05% | 83.84% | 83.79% | +0.88 | +13.93 | – |

Agent decisions:

1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing the large model on the mesh topology to see if it can beat the baseline accuracy despite sending significantly more data.
1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing a smaller batch size on the same high-performing configuration to see if it improves accuracy without increasing data transfer.
1. finish_workflow chosen by policy_slm_direct: SLM Agent: finish. Further trials are unlikely to improve validation accuracy by at least 0.005 given the diminishing returns of changing batch size and the high cost of testing other topologies or models.

Model left on every worker: ablation_training (worker5), global val 84.15%, test 83.81%, installed.
