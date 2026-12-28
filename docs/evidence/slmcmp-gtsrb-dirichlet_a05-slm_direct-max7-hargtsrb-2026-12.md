# Agentic end-to-end supervisor runs: GTSRB, 3 seeds

Generated 2026-12-28 06:34 UTC by `scripts/paper_campaign.py`.

Each seed is one independent run of the autonomous supervisor on the real
8-Jetson cluster. The on-device SLM (Qwen3.5 4B on the master Jetson) chooses
every improvement step from the allowed tools; fixed rules only start the
baseline, compress a model that met the target and stop the run. Accuracy is
the coordinator's global evaluation of every worker's model on the official
test split (mean over the 8 workers); decisions use the global validation split.

## Goal

| Setting | Value |
|---|---|
| dataset | gtsrb |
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
| Baseline test accuracy | 82.11% ± 0.75 |
| Best model test accuracy | 97.31% ± 0.20 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 97.32% ± 0.19 |
| Target met (seeds) | 3 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 82.60% | ablation_training | mesh | 132,715 | 97.58% ± 0.01% | n/a | 0 / 0 / 0 | 0.24 h |
| 17 | completed | 81.05% | ablation_training | mesh | 132,715 | 97.24% ± 0.04% | n/a | 0 / 0 / 0 | 0.38 h |
| 42 | completed | 82.67% | ablation_training | mesh | 132,715 | 97.12% ± 0.03% | n/a | 0 / 0 / 0 | 0.27 h |

### Seed 2026 (run `4359c070-a113-4d7c-9b58-b12586f53287`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 33,643 | 87.91% | 82.60% ± 3.73% | 91.81% |
| ablation_training | completed | mesh | large-cnn3-lr3x-bs32 | 132,715 | 99.89% | 97.58% ± 0.01% | 99.76% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 87.91% | 80.85% | 82.60% | 75.84% | – | – | – |
| ablation_training | ablation_training | 99.89% | 99.87% | 97.58% | 97.56% | +11.98 | +11.98 | – |

Agent decisions:

1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing the large model on the most accurate topology with higher learning rate to see if it can beat the baseline accuracy.
1. finish_workflow chosen by policy_slm_direct: SLM Agent repeated a trained configuration.

Model left on every worker: ablation_training (worker1), global val 99.90%, test 97.59%, installed.

### Seed 17 (run `1d5e1529-1815-4e2c-9487-c928b25cd400`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 33,643 | 86.27% | 81.05% ± 2.30% | 91.34% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs32 | 132,715 | 99.78% | 97.24% ± 0.04% | 99.83% |
| ablation_training | completed | mesh | large-cnn3-lr3x-bs32 | 132,715 | 99.64% | 96.77% ± 0.02% | 99.73% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 86.27% | 81.64% | 81.05% | 76.60% | – | – | – |
| ablation_training | ablation_training | 99.78% | 99.77% | 97.24% | 97.15% | +13.50 | +13.50 | – |
| ablation_training | ablation_training | 99.64% | 99.62% | 96.77% | 96.75% | -0.14 | +13.36 | – |

Agent decisions:

1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing the large model on the mesh topology to see if it can beat the baseline accuracy despite higher communication costs.
1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing a higher learning rate on the best-performing configuration to see if it can further improve accuracy without exceeding the 0.005 threshold.
1. finish_workflow chosen by policy_slm_direct: SLM Agent: finish. No further trials are likely to exceed the current best accuracy of 0.9978 by at least 0.005 given that all previous variations resulted in lower performance.

Model left on every worker: ablation_training (worker2), global val 99.80%, test 97.19%, installed.

### Seed 42 (run `15b84196-c30c-46b4-8dd6-0bf0167ddf85`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 33,643 | 86.59% | 82.67% ± 3.42% | 93.52% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs32 | 132,715 | 99.67% | 97.12% ± 0.03% | 99.71% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 86.59% | 81.31% | 82.67% | 76.95% | – | – | – |
| ablation_training | ablation_training | 99.67% | 99.64% | 97.12% | 97.09% | +13.09 | +13.09 | – |

Agent decisions:

1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing the large model on the mesh topology to see if it can beat the baseline accuracy despite higher data costs.
1. finish_workflow chosen by policy_slm_direct: SLM Agent repeated a trained configuration.

Model left on every worker: ablation_training (worker5), global val 99.72%, test 97.18%, installed.
