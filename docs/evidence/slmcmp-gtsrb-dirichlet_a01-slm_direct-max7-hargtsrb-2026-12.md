# Agentic end-to-end supervisor runs: GTSRB, 3 seeds

Generated 2026-12-29 23:10 UTC by `scripts/paper_campaign.py`.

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
| dataset_split | dirichlet_a01 |
| rounds | 15 |
| local_epochs | 5 |
| measure_each_step | True |
| decision_policy | slm_direct |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 46.41% ± 2.65 |
| Best model test accuracy | 92.11% ± 1.01 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 92.37% ± 1.23 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 46.40% | ablation_training | mesh | 132,715 | 90.68% ± 0.02% | n/a | 0 / 0 / 0 | 0.41 h |
| 17 | completed | 49.65% | ablation_training | mesh | 132,715 | 92.93% ± 0.77% | n/a | 0 / 0 / 0 | 0.42 h |
| 42 | completed | 43.17% | ablation_training | mesh | 132,715 | 92.72% ± 0.01% | n/a | 0 / 0 / 0 | 0.41 h |

### Seed 2026 (run `412f687a-f675-471e-bd67-702dec85d5a1`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 33,643 | 49.58% | 46.40% ± 7.96% | 55.30% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs32 | 132,715 | 93.07% | 90.68% ± 0.02% | 89.80% |
| ablation_training | completed | mesh | large-cnn3-lr3x-bs32 | 132,715 | 92.68% | 88.97% ± 0.55% | 88.64% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 49.58% | 35.63% | 46.40% | 32.46% | – | – | – |
| ablation_training | ablation_training | 93.07% | 92.99% | 90.68% | 90.65% | +43.49 | +43.49 | – |
| ablation_training | ablation_training | 92.68% | 91.97% | 88.97% | 87.90% | -0.39 | +43.10 | – |

Agent decisions:

1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing the large model on the mesh topology to see if it can achieve higher accuracy than the baseline despite sending more data.
1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing a higher learning rate on the best-performing configuration to see if it can further improve accuracy without exceeding the 0.005 threshold.
1. finish_workflow chosen by policy_slm_direct: SLM Agent: finish. No further configuration changes are likely to improve validation accuracy by at least 0.005 given the diminishing returns of lr_factor=3 and the high cost of other topologies.

Model left on every worker: ablation_training (worker8), global val 93.11%, test 90.72%, installed.

### Seed 17 (run `15fc129d-218b-456b-915e-509241025b11`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 33,643 | 52.10% | 49.65% ± 4.13% | 67.16% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs32 | 132,715 | 92.61% | 89.00% ± 0.07% | 92.65% |
| ablation_training | completed | mesh | large-cnn3-lr3x-bs32 | 132,715 | 96.51% | 92.93% ± 0.77% | 96.13% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 52.10% | 46.39% | 49.65% | 43.71% | – | – | – |
| ablation_training | ablation_training | 92.61% | 92.53% | 89.00% | 88.92% | +40.51 | +40.51 | – |
| ablation_training | ablation_training | 96.51% | 95.31% | 92.93% | 91.47% | +3.90 | +44.41 | – |

Agent decisions:

1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing the large model on the mesh topology to maximize accuracy potential before considering expensive or slower alternatives.
1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing a higher learning rate on the current best configuration to see if it can further improve accuracy without exceeding the 0.005 threshold.
1. finish_workflow chosen by policy_slm_direct: SLM Agent: finish. Further trials are unlikely to improve validation accuracy by at least 0.005 given the current best result of 0.9651 and the high cost of testing new configurations.

Model left on every worker: ablation_training (worker1), global val 97.09%, test 93.67%, installed.

### Seed 42 (run `c2c20908-a72b-4a35-b28e-21dca6fc9afc`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 33,643 | 44.77% | 43.17% ± 7.17% | 63.41% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs32 | 132,715 | 94.19% | 90.45% ± 0.08% | 94.22% |
| ablation_training | completed | mesh | large-cnn3-lr3x-bs32 | 132,715 | 96.45% | 92.72% ± 0.01% | 97.16% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 44.77% | 31.32% | 43.17% | 30.78% | – | – | – |
| ablation_training | ablation_training | 94.19% | 94.06% | 90.45% | 90.32% | +49.43 | +49.43 | – |
| ablation_training | ablation_training | 96.45% | 96.40% | 92.72% | 92.69% | +2.26 | +51.69 | – |

Agent decisions:

1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing the large model on the mesh topology to see if it can beat the baseline accuracy despite higher data transfer costs.
1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing a higher learning rate on the best-performing configuration to see if it can further improve accuracy without exceeding the 0.005 threshold.
1. finish_workflow chosen by policy_slm_direct: SLM Agent: finish. Further trials are unlikely to improve validation accuracy by at least 0.005 given the current best result of 0.9646 and the limited parameter space remaining.

Model left on every worker: ablation_training (worker3), global val 96.53%, test 92.71%, installed.
