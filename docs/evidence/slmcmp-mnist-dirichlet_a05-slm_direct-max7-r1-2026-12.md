# Agentic end-to-end supervisor runs: MNIST, 3 seeds

Generated 2026-12-17 10:18 UTC by `scripts/paper_campaign.py`.

Each seed is one independent run of the autonomous supervisor on the real
8-Jetson cluster. The on-device SLM (Qwen3.5 4B on the master Jetson) chooses
every improvement step from the allowed tools; fixed rules only start the
baseline, compress a model that met the target and stop the run. Accuracy is
the coordinator's global evaluation of every worker's model on the official
test split (mean over the 8 workers); decisions use the global validation split.

## Goal

| Setting | Value |
|---|---|
| dataset | mnist |
| target_accuracy | 0.995 |
| max_experiments | 7 |
| time_budget_minutes | 360 |
| dataset_split | dirichlet_a05 |
| rounds | 5 |
| local_epochs | 3 |
| measure_each_step | True |
| decision_policy | slm_direct |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 93.98% ± 2.23 |
| Best model test accuracy | 99.01% ± 0.13 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 99.01% ± 0.12 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 95.81% | ablation_training | mesh | 129,770 | 99.08% ± 0.00% | n/a | 0 / 0 / 0 | 0.22 h |
| 17 | completed | 90.83% | ablation_training | mesh | 129,770 | 98.83% ± 0.00% | n/a | 0 / 0 / 0 | 0.26 h |
| 42 | completed | 95.29% | ablation_training | mesh | 129,770 | 99.11% ± 0.01% | n/a | 0 / 0 / 0 | 0.23 h |

### Seed 2026 (run `2d0d973e-4e0f-4e37-a51d-f3bbedf01ca2`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 95.28% | 95.81% ± 1.29% | 98.09% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs64 | 129,770 | 98.83% | 99.08% ± 0.00% | 98.81% |
| ablation_training | completed | mesh | large-cnn3-lr3x-bs64 | 129,770 | 98.77% | 99.18% ± 0.00% | 98.97% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 95.28% | 92.62% | 95.81% | 93.11% | – | – | – |
| ablation_training | ablation_training | 98.83% | 98.83% | 99.08% | 99.08% | +3.55 | +3.55 | – |
| ablation_training | ablation_training | 98.77% | 98.75% | 99.18% | 99.17% | -0.06 | +3.49 | – |

Agent decisions:

1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing the large model on the mesh topology to see if it can beat the baseline accuracy despite higher communication costs.
1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing a higher learning rate on the best-performing configuration to see if it can further improve accuracy without repeating the exact same setup.
1. finish_workflow chosen by policy_slm_direct: SLM Agent: finish. No further configuration changes are likely to improve validation accuracy by at least 0.005 given the current best result of 0.9883.

Model left on every worker: ablation_training (worker1), global val 98.83%, test 99.08%, installed.

### Seed 17 (run `8bad10e2-1a4c-4bfc-b15e-fe84aecc7ce3`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 90.79% | 90.83% ± 3.87% | 97.01% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs64 | 129,770 | 98.91% | 98.83% ± 0.00% | 98.82% |
| ablation_training | completed | mesh | large-cnn3-lr3x-bs64 | 129,770 | 98.76% | 98.95% ± 0.00% | 98.92% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 90.79% | 85.03% | 90.83% | 85.36% | – | – | – |
| ablation_training | ablation_training | 98.91% | 98.90% | 98.83% | 98.83% | +8.12 | +8.12 | – |
| ablation_training | ablation_training | 98.76% | 98.75% | 98.95% | 98.94% | -0.15 | +7.97 | – |

Agent decisions:

1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing the large model on the best mixing topology with a larger batch size to see if it can beat the baseline accuracy.
1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing a higher learning rate on the current best configuration to see if it can further improve accuracy without exceeding the 0.005 threshold.
1. finish_workflow chosen by policy_slm_direct: SLM Agent: finish. Further trials are unlikely to improve accuracy by at least 0.005 given that the current best configuration already outperforms all tested variations and the budget is exhausted.

Model left on every worker: ablation_training (worker7), global val 98.93%, test 98.84%, installed.

### Seed 42 (run `50c974d7-0c5c-46de-a635-bf80274ea70c`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 94.99% | 95.29% ± 2.74% | 96.12% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs64 | 129,770 | 98.90% | 99.11% ± 0.01% | 98.88% |
| ablation_training | completed | mesh | large-cnn3-lr3x-bs64 | 129,770 | 98.83% | 99.01% ± 0.00% | 98.91% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 94.99% | 89.66% | 95.29% | 90.16% | – | – | – |
| ablation_training | ablation_training | 98.90% | 98.88% | 99.11% | 99.10% | +3.91 | +3.91 | – |
| ablation_training | ablation_training | 98.83% | 98.82% | 99.01% | 99.01% | -0.06 | +3.84 | – |

Agent decisions:

1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing the large model on the mesh topology to see if it can beat the baseline accuracy despite higher data costs.
1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing a higher learning rate on the current best configuration to see if it improves accuracy without exceeding the 0.005 threshold.
1. finish_workflow chosen by policy_slm_direct: SLM Agent: finish. No further configuration changes are likely to improve validation accuracy by at least 0.005 given the diminishing returns of increasing learning rate and the high cost of other variations.

Model left on every worker: ablation_training (worker1), global val 98.90%, test 99.12%, installed.
