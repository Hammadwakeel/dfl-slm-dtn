# Agentic end-to-end supervisor runs: GTSRB, 3 seeds

Generated 2026-12-29 16:43 UTC by `scripts/paper_campaign.py`.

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
| dataset_split | dirichlet_a07 |
| rounds | 15 |
| local_epochs | 5 |
| measure_each_step | True |
| decision_policy | slm_direct |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 85.71% ± 0.90 |
| Best model test accuracy | 97.78% ± 0.11 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 97.76% ± 0.13 |
| Target met (seeds) | 3 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 86.01% | ablation_training | mesh | 132,715 | 97.75% ± 0.05% | n/a | 0 / 0 / 0 | 0.35 h |
| 17 | completed | 86.63% | ablation_training | mesh | 132,715 | 97.92% ± 0.01% | n/a | 0 / 0 / 0 | 0.24 h |
| 42 | completed | 84.49% | ablation_training | mesh | 132,715 | 97.65% ± 0.05% | n/a | 0 / 0 / 0 | 0.36 h |

### Seed 2026 (run `d489c37a-6df9-4a14-9118-386372d86b29`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 33,643 | 90.49% | 86.01% ± 2.33% | 93.34% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs32 | 132,715 | 99.94% | 97.75% ± 0.05% | 99.82% |
| ablation_training | completed | mesh | large-cnn3-lr3x-bs32 | 132,715 | 99.85% | 97.30% ± 0.08% | 99.87% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 90.49% | 86.28% | 86.01% | 83.02% | – | – | – |
| ablation_training | ablation_training | 99.94% | 99.92% | 97.75% | 97.70% | +9.45 | +9.45 | – |
| ablation_training | ablation_training | 99.85% | 99.82% | 97.30% | 97.13% | -0.09 | +9.37 | – |

Agent decisions:

1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing the large model on the mesh topology to see if it can beat the baseline accuracy despite higher data costs.
1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing a higher learning rate on the best-performing configuration to see if it can further improve accuracy without exceeding the 0.005 threshold.
1. finish_workflow chosen by policy_slm_direct: SLM Agent: finish. No further configuration changes are likely to improve validation accuracy by at least 0.005 given the optimal trial has already achieved near-perfect performance on the most effective topology and model combination.

Model left on every worker: ablation_training (worker1), global val 99.95%, test 97.72%, installed.

### Seed 17 (run `a59bec4a-80bb-48f7-947f-11b5fabdf22b`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 33,643 | 91.40% | 86.63% ± 2.48% | 94.14% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs32 | 132,715 | 99.92% | 97.92% ± 0.01% | 99.88% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 91.40% | 87.61% | 86.63% | 83.10% | – | – | – |
| ablation_training | ablation_training | 99.92% | 99.92% | 97.92% | 97.90% | +8.52 | +8.52 | – |

Agent decisions:

1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing the large model on the most accurate mesh topology to establish a new baseline before exploring cheaper or slower configurations.
1. finish_workflow chosen by policy_slm_direct: SLM Agent: finish. The current best trial achieved 0.9992 accuracy with the large model on a mesh topology, and no further configurations are likely to improve this result by at least 0.005 given the high performance already reached.

Model left on every worker: ablation_training (worker1), global val 99.92%, test 97.94%, installed.

### Seed 42 (run `ebdc023b-fbc0-489a-ac25-afac304e9e4c`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 33,643 | 89.63% | 84.49% ± 1.83% | 93.45% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs32 | 132,715 | 99.57% | 97.41% ± 0.02% | 99.76% |
| ablation_training | completed | mesh | large-cnn3-lr3x-bs32 | 132,715 | 99.69% | 97.65% ± 0.05% | 99.82% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 89.63% | 86.81% | 84.49% | 81.12% | – | – | – |
| ablation_training | ablation_training | 99.57% | 99.57% | 97.41% | 97.38% | +9.94 | +9.94 | – |
| ablation_training | ablation_training | 99.69% | 99.64% | 97.65% | 97.55% | +0.12 | +10.06 | – |

Agent decisions:

1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing the large model on the mesh topology to see if it can beat the baseline accuracy despite higher communication costs.
1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing a higher learning rate on the best-performing configuration to see if it can further improve accuracy without exceeding the 0.005 threshold.
1. finish_workflow chosen by policy_slm_direct: SLM Agent: finish. Further trials are unlikely to improve validation accuracy by at least 0.005 given the current best result of 0.9969 and the limited parameter space remaining.

Model left on every worker: ablation_training (worker1), global val 99.72%, test 97.62%, installed.
