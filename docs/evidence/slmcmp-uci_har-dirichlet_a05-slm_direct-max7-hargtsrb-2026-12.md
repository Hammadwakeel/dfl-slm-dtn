# Agentic end-to-end supervisor runs: UCI_HAR, 3 seeds

Generated 2026-12-27 19:46 UTC by `scripts/paper_campaign.py`.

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
| dataset_split | dirichlet_a05 |
| rounds | 10 |
| local_epochs | 5 |
| measure_each_step | True |
| decision_policy | slm_direct |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 86.92% ± 1.58 |
| Best model test accuracy | 90.45% ± 0.37 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 90.45% ± 0.38 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 85.80% | ablation_training | mesh | 129,510 | 90.69% ± 0.02% | n/a | 0 / 0 / 0 | 0.12 h |
| 17 | completed | 85.81% | ablation_training | mesh | 129,510 | 90.72% ± 0.02% | n/a | 0 / 0 / 0 | 0.30 h |
| 42 | completed | 89.15% | ablation_training | mesh | 129,510 | 89.93% ± 0.01% | n/a | 0 / 0 / 0 | 0.16 h |

### Seed 2026 (run `487d4e0c-5a66-46a5-a0e4-c08a72958094`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,294 | 89.49% | 85.80% ± 6.33% | 92.57% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs64 | 129,510 | 95.38% | 90.69% ± 0.02% | 95.68% |
| ablation_training | completed | mesh | large-cnn3-lr3x-bs64 | 129,510 | 94.97% | 91.82% ± 0.01% | 94.61% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 89.49% | 76.49% | 85.80% | 72.41% | – | – | – |
| ablation_training | ablation_training | 95.38% | 95.38% | 90.69% | 90.63% | +5.89 | +5.89 | – |
| ablation_training | ablation_training | 94.97% | 94.97% | 91.82% | 91.79% | -0.41 | +5.49 | – |

Agent decisions:

1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing the large model on the most accurate mesh topology to establish a new baseline before exploring cheaper or slower configurations.
1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing a higher learning rate on the best-performing configuration to see if it can further improve accuracy without repeating the exact same setup.
1. finish_workflow chosen by policy_slm_direct: SLM Agent: finish. No further configuration changes are likely to improve validation accuracy by at least 0.005 given the diminishing returns observed in previous trials.

Model left on every worker: ablation_training (worker1), global val 95.38%, test 90.70%, installed.

### Seed 17 (run `e8473e51-507e-451c-bca5-ce2a06f9c93c`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,294 | 90.56% | 85.81% ± 5.48% | 93.88% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs32 | 129,510 | 95.92% | 90.86% ± 0.02% | 95.32% |
| ablation_training | completed | mesh | large-cnn3-lr3x-bs64 | 129,510 | 96.06% | 90.72% ± 0.02% | 95.61% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 90.56% | 75.95% | 85.81% | 73.91% | – | – | – |
| ablation_training | ablation_training | 95.92% | 95.92% | 90.86% | 90.80% | +5.37 | +5.37 | – |
| ablation_training | ablation_training | 96.06% | 96.06% | 90.72% | 90.70% | +0.14 | +5.50 | – |

Agent decisions:

1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing the large model on the most accurate topology to establish a new baseline before exploring cheaper or slower configurations.
1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing a higher learning rate and larger batch size on the best-performing configuration to see if they can push validation accuracy above 0.9592.
1. finish_workflow chosen by policy_slm_direct: SLM Agent: finish. No further configuration changes are likely to improve validation accuracy by at least 0.005 given the diminishing returns of increasing learning rate and batch size.

Model left on every worker: ablation_training (worker1), global val 96.06%, test 90.74%, installed.

### Seed 42 (run `df150fe2-f92d-4d2b-848b-b9ed290d755c`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,294 | 92.41% | 89.15% ± 2.77% | 95.79% |
| ablation_training | completed | mesh | large-cnn3-lr3x-bs64 | 129,510 | 93.61% | 91.95% ± 0.01% | 93.16% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs32 | 129,510 | 93.75% | 89.93% ± 0.01% | 91.18% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 92.41% | 87.64% | 89.15% | 82.59% | – | – | – |
| ablation_training | ablation_training | 93.61% | 93.61% | 91.95% | 91.92% | +1.21 | +1.21 | – |
| ablation_training | ablation_training | 93.75% | 93.75% | 89.93% | 89.92% | +0.14 | +1.34 | – |

Agent decisions:

1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing the large model on the mesh topology with higher learning rate and batch size to see if it can exceed the current best accuracy of 0.9241.
1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing a lower learning rate and smaller batch size on the best-performing configuration to see if it can match or exceed the current accuracy while sending less data.
1. finish_workflow chosen by policy_slm_direct: SLM Agent: finish. No further configuration changes are likely to improve validation accuracy by at least 0.005 given the diminishing returns of increasing batch size and learning rate on the already optimal mesh topology.

Model left on every worker: ablation_training (worker1), global val 93.75%, test 89.92%, installed.
