# Agentic end-to-end supervisor runs: UCI_HAR, 3 seeds

Generated 2026-12-28 16:36 UTC by `scripts/paper_campaign.py`.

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
| dataset_split | dirichlet_a07 |
| rounds | 10 |
| local_epochs | 5 |
| measure_each_step | True |
| decision_policy | slm_direct |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 88.99% ± 1.61 |
| Best model test accuracy | 92.26% ± 1.05 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 92.23% ± 1.05 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 90.02% | ablation_training | mesh | 129,510 | 92.27% ± 0.04% | n/a | 0 / 0 / 0 | 0.12 h |
| 17 | completed | 86.71% | ablation_training | mesh | 129,510 | 90.97% ± 0.00% | n/a | 0 / 0 / 0 | 0.08 h |
| 42 | completed | 90.24% | ablation_training | mesh | 129,510 | 93.55% ± 0.00% | n/a | 0 / 0 / 0 | 0.14 h |

### Seed 2026 (run `dccccaf7-3fc8-4719-8432-32c246629cd8`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,294 | 94.46% | 90.02% ± 1.30% | 95.97% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs32 | 129,510 | 96.33% | 92.27% ± 0.04% | 95.61% |
| ablation_training | completed | mesh | large-cnn3-lr3x-bs64 | 129,510 | 95.38% | 91.75% ± 0.04% | 95.79% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 94.46% | 91.30% | 90.02% | 87.34% | – | – | – |
| ablation_training | ablation_training | 96.33% | 96.33% | 92.27% | 92.16% | +1.87 | +1.87 | – |
| ablation_training | ablation_training | 95.38% | 95.38% | 91.75% | 91.69% | -0.95 | +0.92 | – |

Agent decisions:

1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing the large model on the most accurate mesh topology to establish a new baseline before exploring cheaper or slower alternatives.
1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing a higher learning rate and larger batch size on the best-performing configuration to see if it can further improve accuracy.
1. finish_workflow chosen by policy_slm_direct: SLM Agent: finish. No further trials are likely to exceed the current best accuracy of 0.9633 by at least 0.005 given that all tested variations (larger batch size, higher learning rate) degraded performance and cheaper topologies are known to lose signif

Model left on every worker: ablation_training (worker1), global val 96.33%, test 92.16%, installed.

### Seed 17 (run `3602670c-9380-4a70-9d42-37ea64ed2660`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,294 | 91.64% | 86.71% ± 3.08% | 96.87% |
| ablation_training | completed | mesh | large-cnn3-lr3x-bs64 | 129,510 | 94.70% | 90.97% ± 0.00% | 94.93% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 91.64% | 83.83% | 86.71% | 81.51% | – | – | – |
| ablation_training | ablation_training | 94.70% | 94.70% | 90.97% | 90.97% | +3.06 | +3.06 | – |

Agent decisions:

1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing the large model on the most accurate mesh topology with higher learning rate and batch size to maximize potential accuracy gains.
1. finish_workflow chosen by policy_slm_direct: SLM Agent repeated a trained configuration.

Model left on every worker: ablation_training (worker1), global val 94.70%, test 90.97%, installed.

### Seed 42 (run `3fe30b1e-bb58-438f-b311-255a36281c3e`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,294 | 93.72% | 90.24% ± 2.63% | 96.00% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs64 | 129,510 | 95.38% | 93.55% ± 0.00% | 95.74% |
| ablation_training | completed | mesh | large-cnn3-lr3x-bs64 | 129,510 | 95.38% | 93.32% ± 0.01% | 95.70% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 93.72% | 89.13% | 90.24% | 86.05% | – | – | – |
| ablation_training | ablation_training | 95.38% | 95.38% | 93.55% | 93.55% | +1.66 | +1.66 | – |
| ablation_training | ablation_training | 95.38% | 95.38% | 93.32% | 93.32% | +0.00 | +1.66 | – |

Agent decisions:

1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing the large model on the most accurate mesh topology to establish a new baseline before exploring cheaper or slower configurations.
1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing a higher learning rate on the best-performing configuration to see if it can further improve accuracy without repeating the exact same setup.
1. finish_workflow chosen by policy_slm_direct: SLM Agent: finish. Further trials are unlikely to improve accuracy by at least 0.005 given that the current best configuration already matches the highest possible performance observed in previous trials.

Model left on every worker: ablation_training (worker1), global val 95.38%, test 93.55%, installed.
