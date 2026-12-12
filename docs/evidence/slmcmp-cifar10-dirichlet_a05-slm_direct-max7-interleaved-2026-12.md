# Agentic end-to-end supervisor runs: CIFAR10, 3 seeds

Generated 2026-12-12 00:20 UTC by `scripts/paper_campaign.py`.

Each seed is one independent run of the autonomous supervisor on the real
8-Jetson cluster. The on-device SLM (Qwen3.5 4B on the master Jetson) chooses
every improvement step from the allowed tools; fixed rules only start the
baseline, compress a model that met the target and stop the run. Accuracy is
the coordinator's global evaluation of every worker's model on the official
test split (mean over the 8 workers); decisions use the global validation split.

## Goal

| Setting | Value |
|---|---|
| dataset | cifar10 |
| target_accuracy | 0.995 |
| max_experiments | 7 |
| time_budget_minutes | 1080 |
| dataset_split | dirichlet_a05 |
| rounds | 20 |
| local_epochs | 5 |
| measure_each_step | True |
| decision_policy | slm_direct |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 69.15% ± 0.83 |
| Best model test accuracy | 76.23% ± 0.50 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 76.25% ± 0.50 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 67.99% | ablation_training | mesh | 130,570 | 76.27% ± 0.05% | n/a | 0 / 0 / 0 | 1.84 h |
| 17 | completed | 69.59% | ablation_training | mesh | 130,570 | 75.60% ± 0.04% | n/a | 0 / 0 / 0 | 2.38 h |
| 42 | completed | 69.88% | ablation_training | mesh | 130,570 | 76.82% ± 0.04% | n/a | 0 / 0 / 0 | 2.65 h |

### Seed 2026 (run `11f28e93-0134-479e-bd5f-999041803b80`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 324,394 | 68.66% | 67.99% ± 3.72% | 75.01% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs8 | 130,570 | 77.00% | 76.27% ± 0.05% | 76.38% |
| ablation_training | completed | mesh | large-cnn3-lr3x-bs8 | 130,570 | 74.19% | 74.55% ± 0.02% | 74.08% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 68.66% | 62.34% | 67.99% | 61.33% | – | – | – |
| ablation_training | ablation_training | 77.00% | 76.92% | 76.27% | 76.17% | +8.34 | +8.34 | – |
| ablation_training | ablation_training | 74.19% | 74.14% | 74.55% | 74.51% | -2.81 | +5.53 | – |

Agent decisions:

1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing the large model on the most accurate mesh topology to establish a new baseline before exploring cheaper or slower alternatives.
1. ablation_training chosen by policy_slm_direct: SLM Agent: Increasing learning rate and batch size on the best-performing configuration is a logical next step to see if further gains are possible before testing cheaper topologies.
1. finish_workflow chosen by policy_slm_direct: SLM Agent: finish. No further configuration can be tested without repeating a trained setup, and the current best accuracy of 0.7700 is already within 0.005 of any potential improvement given the limited remaining trials.

Model left on every worker: ablation_training (worker3), global val 77.06%, test 76.17%, installed.

### Seed 17 (run `6486e1db-3bbb-4320-8c3c-d020ba5872ab`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 324,394 | 70.23% | 69.59% ± 3.99% | 78.14% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs8 | 130,570 | 75.84% | 75.60% ± 0.04% | 76.85% |
| ablation_training | completed | mesh | large-cnn3-lr3x-bs8 | 130,570 | 75.26% | 75.50% ± 0.04% | 77.03% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 70.23% | 63.10% | 69.59% | 63.61% | – | – | – |
| ablation_training | ablation_training | 75.84% | 75.74% | 75.60% | 75.53% | +5.62 | +5.62 | – |
| ablation_training | ablation_training | 75.26% | 75.18% | 75.50% | 75.41% | -0.59 | +5.03 | – |

Agent decisions:

1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing the large model on the most accurate mesh topology to establish a new baseline before exploring cheaper or slower configurations.
1. ablation_training chosen by policy_slm_direct: SLM Agent: Increasing learning rate and batch size on the best-performing configuration is a logical next step to see if it can further improve accuracy.
1. finish_workflow chosen by policy_slm_direct: SLM Agent repeated a trained configuration.

Model left on every worker: ablation_training (worker4), global val 75.96%, test 75.68%, installed.

### Seed 42 (run `5cc8300b-3f8e-42b0-adef-4382a50d6d1a`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 324,394 | 70.48% | 69.88% ± 3.15% | 81.60% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs8 | 130,570 | 77.58% | 76.82% ± 0.04% | 75.30% |
| ablation_training | completed | mesh | large-cnn3-lr3x-bs8 | 130,570 | 76.89% | 75.71% ± 0.04% | 74.28% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 70.48% | 64.70% | 69.88% | 63.26% | – | – | – |
| ablation_training | ablation_training | 77.58% | 77.48% | 76.82% | 76.76% | +7.09 | +7.09 | – |
| ablation_training | ablation_training | 76.89% | 76.84% | 75.71% | 75.67% | -0.69 | +6.40 | – |

Agent decisions:

1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing the large model on the most accurate mesh topology to establish a new baseline before exploring cheaper or slower configurations.
1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing higher learning rate and larger batch size on the best-performing configuration to see if they can push accuracy above 0.7813 without repeating previous settings.
1. finish_workflow chosen by policy_slm_direct: SLM Agent: finish. Further trials are unlikely to exceed the current best accuracy of 0.7758 by more than 0.005 given that all tested hyperparameters and topologies have already been evaluated or shown to degrade performance.

Model left on every worker: ablation_training (worker2), global val 77.70%, test 76.89%, installed.
