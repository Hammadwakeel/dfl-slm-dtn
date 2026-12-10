# Agentic end-to-end supervisor runs: FEMNIST, 3 seeds

Generated 2026-12-10 03:37 UTC by `scripts/paper_campaign.py`.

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
| Baseline test accuracy | 68.70% ± 0.91 |
| Best model test accuracy | 82.94% ± 0.72 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 82.93% ± 0.72 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 68.26% | ablation_training | mesh | 133,150 | 81.92% ± 0.02% | n/a | 0 / 0 / 0 | 0.33 h |
| 17 | completed | 69.98% | ablation_training | mesh | 133,150 | 83.48% ± 0.02% | n/a | 0 / 0 / 0 | 0.38 h |
| 42 | completed | 67.88% | ablation_training | mesh | 133,150 | 83.42% ± 0.02% | n/a | 0 / 0 / 0 | 0.39 h |

### Seed 2026 (run `0c3ecdb8-69ef-46c9-a0fe-b4bcc3da3ef5`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 68.43% | 68.26% ± 3.30% | 76.73% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs64 | 133,150 | 83.66% | 81.92% ± 0.02% | 82.02% |
| ablation_training | completed | mesh | large-cnn3-lr3x-bs64 | 133,150 | 82.99% | 82.77% ± 0.02% | 82.12% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 68.43% | 61.69% | 68.26% | 61.80% | – | – | – |
| ablation_training | ablation_training | 83.66% | 83.61% | 81.92% | 81.87% | +15.23 | +15.23 | – |
| ablation_training | ablation_training | 82.99% | 82.95% | 82.77% | 82.73% | -0.67 | +14.56 | – |

Agent decisions:

1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing the large model on the most accurate mesh topology with increased batch size to see if it can beat the baseline within the accuracy threshold.
1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing a higher learning rate on the best-performing configuration to see if it can further improve accuracy without exceeding the 0.005 threshold.
1. finish_workflow chosen by policy_slm_direct: SLM Agent: finish. Further trials are unlikely to improve accuracy by at least 0.005 given that the current best configuration already outperforms all tested variations and the budget is exhausted.

Model left on every worker: ablation_training (worker6), global val 83.70%, test 81.92%, installed.

### Seed 17 (run `8caaf33d-4644-4540-8635-10b6ffa28ae9`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 70.24% | 69.98% ± 2.46% | 76.34% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs32 | 133,150 | 82.83% | 83.43% ± 0.01% | 82.51% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs64 | 133,150 | 82.99% | 83.48% ± 0.02% | 82.70% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 70.24% | 66.11% | 69.98% | 65.06% | – | – | – |
| ablation_training | ablation_training | 82.83% | 82.80% | 83.43% | 83.41% | +12.59 | +12.59 | – |
| ablation_training | ablation_training | 82.99% | 82.98% | 83.48% | 83.46% | +0.16 | +12.75 | – |

Agent decisions:

1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing the large model on the most accurate mesh topology to establish a new baseline before exploring cheaper or slower alternatives.
1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing batch size 64 on the best-performing configuration to see if larger batches improve accuracy without exceeding the 0.005 threshold.
1. finish_workflow chosen by policy_slm_direct: SLM Agent repeated a trained configuration.

Model left on every worker: ablation_training (worker1), global val 83.01%, test 83.47%, installed.

### Seed 42 (run `773a56f7-7f20-4b17-a806-68d1ba8d71bd`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 68.58% | 67.88% ± 4.32% | 77.26% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs32 | 133,150 | 83.85% | 83.42% ± 0.02% | 83.15% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs64 | 133,150 | 82.97% | 82.76% ± 0.02% | 82.58% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 68.58% | 58.84% | 67.88% | 58.71% | – | – | – |
| ablation_training | ablation_training | 83.85% | 83.83% | 83.42% | 83.40% | +15.27 | +15.27 | – |
| ablation_training | ablation_training | 82.97% | 82.96% | 82.76% | 82.73% | -0.88 | +14.39 | – |

Agent decisions:

1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing the large model on the most accurate mesh topology to establish a new baseline before exploring cheaper or slower alternatives.
1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing batch size 64 on the best-performing configuration to see if increased parallelism yields further accuracy gains without exceeding memory limits.
1. finish_workflow chosen by policy_slm_direct: SLM Agent: finish. All remaining configurations are either more expensive than the current best or have not demonstrated a significant accuracy gain within the 0.005 threshold.

Model left on every worker: ablation_training (worker5), global val 83.88%, test 83.41%, installed.
