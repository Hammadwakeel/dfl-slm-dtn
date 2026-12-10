# Agentic end-to-end supervisor runs: MNIST, 3 seeds

Generated 2026-12-10 05:12 UTC by `scripts/paper_campaign.py`.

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
| Baseline test accuracy | 94.44% ± 1.87 |
| Best model test accuracy | 99.03% ± 0.08 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 99.03% ± 0.08 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 96.26% | ablation_training | mesh | 129,770 | 99.07% ± 0.00% | n/a | 0 / 0 / 0 | 0.23 h |
| 17 | completed | 91.87% | ablation_training | mesh | 129,770 | 98.92% ± 0.01% | n/a | 0 / 0 / 0 | 0.23 h |
| 42 | completed | 95.19% | ablation_training | mesh | 129,770 | 99.11% ± 0.00% | n/a | 0 / 0 / 0 | 0.24 h |

### Seed 2026 (run `877036b3-8f0c-4b4b-873b-c3e5a611fe9c`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 95.56% | 96.26% ± 1.25% | 97.55% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs32 | 129,770 | 98.82% | 99.07% ± 0.00% | 98.94% |
| ablation_training | completed | mesh | large-cnn3-lr3x-bs64 | 129,770 | 98.75% | 99.18% ± 0.00% | 98.79% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 95.56% | 92.83% | 96.26% | 93.75% | – | – | – |
| ablation_training | ablation_training | 98.82% | 98.82% | 99.07% | 99.07% | +3.26 | +3.26 | – |
| ablation_training | ablation_training | 98.75% | 98.75% | 99.18% | 99.18% | -0.07 | +3.19 | – |

Agent decisions:

1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing the large model on the mesh topology to see if it can beat the baseline accuracy despite higher data costs.
1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing higher learning rate and larger batch size on the best-performing configuration to see if they can push accuracy above 0.9882.
1. finish_workflow chosen by policy_slm_direct: SLM Agent: finish. No further configuration changes are likely to improve validation accuracy by at least 0.005 given the diminishing returns observed in previous trials.

Model left on every worker: ablation_training (worker3), global val 98.83%, test 99.07%, installed.

### Seed 17 (run `b42005fc-5f17-4fa5-b246-d71fb9e319d2`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 91.72% | 91.87% ± 2.98% | 96.62% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs64 | 129,770 | 98.72% | 98.83% ± 0.01% | 98.85% |
| ablation_training | completed | mesh | large-cnn3-lr3x-bs64 | 129,770 | 98.85% | 98.92% ± 0.01% | 98.81% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 91.72% | 88.35% | 91.87% | 88.61% | – | – | – |
| ablation_training | ablation_training | 98.72% | 98.72% | 98.83% | 98.82% | +6.99 | +6.99 | – |
| ablation_training | ablation_training | 98.85% | 98.85% | 98.92% | 98.90% | +0.13 | +7.13 | – |

Agent decisions:

1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing the large model on the most accurate mesh topology with increased batch size to see if it can beat the baseline within the 0.005 accuracy threshold.
1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing a higher learning rate on the best-performing configuration to see if it can further improve accuracy without exceeding the 0.005 threshold.
1. finish_workflow chosen by policy_slm_direct: SLM Agent: finish. Further trials are unlikely to improve validation accuracy by at least 0.005 given the diminishing returns of hyperparameter tuning and the high cost of testing new configurations.

Model left on every worker: ablation_training (worker1), global val 98.85%, test 98.92%, installed.

### Seed 42 (run `15908a06-8205-4184-869b-c6917ff32678`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 94.97% | 95.19% ± 2.74% | 96.23% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs64 | 129,770 | 98.85% | 99.15% ± 0.01% | 99.01% |
| ablation_training | completed | mesh | large-cnn3-lr3x-bs64 | 129,770 | 98.98% | 99.11% ± 0.00% | 99.02% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 94.97% | 89.95% | 95.19% | 90.56% | – | – | – |
| ablation_training | ablation_training | 98.85% | 98.83% | 99.15% | 99.14% | +3.88 | +3.88 | – |
| ablation_training | ablation_training | 98.98% | 98.97% | 99.11% | 99.11% | +0.13 | +4.01 | – |

Agent decisions:

1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing the large model on the most mixing topology with increased batch size to see if it can surpass the baseline accuracy.
1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing a higher learning rate on the best-performing configuration to see if it can further improve accuracy without exceeding the 0.005 threshold.
1. finish_workflow chosen by policy_slm_direct: SLM Agent: finish. Further trials are unlikely to improve validation accuracy by at least 0.005 given the diminishing returns of hyperparameter tuning and the high cost of testing new configurations.

Model left on every worker: ablation_training (worker2), global val 98.98%, test 99.11%, installed.
