# Agentic end-to-end supervisor runs: MNIST, 3 seeds

Generated 2026-12-14 10:05 UTC by `scripts/paper_campaign.py`.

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
| dataset_split | dirichlet_a07 |
| rounds | 5 |
| local_epochs | 3 |
| measure_each_step | True |
| decision_policy | slm_direct |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 94.83% ± 1.96 |
| Best model test accuracy | 99.20% ± 0.05 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 99.20% ± 0.05 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 95.19% | ablation_training | mesh | 129,770 | 99.18% ± 0.00% | n/a | 0 / 0 / 0 | 0.22 h |
| 17 | completed | 92.28% | ablation_training | mesh | 129,770 | 99.14% ± 0.00% | n/a | 0 / 0 / 0 | 0.25 h |
| 42 | completed | 97.03% | ablation_training | mesh | 129,770 | 99.27% ± 0.00% | n/a | 0 / 0 / 0 | 0.25 h |

### Seed 2026 (run `16d1bf56-eb2b-4d3e-b247-5874e48ce27d`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 94.67% | 95.19% ± 3.70% | 95.14% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs32 | 129,770 | 98.76% | 99.20% ± 0.00% | 99.09% |
| ablation_training | completed | mesh | large-cnn3-lr3x-bs64 | 129,770 | 98.83% | 99.18% ± 0.00% | 99.13% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 94.67% | 88.61% | 95.19% | 88.79% | – | – | – |
| ablation_training | ablation_training | 98.76% | 98.75% | 99.20% | 99.20% | +4.09 | +4.09 | – |
| ablation_training | ablation_training | 98.83% | 98.83% | 99.18% | 99.18% | +0.07 | +4.17 | – |

Agent decisions:

1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing the large model on the mesh topology to see if it can beat the baseline accuracy despite higher data costs.
1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing a higher learning rate and larger batch size on the best-performing configuration to see if they can push validation accuracy above 0.9876.
1. finish_workflow chosen by policy_slm_direct: SLM Agent: finish. No further configuration changes are likely to improve validation accuracy by at least 0.005 given the diminishing returns of increasing learning rate and batch size beyond the current optimal settings.

Model left on every worker: ablation_training (worker1), global val 98.83%, test 99.18%, installed.

### Seed 17 (run `48feb78a-7e1b-4beb-b3dc-9e21c2761590`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 92.24% | 92.28% ± 5.47% | 97.04% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs64 | 129,770 | 98.96% | 98.97% ± 0.00% | 99.04% |
| ablation_training | completed | mesh | large-cnn3-lr3x-bs32 | 129,770 | 99.26% | 99.14% ± 0.00% | 99.29% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 92.24% | 85.23% | 92.28% | 85.20% | – | – | – |
| ablation_training | ablation_training | 98.96% | 98.95% | 98.97% | 98.97% | +6.72 | +6.72 | – |
| ablation_training | ablation_training | 99.26% | 99.23% | 99.14% | 99.14% | +0.30 | +7.02 | – |

Agent decisions:

1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing the large model on the mesh topology to see if it can beat the baseline accuracy despite higher data costs.
1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing a higher learning rate with the current best configuration to see if it improves accuracy without exceeding the 0.005 threshold.
1. finish_workflow chosen by policy_slm_direct: SLM Agent: finish. No further configuration changes are likely to improve validation accuracy by at least 0.005 given the diminishing returns of increasing learning rate and batch size on this already high-performing setup.

Model left on every worker: ablation_training (worker1), global val 99.27%, test 99.14%, installed.

### Seed 42 (run `9f0f3df6-fca6-455c-bc6a-d773130b6629`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 97.02% | 97.03% ± 0.79% | 97.52% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs64 | 129,770 | 99.05% | 99.17% ± 0.00% | 99.05% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs32 | 129,770 | 99.08% | 99.27% ± 0.00% | 99.01% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 97.02% | 95.72% | 97.03% | 95.60% | – | – | – |
| ablation_training | ablation_training | 99.05% | 99.05% | 99.17% | 99.17% | +2.03 | +2.03 | – |
| ablation_training | ablation_training | 99.08% | 99.08% | 99.27% | 99.27% | +0.03 | +2.06 | – |

Agent decisions:

1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing the large model on the mesh topology to see if it can beat the baseline accuracy despite higher data costs.
1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing batch size 32 on the current best configuration to determine if a smaller batch improves generalization without losing accuracy.
1. finish_workflow chosen by policy_slm_direct: SLM Agent: finish. Further trials are unlikely to improve validation accuracy by at least 0.005 given the diminishing returns of batch size changes and the high cost of other configurations.

Model left on every worker: ablation_training (worker1), global val 99.08%, test 99.27%, installed.
