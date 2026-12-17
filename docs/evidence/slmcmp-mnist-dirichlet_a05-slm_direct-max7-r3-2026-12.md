# Agentic end-to-end supervisor runs: MNIST, 3 seeds

Generated 2026-12-17 20:10 UTC by `scripts/paper_campaign.py`.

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
| Baseline test accuracy | 94.24% ± 1.95 |
| Best model test accuracy | 99.08% ± 0.12 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 99.08% ± 0.12 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 96.58% | ablation_training | mesh | 129,770 | 99.25% ± 0.00% | n/a | 0 / 0 / 0 | 0.24 h |
| 17 | completed | 91.80% | ablation_training | mesh | 129,770 | 98.97% ± 0.00% | n/a | 0 / 0 / 0 | 0.29 h |
| 42 | completed | 94.33% | ablation_training | mesh | 129,770 | 99.03% ± 0.00% | n/a | 0 / 0 / 0 | 0.20 h |

### Seed 2026 (run `76df7dc8-ba0c-4e15-8ebe-ce29d2a7c8a7`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 96.09% | 96.58% ± 1.12% | 97.75% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs32 | 129,770 | 98.82% | 99.08% ± 0.01% | 98.97% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs64 | 129,770 | 98.83% | 99.25% ± 0.00% | 98.88% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 96.09% | 93.77% | 96.58% | 94.54% | – | – | – |
| ablation_training | ablation_training | 98.82% | 98.82% | 99.08% | 99.07% | +2.73 | +2.73 | – |
| ablation_training | ablation_training | 98.83% | 98.82% | 99.25% | 99.25% | +0.01 | +2.74 | – |

Agent decisions:

1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing the large model on the mesh topology to see if it can beat the baseline accuracy despite higher data costs.
1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing a larger batch size on the best-performing configuration to see if it improves accuracy without exceeding the data budget threshold.
1. finish_workflow chosen by policy_slm_direct: SLM Agent: finish. Further trials are unlikely to improve validation accuracy by at least 0.005 given the current best result of 0.9883 and the limited parameter space remaining.

Model left on every worker: ablation_training (worker1), global val 98.83%, test 99.25%, installed.

### Seed 17 (run `9a2c0216-e388-4a5b-882c-ff8dfb6a2b74`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 91.68% | 91.80% ± 3.53% | 96.59% |
| ablation_training | completed | mesh | large-cnn3-lr3x-bs64 | 129,770 | 98.75% | 98.97% ± 0.00% | 98.81% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 32,794 | 98.58% | 98.52% ± 0.00% | 98.54% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 91.68% | 87.81% | 91.80% | 87.83% | – | – | – |
| ablation_training | ablation_training | 98.75% | 98.75% | 98.97% | 98.97% | +7.07 | +7.07 | – |
| ablation_training | ablation_training | 98.58% | 98.58% | 98.52% | 98.52% | -0.17 | +6.90 | – |

Agent decisions:

1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing the large model on the most accurate mesh topology with higher learning rate and batch size to see if it can beat the baseline.
1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing the small model on the mesh topology to see if it can match the large model's accuracy while sending significantly less data.
1. finish_workflow chosen by policy_slm_direct: SLM Agent: finish. No further configuration changes are likely to improve validation accuracy by at least 0.005 given the current best result of 0.9875.

Model left on every worker: ablation_training (worker1), global val 98.75%, test 98.97%, installed.

### Seed 42 (run `34034f81-f035-41a4-95c5-9890c72085cd`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 94.15% | 94.33% ± 3.29% | 94.93% |
| ablation_training | completed | mesh | large-cnn3-lr3x-bs64 | 129,770 | 98.98% | 99.03% ± 0.00% | 98.89% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 94.15% | 87.76% | 94.33% | 88.22% | – | – | – |
| ablation_training | ablation_training | 98.98% | 98.97% | 99.03% | 99.02% | +4.83 | +4.83 | – |

Agent decisions:

1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing the large model on the mesh topology with higher learning rate and batch size to see if it can exceed the current best accuracy of 0.9415.
1. finish_workflow chosen by policy_slm_direct: SLM Agent repeated a trained configuration.

Model left on every worker: ablation_training (worker1), global val 98.98%, test 99.03%, installed.
