# Agentic end-to-end supervisor runs: MNIST, 3 seeds

Generated 2026-12-17 17:28 UTC by `scripts/paper_campaign.py`.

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
| Baseline test accuracy | 93.64% ± 2.23 |
| Best model test accuracy | 99.08% ± 0.14 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 99.08% ± 0.14 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 95.84% | ablation_training | mesh | 129,770 | 99.25% ± 0.00% | n/a | 0 / 0 / 0 | 0.23 h |
| 17 | completed | 90.58% | ablation_training | mesh | 129,770 | 98.90% ± 0.00% | n/a | 0 / 0 / 0 | 0.18 h |
| 42 | completed | 94.50% | ablation_training | mesh | 129,770 | 99.09% ± 0.00% | n/a | 0 / 0 / 0 | 0.25 h |

### Seed 2026 (run `33125321-6e53-4b57-87fc-d9a260d4d4cf`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 95.34% | 95.84% ± 1.50% | 97.77% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs64 | 129,770 | 98.92% | 99.25% ± 0.00% | 98.87% |
| ablation_training | completed | mesh | large-cnn3-lr3x-bs64 | 129,770 | 98.70% | 99.08% ± 0.01% | 98.88% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 95.34% | 92.28% | 95.84% | 92.61% | – | – | – |
| ablation_training | ablation_training | 98.92% | 98.92% | 99.25% | 99.24% | +3.58 | +3.58 | – |
| ablation_training | ablation_training | 98.70% | 98.70% | 99.08% | 99.06% | -0.22 | +3.36 | – |

Agent decisions:

1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing the large model on the mesh topology to see if it can beat the baseline accuracy despite higher data costs.
1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing a higher learning rate on the current best configuration to see if it can further improve accuracy without exceeding the 0.005 threshold.
1. finish_workflow chosen by policy_slm_direct: SLM Agent: finish. Further trials are unlikely to improve accuracy by at least 0.005 given that the current best configuration already outperforms all tested variations and the budget is exhausted.

Model left on every worker: ablation_training (worker1), global val 98.92%, test 99.25%, installed.

### Seed 17 (run `e6e28aaa-565c-4c6d-8d1a-02f8e8fd67ad`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 90.44% | 90.58% ± 5.42% | 93.91% |
| ablation_training | completed | mesh | large-cnn3-lr3x-bs64 | 129,770 | 98.70% | 98.90% ± 0.00% | 98.76% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 90.44% | 79.98% | 90.58% | 79.37% | – | – | – |
| ablation_training | ablation_training | 98.70% | 98.70% | 98.90% | 98.89% | +8.26 | +8.26 | – |

Agent decisions:

1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing the large model on the best mixing topology with higher learning rate and batch size to see if it can surpass the current accuracy baseline.
1. finish_workflow chosen by policy_slm_direct: SLM Agent repeated a trained configuration.

Model left on every worker: ablation_training (worker1), global val 98.70%, test 98.90%, installed.

### Seed 42 (run `fa5373ad-cbfc-4abd-bc82-4153c70a0ff0`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 94.24% | 94.50% ± 4.24% | 95.29% |
| ablation_training | completed | mesh | large-cnn3-lr3x-bs64 | 129,770 | 98.88% | 99.09% ± 0.00% | 98.89% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs32 | 129,770 | 99.04% | 99.09% ± 0.00% | 99.07% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 94.24% | 83.83% | 94.50% | 84.53% | – | – | – |
| ablation_training | ablation_training | 98.88% | 98.87% | 99.09% | 99.09% | +4.63 | +4.63 | – |
| ablation_training | ablation_training | 99.04% | 99.03% | 99.09% | 99.09% | +0.16 | +4.80 | – |

Agent decisions:

1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing the large model on the mesh topology with higher learning rate and batch size to see if it can exceed the current best accuracy of 0.9424.
1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing a lower learning rate and smaller batch size on the best-performing configuration to see if it can match or exceed the current accuracy while sending less data.
1. finish_workflow chosen by policy_slm_direct: SLM Agent: finish. Further trials are unlikely to improve validation accuracy by at least 0.005 given the current best result of 0.9904 and the high cost of testing new configurations.

Model left on every worker: ablation_training (worker5), global val 99.05%, test 99.09%, installed.
