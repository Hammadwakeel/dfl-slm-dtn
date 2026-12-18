# Agentic end-to-end supervisor runs: MNIST, 3 seeds

Generated 2026-12-18 17:37 UTC by `scripts/paper_campaign.py`.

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
| Baseline test accuracy | 93.66% ± 2.53 |
| Best model test accuracy | 99.05% ± 0.08 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 99.05% ± 0.08 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 95.96% | ablation_training | mesh | 129,770 | 99.11% ± 0.00% | n/a | 0 / 0 / 0 | 0.24 h |
| 17 | completed | 90.14% | ablation_training | mesh | 129,770 | 98.93% ± 0.00% | n/a | 0 / 0 / 0 | 0.24 h |
| 42 | completed | 94.89% | ablation_training | mesh | 129,770 | 99.10% ± 0.00% | n/a | 0 / 0 / 0 | 0.25 h |

### Seed 2026 (run `16994f4d-b159-4adb-a7be-f3be39a030a9`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 95.49% | 95.96% ± 1.55% | 98.02% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs64 | 129,770 | 98.85% | 99.11% ± 0.00% | 98.83% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs32 | 129,770 | 98.69% | 99.16% ± 0.01% | 98.75% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 95.49% | 92.57% | 95.96% | 92.74% | – | – | – |
| ablation_training | ablation_training | 98.85% | 98.85% | 99.11% | 99.11% | +3.36 | +3.36 | – |
| ablation_training | ablation_training | 98.69% | 98.68% | 99.16% | 99.15% | -0.16 | +3.20 | – |

Agent decisions:

1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing the large model on the mesh topology to see if it can beat the baseline accuracy despite higher data costs.
1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing a smaller batch size on the current best configuration to see if it improves accuracy without increasing data transfer.
1. finish_workflow chosen by policy_slm_direct: SLM Agent: finish. No further configuration changes are likely to improve validation accuracy by at least 0.005 given the current best result of 0.9885.

Model left on every worker: ablation_training (worker1), global val 98.85%, test 99.11%, installed.

### Seed 17 (run `45aaa48f-88f0-4398-8a81-dd1ce8cdfe83`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 90.20% | 90.14% ± 5.07% | 95.02% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs64 | 129,770 | 98.84% | 98.90% ± 0.00% | 98.89% |
| ablation_training | completed | mesh | large-cnn3-lr3x-bs64 | 129,770 | 98.87% | 98.93% ± 0.00% | 98.77% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 90.20% | 82.21% | 90.14% | 81.91% | – | – | – |
| ablation_training | ablation_training | 98.84% | 98.83% | 98.90% | 98.90% | +8.65 | +8.65 | – |
| ablation_training | ablation_training | 98.87% | 98.87% | 98.93% | 98.93% | +0.03 | +8.68 | – |

Agent decisions:

1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing the large model on the mesh topology to see if increased parameters and data volume can overcome non-IID effects despite higher cost.
1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing a higher learning rate on the best-performing configuration to see if it can further improve accuracy without exceeding the 0.005 threshold.
1. finish_workflow chosen by policy_slm_direct: SLM Agent: finish. No further configuration changes are likely to improve validation accuracy by at least 0.005 given the current best result of 0.9887.

Model left on every worker: ablation_training (worker1), global val 98.88%, test 98.93%, installed.

### Seed 42 (run `5499f7da-3839-4507-a353-47d5c29ef407`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 94.71% | 94.89% ± 2.97% | 94.77% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs64 | 129,770 | 98.95% | 99.10% ± 0.00% | 98.98% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs32 | 129,770 | 98.93% | 99.07% ± 0.00% | 98.90% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 94.71% | 87.61% | 94.89% | 87.66% | – | – | – |
| ablation_training | ablation_training | 98.95% | 98.93% | 99.10% | 99.10% | +4.23 | +4.23 | – |
| ablation_training | ablation_training | 98.93% | 98.92% | 99.07% | 99.07% | -0.02 | +4.22 | – |

Agent decisions:

1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing the large model on the mesh topology to see if it can beat the baseline accuracy despite higher data costs.
1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing batch size 32 on the current best configuration to see if a smaller batch improves generalization without losing accuracy.
1. finish_workflow chosen by policy_slm_direct: SLM Agent: finish. No further configuration changes are likely to improve validation accuracy by at least 0.005 given the current best result of 0.9895.

Model left on every worker: ablation_training (worker1), global val 98.95%, test 99.10%, installed.
