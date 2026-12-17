# Agentic end-to-end supervisor runs: FASHION_MNIST, 3 seeds

Generated 2026-12-17 20:57 UTC by `scripts/paper_campaign.py`.

Each seed is one independent run of the autonomous supervisor on the real
8-Jetson cluster. The on-device SLM (Qwen3.5 4B on the master Jetson) chooses
every improvement step from the allowed tools; fixed rules only start the
baseline, compress a model that met the target and stop the run. Accuracy is
the coordinator's global evaluation of every worker's model on the official
test split (mean over the 8 workers); decisions use the global validation split.

## Goal

| Setting | Value |
|---|---|
| dataset | fashion_mnist |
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
| Baseline test accuracy | 78.17% ± 2.52 |
| Best model test accuracy | 90.38% ± 0.35 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 90.38% ± 0.34 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 79.98% | ablation_training | mesh | 129,770 | 90.76% ± 0.02% | n/a | 0 / 0 / 0 | 0.29 h |
| 17 | completed | 79.92% | ablation_training | mesh | 129,770 | 90.44% ± 0.01% | n/a | 0 / 0 / 0 | 0.26 h |
| 42 | completed | 74.60% | ablation_training | mesh | 129,770 | 89.92% ± 0.02% | n/a | 0 / 0 / 0 | 0.22 h |

### Seed 2026 (run `7e0b1d46-1344-4360-98ec-746fe0acf57a`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 80.23% | 79.98% ± 2.52% | 87.19% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs64 | 129,770 | 90.89% | 90.76% ± 0.02% | 91.07% |
| ablation_training | completed | mesh | large-cnn3-lr3x-bs64 | 129,770 | 90.37% | 90.46% ± 0.01% | 90.79% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 80.23% | 76.37% | 79.98% | 76.65% | – | – | – |
| ablation_training | ablation_training | 90.89% | 90.85% | 90.76% | 90.72% | +10.66 | +10.66 | – |
| ablation_training | ablation_training | 90.37% | 90.27% | 90.46% | 90.45% | -0.52 | +10.14 | – |

Agent decisions:

1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing the large model on the mesh topology to see if it can beat the baseline accuracy despite higher data transfer costs.
1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing a higher learning rate on the current best configuration to see if it can further improve accuracy without exceeding the 0.005 threshold.
1. finish_workflow chosen by policy_slm_direct: SLM Agent: finish. No further configuration changes are likely to improve validation accuracy by at least 0.005 given the exhaustive search of model size, topology, aggregation, sync mode, learning rate, and batch size.

Model left on every worker: ablation_training (worker1), global val 90.93%, test 90.78%, installed.

### Seed 17 (run `301fc9ad-248c-466e-b432-864709719f90`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 80.81% | 79.92% ± 2.60% | 82.34% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs64 | 129,770 | 91.25% | 90.60% ± 0.02% | 91.43% |
| ablation_training | completed | mesh | large-cnn3-lr3x-bs64 | 129,770 | 91.66% | 90.44% ± 0.01% | 91.53% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 80.81% | 76.82% | 79.92% | 75.95% | – | – | – |
| ablation_training | ablation_training | 91.25% | 91.22% | 90.60% | 90.57% | +10.45 | +10.45 | – |
| ablation_training | ablation_training | 91.66% | 91.65% | 90.44% | 90.43% | +0.41 | +10.86 | – |

Agent decisions:

1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing the large model on the mesh topology to see if it can beat the baseline accuracy despite higher communication costs.
1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing a higher learning rate on the current best configuration to see if it can further improve accuracy without exceeding the 0.005 threshold.
1. finish_workflow chosen by policy_slm_direct: SLM Agent: finish. No further configuration changes are likely to improve validation accuracy by at least 0.005 given the current best result of 0.9166.

Model left on every worker: ablation_training (worker5), global val 91.70%, test 90.43%, installed.

### Seed 42 (run `a8ed1cb6-a11e-4051-b8aa-d9d7e2f50d4b`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 74.58% | 74.60% ± 6.11% | 85.68% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs64 | 129,770 | 89.70% | 90.00% ± 0.01% | 91.05% |
| ablation_training | completed | mesh | large-cnn3-lr3x-bs64 | 129,770 | 89.74% | 89.92% ± 0.02% | 90.33% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 74.58% | 61.68% | 74.60% | 61.74% | – | – | – |
| ablation_training | ablation_training | 89.70% | 89.65% | 90.00% | 89.99% | +15.12 | +15.12 | – |
| ablation_training | ablation_training | 89.74% | 89.73% | 89.92% | 89.89% | +0.05 | +15.16 | – |

Agent decisions:

1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing the large model on the mesh topology to see if it can beat the baseline accuracy despite higher data transfer costs.
1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing a higher learning rate on the current best configuration to see if it improves accuracy without exceeding the 0.005 threshold.
1. finish_workflow chosen by policy_slm_direct: SLM Agent: finish. No further configuration changes are likely to improve validation accuracy by at least 0.005 given the current best result of 0.8974.

Model left on every worker: ablation_training (worker7), global val 89.77%, test 89.94%, installed.
