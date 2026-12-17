# Agentic end-to-end supervisor runs: FASHION_MNIST, 3 seeds

Generated 2026-12-17 18:20 UTC by `scripts/paper_campaign.py`.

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
| Baseline test accuracy | 77.71% ± 0.91 |
| Best model test accuracy | 90.45% ± 0.23 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 90.46% ± 0.24 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 77.34% | ablation_training | mesh | 129,770 | 90.60% ± 0.02% | n/a | 0 / 0 / 0 | 0.32 h |
| 17 | completed | 78.96% | ablation_training | mesh | 129,770 | 90.64% ± 0.01% | n/a | 0 / 0 / 0 | 0.26 h |
| 42 | completed | 76.82% | ablation_training | mesh | 129,770 | 90.13% ± 0.01% | n/a | 0 / 0 / 0 | 0.24 h |

### Seed 2026 (run `2868e1af-c251-4267-ad69-93933268b02a`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 77.67% | 77.34% ± 4.54% | 85.28% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs32 | 129,770 | 91.20% | 90.60% ± 0.02% | 91.25% |
| ablation_training | completed | mesh | large-cnn3-lr3x-bs64 | 129,770 | 90.85% | 90.57% ± 0.03% | 90.77% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 77.67% | 70.82% | 77.34% | 70.34% | – | – | – |
| ablation_training | ablation_training | 91.20% | 91.18% | 90.60% | 90.57% | +13.53 | +13.53 | – |
| ablation_training | ablation_training | 90.85% | 90.83% | 90.57% | 90.53% | -0.35 | +13.18 | – |

Agent decisions:

1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing the large model on the mesh topology to see if it can beat the baseline accuracy despite higher data transfer costs.
1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing a higher learning rate and larger batch size on the best-performing configuration to see if they can push accuracy above 0.9120.
1. finish_workflow chosen by policy_slm_direct: SLM Agent: finish. Further trials are unlikely to improve validation accuracy by at least 0.005 given the current best result of 0.9120 and the negative delta observed in the last tested configuration.

Model left on every worker: ablation_training (worker4), global val 91.22%, test 90.61%, installed.

### Seed 17 (run `8109b243-2e8b-419c-b1e0-cfe2f9e2ca83`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 79.72% | 78.96% ± 3.37% | 82.02% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs64 | 129,770 | 91.74% | 90.64% ± 0.01% | 91.36% |
| ablation_training | completed | mesh | large-cnn3-lr3x-bs64 | 129,770 | 91.57% | 90.57% ± 0.01% | 91.12% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 79.72% | 74.12% | 78.96% | 73.69% | – | – | – |
| ablation_training | ablation_training | 91.74% | 91.72% | 90.64% | 90.62% | +12.02 | +12.02 | – |
| ablation_training | ablation_training | 91.57% | 91.55% | 90.57% | 90.55% | -0.17 | +11.85 | – |

Agent decisions:

1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing the large model on the mesh topology to see if it can beat the baseline accuracy despite higher data transfer costs.
1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing a higher learning rate on the current best configuration to see if it can further improve accuracy without exceeding the 0.005 threshold.
1. finish_workflow chosen by policy_slm_direct: SLM Agent: finish. No further configuration changes are likely to improve validation accuracy by at least 0.005 given the exhaustive search of model size, topology, aggregation, sync mode, learning rate, and batch size.

Model left on every worker: ablation_training (worker1), global val 91.75%, test 90.64%, installed.

### Seed 42 (run `66419898-d6f1-4ffc-a1af-e46bc4a7c82a`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 76.97% | 76.82% ± 4.70% | 87.92% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs32 | 129,770 | 89.99% | 90.13% ± 0.01% | 90.58% |
| ablation_training | completed | mesh | large-cnn3-lr3x-bs64 | 129,770 | 89.02% | 88.82% ± 0.01% | 89.53% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 76.97% | 67.97% | 76.82% | 67.59% | – | – | – |
| ablation_training | ablation_training | 89.99% | 89.98% | 90.13% | 90.12% | +13.01 | +13.01 | – |
| ablation_training | ablation_training | 89.02% | 88.98% | 88.82% | 88.81% | -0.96 | +12.05 | – |

Agent decisions:

1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing the large model on the mesh topology to see if it can beat the baseline accuracy despite higher data transfer costs.
1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing a higher learning rate and larger batch size on the best-performing configuration to see if they can push accuracy above 0.905.
1. finish_workflow chosen by policy_slm_direct: SLM Agent: finish. No further trials are likely to exceed the current best accuracy of 0.8999 by at least 0.005 given that all tested variations resulted in lower performance.

Model left on every worker: ablation_training (worker2), global val 90.00%, test 90.12%, installed.
