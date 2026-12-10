# Agentic end-to-end supervisor runs: FASHION_MNIST, 1 seed

Generated 2026-12-10 02:27 UTC by `scripts/paper_campaign.py`.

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
| Baseline test accuracy | 79.72% |
| Best model test accuracy | 88.59% |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 89.65% |
| Target met (seeds) | 0 / 1 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 17 | completed | 79.72% | ablation_training | exponential | 129,770 | 88.59% ± 0.80% | n/a | 0 / 0 / 0 | 0.26 h |

### Seed 17 (run `8416a6d8-7604-41c2-8caf-8d3398eb5a99`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 80.52% | 79.72% ± 2.63% | 82.84% |
| ablation_training | completed | exponential | large-cnn3-lr1x-bs64 | 129,770 | 89.14% | 88.14% ± 1.30% | 91.36% |
| ablation_training | completed | exponential | large-cnn3-lr3x-bs64 | 129,770 | 89.31% | 88.59% ± 0.80% | 91.18% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 80.52% | 74.90% | 79.72% | 74.17% | – | – | – |
| ablation_training | ablation_training | 89.14% | 85.83% | 88.14% | 85.16% | +8.61 | +8.61 | – |
| ablation_training | ablation_training | 89.31% | 88.15% | 88.59% | 86.87% | +0.17 | +8.79 | – |

Agent decisions:

1. ablation_training chosen by policy_slm_direct: SLM Agent: Switching to the large model and exponential topology is expected to yield higher accuracy while sending significantly less data than the baseline.
1. ablation_training chosen by policy_slm_direct: SLM Agent: Trial 1 achieved the highest accuracy with a large model and exponential topology; increasing the learning rate is the cheapest way to test if further gains are possible before switching to more data-heavy topologies.
1. finish_workflow chosen by policy_slm_direct: SLM Agent: finish. Trial 2 achieved the highest validation accuracy of 0.8931 and no other configuration is likely to exceed this by at least 0.005 given the diminishing returns of higher learning rates and the cost of larger batch sizes.

Model left on every worker: ablation_training (worker4), global val 90.42%, test 89.65%, installed.
