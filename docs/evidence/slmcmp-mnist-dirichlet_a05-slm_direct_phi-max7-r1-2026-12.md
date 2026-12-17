# Agentic end-to-end supervisor runs: MNIST, 3 seeds

Generated 2026-12-17 10:52 UTC by `scripts/paper_campaign.py`.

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
| Baseline test accuracy | 94.38% ± 2.34 |
| Best model test accuracy | 95.75% ± 0.72 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 97.91% ± 0.27 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 96.76% | Baseline | directed_ring | 32,794 | 96.76% ± 0.90% | n/a | 0 / 0 / 0 | 0.24 h |
| 17 | completed | 91.20% | ablation_training | directed_ring | 129,770 | 95.33% ± 2.52% | n/a | 0 / 0 / 0 | 0.20 h |
| 42 | completed | 95.17% | Baseline | directed_ring | 32,794 | 95.17% ± 2.70% | n/a | 0 / 0 / 0 | 0.25 h |

### Seed 2026 (run `ccaa20c7-81d6-4622-969f-c818772f9193`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 96.19% | 96.76% ± 0.90% | 97.82% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs32 | 32,794 | 95.58% | 96.11% ± 0.95% | 97.97% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 96.19% | 94.00% | 96.76% | 94.83% | – | – | – |
| ablation_training | ablation_training | 95.58% | 94.32% | 96.11% | 94.68% | -0.61 | -0.61 | – |

Agent decisions:

1. ablation_training chosen by policy_slm_direct: SLM Agent repeated a trained configuration.
1. finish_workflow chosen by policy_slm_direct: SLM Agent: finish. Trial 1 did not improve validation accuracy.

Model left on every worker: Baseline (worker2), global val 97.17%, test 97.56%, installed.

### Seed 17 (run `66779222-34ef-4d2b-88ca-6e015c0622e9`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 91.07% | 91.20% ± 3.31% | 97.03% |
| ablation_training | completed | directed_ring | large-cnn3-lr1x-bs32 | 129,770 | 95.01% | 95.33% ± 2.52% | 98.52% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 91.07% | 86.93% | 91.20% | 87.42% | – | – | – |
| ablation_training | ablation_training | 95.01% | 90.62% | 95.33% | 90.86% | +3.95 | +3.95 | – |

Agent decisions:

1. ablation_training chosen by policy_slm_direct: SLM Agent: baseline accuracy not improved; trying a different topology with the same model and aggregation.
1. finish_workflow chosen by policy_slm_direct: SLM Agent: finish. The best configuration so far is already trained.

Model left on every worker: ablation_training (worker4), global val 98.15%, test 98.21%, installed.

### Seed 42 (run `65041677-ddc9-4446-be94-313a9a71a9a5`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 94.97% | 95.17% ± 2.70% | 96.24% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs32 | 32,794 | 93.86% | 93.91% ± 4.40% | 94.60% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 94.97% | 89.48% | 95.17% | 90.15% | – | – | – |
| ablation_training | ablation_training | 93.86% | 83.71% | 93.91% | 83.75% | -1.10 | -1.10 | – |

Agent decisions:

1. ablation_training chosen by policy_slm_direct: SLM Agent repeated a trained configuration.
1. finish_workflow chosen by policy_slm_direct: SLM Agent: finish. The best configuration so far is already trained.

Model left on every worker: Baseline (worker7), global val 97.87%, test 97.96%, installed.
