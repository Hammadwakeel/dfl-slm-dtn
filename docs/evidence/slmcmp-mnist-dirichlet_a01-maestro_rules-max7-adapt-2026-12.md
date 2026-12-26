# Agentic end-to-end supervisor runs: MNIST, 3 seeds

Generated 2026-12-25 12:41 UTC by `scripts/paper_campaign.py`.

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
| dataset_split | dirichlet_a01 |
| rounds | 5 |
| local_epochs | 3 |
| measure_each_step | True |
| decision_policy | maestro_rules |
| link_bandwidth_mbps | 38.13 |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 54.17% ± 5.99 |
| Best model test accuracy | 59.19% ± 10.64 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 67.79% ± 10.71 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 60.61% | ablation_training | star | 32,794 | 73.26% ± 5.99% | n/a | 0 / 0 / 0 | 0.32 h |
| 17 | completed | 46.20% | ablation_training | star | 32,794 | 47.54% ± 7.23% | n/a | 0 / 0 / 0 | 0.41 h |
| 42 | completed | 55.71% | ablation_training | star | 32,794 | 56.77% ± 4.07% | n/a | 0 / 0 / 0 | 0.50 h |

### Seed 2026 (run `eb54c8d5-ccdf-474a-ae8d-22bfba96f6f1`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 60.10% | 60.61% ± 9.85% | 72.57% |
| ablation_training | completed | star | baseline-lr1x-bs32 | 32,794 | 72.75% | 73.26% ± 5.99% | 84.61% |
| ablation_training | completed | star | baseline-lr1x-bs64 | 32,794 | 71.89% | 72.38% ± 5.79% | 88.65% |
| ablation_training | completed | star | baseline-lr3x-bs32 | 32,794 | 68.84% | 69.49% ± 7.63% | 79.28% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 60.10% | 46.44% | 60.61% | 47.63% | – | – | – |
| ablation_training | ablation_training | 72.75% | 63.06% | 73.26% | 63.48% | +12.65 | +12.65 | – |
| ablation_training | ablation_training | 71.89% | 64.19% | 72.38% | 64.09% | -0.86 | +11.80 | – |
| ablation_training | ablation_training | 68.84% | 58.23% | 69.49% | 59.25% | -3.05 | +8.74 | – |

Agent decisions:

1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 3 local epochs; data-size weighting; sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 3 local epochs; data-size weighting; sync. Trial 2: TPE, structure fixed: lr x1, batch 64.
1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 3 local epochs; data-size weighting; sync. Trial 3: TPE, structure fixed: lr x3, batch 32.
1. finish_workflow chosen by policy_maestro_rules: 3 of 3 configurations trained (maestro_rules).

Model left on every worker: ablation_training (worker1), global val 82.73%, test 82.70%, installed.

### Seed 17 (run `8b484e89-ef47-4fbf-b96f-01745e7d6860`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 46.20% | 46.20% ± 6.86% | 63.09% |
| ablation_training | completed | star | baseline-lr1x-bs32 | 32,794 | 47.51% | 47.54% ± 7.23% | 94.93% |
| ablation_training | completed | star | baseline-lr0.3x-bs64 | 32,794 | 43.63% | 43.70% ± 5.32% | 92.84% |
| ablation_training | completed | star | baseline-lr3x-bs32 | 32,794 | 44.83% | 44.63% ± 4.93% | 95.27% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 46.20% | 37.06% | 46.20% | 36.53% | – | – | – |
| ablation_training | ablation_training | 47.51% | 38.54% | 47.54% | 38.60% | +1.31 | +1.31 | – |
| ablation_training | ablation_training | 43.63% | 38.14% | 43.70% | 38.37% | -3.88 | -2.57 | – |
| ablation_training | ablation_training | 44.83% | 37.52% | 44.63% | 37.82% | +1.21 | -1.36 | – |

Agent decisions:

1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 3 local epochs; data-size weighting; sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 3 local epochs; data-size weighting; sync. Trial 2: TPE, structure fixed: lr x0.3, batch 64.
1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 3 local epochs; data-size weighting; sync. Trial 3: TPE, structure fixed: lr x3, batch 32.
1. finish_workflow chosen by policy_maestro_rules: 3 of 3 configurations trained (maestro_rules).

Model left on every worker: ablation_training (worker8), global val 57.83%, test 57.99%, installed.

### Seed 42 (run `e38b74f7-6483-46ce-98fe-362102d29e61`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 55.53% | 55.71% ± 6.10% | 79.22% |
| ablation_training | completed | star | baseline-lr1x-bs32 | 32,794 | 56.26% | 56.45% ± 7.79% | 76.77% |
| ablation_training | completed | star | baseline-lr3x-bs64 | 32,794 | 54.49% | 54.95% ± 8.74% | 77.17% |
| ablation_training | completed | star | baseline-lr0.3x-bs32 | 32,794 | 56.28% | 56.77% ± 4.07% | 75.89% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 55.53% | 40.29% | 55.71% | 40.22% | – | – | – |
| ablation_training | ablation_training | 56.26% | 41.09% | 56.45% | 41.43% | +0.74 | +0.74 | – |
| ablation_training | ablation_training | 54.49% | 44.02% | 54.95% | 44.18% | -1.77 | -1.03 | – |
| ablation_training | ablation_training | 56.28% | 49.56% | 56.77% | 51.19% | +1.78 | +0.75 | – |

Agent decisions:

1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 3 local epochs; data-size weighting; sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 3 local epochs; data-size weighting; sync. Trial 2: TPE, structure fixed: lr x3, batch 64.
1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 3 local epochs; data-size weighting; sync. Trial 3: TPE, structure fixed: lr x0.3, batch 32.
1. finish_workflow chosen by policy_maestro_rules: 3 of 3 configurations trained (maestro_rules).

Model left on every worker: ablation_training (worker6), global val 61.66%, test 62.69%, installed.
