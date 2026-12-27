# Agentic end-to-end supervisor runs: FASHION_MNIST, 3 seeds

Generated 2026-12-26 22:32 UTC by `scripts/paper_campaign.py`.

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
| dataset_split | dirichlet_a07 |
| rounds | 10 |
| local_epochs | 5 |
| measure_each_step | True |
| decision_policy | maestro_rules |
| link_bandwidth_mbps | 38.13 |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 81.64% ± 1.24 |
| Best model test accuracy | 82.82% ± 0.53 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 85.19% ± 0.67 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 82.17% | ablation_training | star | 28,810 | 83.47% ± 2.25% | n/a | 0 / 0 / 0 | 0.28 h |
| 17 | completed | 79.94% | ablation_training | star | 28,810 | 82.16% ± 2.28% | n/a | 0 / 0 / 0 | 0.36 h |
| 42 | completed | 82.83% | Baseline | directed_ring | 28,810 | 82.83% ± 1.59% | n/a | 0 / 0 / 0 | 0.36 h |

### Seed 2026 (run `da784c29-043c-469b-b8b5-e1ac2d022604`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 82.93% | 82.17% ± 3.52% | 86.84% |
| ablation_training | completed | star | baseline-lr1x-bs32 | 28,810 | 82.17% | 81.71% ± 2.38% | 87.65% |
| ablation_training | completed | star | baseline-lr3x-bs64 | 28,810 | 78.52% | 77.86% ± 6.20% | 84.71% |
| ablation_training | completed | star | baseline-lr0.3x-bs32 | 28,810 | 84.00% | 83.47% ± 2.25% | 89.23% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 82.93% | 77.83% | 82.17% | 76.63% | – | – | – |
| ablation_training | ablation_training | 82.17% | 78.57% | 81.71% | 77.93% | -0.75 | -0.75 | – |
| ablation_training | ablation_training | 78.52% | 66.90% | 77.86% | 65.81% | -3.65 | -4.40 | – |
| ablation_training | ablation_training | 84.00% | 79.48% | 83.47% | 78.84% | +5.48 | +1.08 | – |

Agent decisions:

1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 5 local epochs; data-size weighting; sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 5 local epochs; data-size weighting; sync. Trial 2: TPE, structure fixed: lr x3, batch 64.
1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 5 local epochs; data-size weighting; sync. Trial 3: TPE, structure fixed: lr x0.3, batch 32.
1. finish_workflow chosen by policy_maestro_rules: 3 of 3 configurations trained (maestro_rules).

Model left on every worker: ablation_training (worker5), global val 86.45%, test 85.89%, installed.

### Seed 17 (run `fe0e8c29-68ca-4c1e-9772-687706e6d815`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 80.79% | 79.94% ± 4.68% | 82.57% |
| ablation_training | completed | star | baseline-lr1x-bs32 | 28,810 | 82.24% | 81.45% ± 2.41% | 87.97% |
| ablation_training | completed | star | baseline-lr0.3x-bs64 | 28,810 | 83.25% | 82.16% ± 2.28% | 88.82% |
| ablation_training | completed | star | baseline-lr3x-bs64 | 28,810 | 81.78% | 81.25% ± 3.99% | 89.64% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 80.79% | 73.05% | 79.94% | 72.17% | – | – | – |
| ablation_training | ablation_training | 82.24% | 78.15% | 81.45% | 76.52% | +1.46 | +1.46 | – |
| ablation_training | ablation_training | 83.25% | 78.17% | 82.16% | 77.01% | +1.01 | +2.47 | – |
| ablation_training | ablation_training | 81.78% | 71.58% | 81.25% | 71.41% | -1.48 | +0.99 | – |

Agent decisions:

1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 5 local epochs; data-size weighting; sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 5 local epochs; data-size weighting; sync. Trial 2: TPE, structure fixed: lr x0.3, batch 64.
1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 5 local epochs; data-size weighting; sync. Trial 3: TPE, structure fixed: lr x3, batch 64.
1. finish_workflow chosen by policy_maestro_rules: 3 of 3 configurations trained (maestro_rules).

Model left on every worker: ablation_training (worker8), global val 85.63%, test 84.28%, installed.

### Seed 42 (run `daee0228-05fd-486c-9a01-282d32b1856f`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 82.95% | 82.83% ± 1.59% | 87.26% |
| ablation_training | completed | star | baseline-lr1x-bs32 | 28,810 | 80.52% | 80.51% ± 2.70% | 84.11% |
| ablation_training | completed | star | baseline-lr0.3x-bs64 | 28,810 | 80.89% | 80.55% ± 3.04% | 85.17% |
| ablation_training | completed | star | baseline-lr3x-bs64 | 28,810 | 78.20% | 77.93% ± 2.54% | 82.73% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 82.95% | 81.07% | 82.83% | 81.02% | – | – | – |
| ablation_training | ablation_training | 80.52% | 75.47% | 80.51% | 75.15% | -2.43 | -2.43 | – |
| ablation_training | ablation_training | 80.89% | 76.23% | 80.55% | 75.89% | +0.37 | -2.06 | – |
| ablation_training | ablation_training | 78.20% | 74.10% | 77.93% | 73.83% | -2.69 | -4.75 | – |

Agent decisions:

1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 5 local epochs; data-size weighting; sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 5 local epochs; data-size weighting; sync. Trial 2: TPE, structure fixed: lr x0.3, batch 64.
1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 5 local epochs; data-size weighting; sync. Trial 3: TPE, structure fixed: lr x3, batch 64.
1. finish_workflow chosen by policy_maestro_rules: 3 of 3 configurations trained (maestro_rules).

Model left on every worker: Baseline (worker5), global val 85.87%, test 85.40%, installed.
