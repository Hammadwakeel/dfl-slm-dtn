# Agentic end-to-end supervisor runs: UCI_HAR, 3 seeds

Generated 2026-12-28 17:13 UTC by `scripts/paper_campaign.py`.

Each seed is one independent run of the autonomous supervisor on the real
8-Jetson cluster. The on-device SLM (Qwen3.5 4B on the master Jetson) chooses
every improvement step from the allowed tools; fixed rules only start the
baseline, compress a model that met the target and stop the run. Accuracy is
the coordinator's global evaluation of every worker's model on the official
test split (mean over the 8 workers); decisions use the global validation split.

## Goal

| Setting | Value |
|---|---|
| dataset | uci_har |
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
| Baseline test accuracy | 88.46% ± 1.31 |
| Best model test accuracy | 89.78% ± 2.30 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 91.83% ± 0.53 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 89.61% | ablation_training | star | 28,294 | 92.04% ± 0.56% | n/a | 0 / 0 / 0 | 0.12 h |
| 17 | completed | 86.62% | Baseline | directed_ring | 28,294 | 86.62% ± 3.10% | n/a | 0 / 0 / 0 | 0.13 h |
| 42 | completed | 89.15% | ablation_training | star | 28,294 | 90.68% ± 1.85% | n/a | 0 / 0 / 0 | 0.14 h |

### Seed 2026 (run `d76cfc5d-2bb8-4716-9956-fd69829a2c9c`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,294 | 94.14% | 89.61% ± 1.87% | 95.81% |
| ablation_training | completed | star | baseline-lr1x-bs32 | 28,294 | 95.87% | 92.04% ± 0.56% | 95.69% |
| ablation_training | completed | star | baseline-lr0.3x-bs64 | 28,294 | 93.53% | 88.98% ± 1.29% | 94.47% |
| ablation_training | completed | star | baseline-lr3x-bs32 | 28,294 | 90.17% | 83.59% ± 7.49% | 92.66% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 94.14% | 88.86% | 89.61% | 85.75% | – | – | – |
| ablation_training | ablation_training | 95.87% | 95.65% | 92.04% | 90.84% | +1.73 | +1.73 | – |
| ablation_training | ablation_training | 93.53% | 90.76% | 88.98% | 86.87% | -2.34 | -0.61 | – |
| ablation_training | ablation_training | 90.17% | 75.54% | 83.59% | 67.66% | -3.36 | -3.97 | – |

Agent decisions:

1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 5 local epochs; data-size weighting; sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 5 local epochs; data-size weighting; sync. Trial 2: TPE, structure fixed: lr x0.3, batch 64.
1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 5 local epochs; data-size weighting; sync. Trial 3: TPE, structure fixed: lr x3, batch 32.
1. finish_workflow chosen by policy_maestro_rules: 3 of 3 configurations trained (maestro_rules).

Model left on every worker: ablation_training (worker2), global val 96.20%, test 92.43%, installed.

### Seed 17 (run `071ec157-d2d9-41ec-bb92-cdc589eaccb5`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,294 | 91.30% | 86.62% ± 3.10% | 95.62% |
| ablation_training | completed | star | baseline-lr1x-bs32 | 28,294 | 89.50% | 83.39% ± 4.47% | 94.27% |
| ablation_training | completed | star | baseline-lr3x-bs32 | 28,294 | 80.54% | 75.66% ± 3.45% | 82.94% |
| ablation_training | completed | star | baseline-lr1x-bs64 | 28,294 | 89.35% | 82.85% ± 3.89% | 94.45% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 91.30% | 86.41% | 86.62% | 83.14% | – | – | – |
| ablation_training | ablation_training | 89.50% | 80.43% | 83.39% | 76.48% | -1.80 | -1.80 | – |
| ablation_training | ablation_training | 80.54% | 72.69% | 75.66% | 68.54% | -8.97 | -10.77 | – |
| ablation_training | ablation_training | 89.35% | 81.93% | 82.85% | 76.18% | +8.81 | -1.95 | – |

Agent decisions:

1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 5 local epochs; data-size weighting; sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 5 local epochs; data-size weighting; sync. Trial 2: TPE, structure fixed: lr x3, batch 32.
1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 5 local epochs; data-size weighting; sync. Trial 3: TPE, structure fixed: lr x1, batch 64.
1. finish_workflow chosen by policy_maestro_rules: 3 of 3 configurations trained (maestro_rules).

Model left on every worker: Baseline (worker6), global val 95.24%, test 91.92%, installed.

### Seed 42 (run `019d5142-aba6-4c06-9543-de9034b028d3`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,294 | 93.21% | 89.15% ± 2.52% | 95.93% |
| ablation_training | completed | star | baseline-lr1x-bs32 | 28,294 | 94.16% | 90.68% ± 1.85% | 96.15% |
| ablation_training | completed | star | baseline-lr0.3x-bs64 | 28,294 | 91.44% | 87.99% ± 2.45% | 93.39% |
| ablation_training | completed | star | baseline-lr3x-bs32 | 28,294 | 91.81% | 88.66% ± 3.77% | 95.43% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 93.21% | 90.90% | 89.15% | 85.27% | – | – | – |
| ablation_training | ablation_training | 94.16% | 91.30% | 90.68% | 87.24% | +0.95 | +0.95 | – |
| ablation_training | ablation_training | 91.44% | 88.45% | 87.99% | 84.66% | -2.72 | -1.77 | – |
| ablation_training | ablation_training | 91.81% | 84.92% | 88.66% | 82.59% | +0.37 | -1.39 | – |

Agent decisions:

1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 5 local epochs; data-size weighting; sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 5 local epochs; data-size weighting; sync. Trial 2: TPE, structure fixed: lr x0.3, batch 64.
1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 5 local epochs; data-size weighting; sync. Trial 3: TPE, structure fixed: lr x3, batch 32.
1. finish_workflow chosen by policy_maestro_rules: 3 of 3 configurations trained (maestro_rules).

Model left on every worker: ablation_training (worker6), global val 95.79%, test 91.14%, installed.
