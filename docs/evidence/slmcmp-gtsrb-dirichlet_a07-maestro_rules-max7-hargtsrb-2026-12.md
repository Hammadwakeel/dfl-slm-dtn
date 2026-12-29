# Agentic end-to-end supervisor runs: GTSRB, 3 seeds

Generated 2026-12-29 18:56 UTC by `scripts/paper_campaign.py`.

Each seed is one independent run of the autonomous supervisor on the real
8-Jetson cluster. The on-device SLM (Qwen3.5 4B on the master Jetson) chooses
every improvement step from the allowed tools; fixed rules only start the
baseline, compress a model that met the target and stop the run. Accuracy is
the coordinator's global evaluation of every worker's model on the official
test split (mean over the 8 workers); decisions use the global validation split.

## Goal

| Setting | Value |
|---|---|
| dataset | gtsrb |
| target_accuracy | 0.995 |
| max_experiments | 7 |
| time_budget_minutes | 720 |
| dataset_split | dirichlet_a07 |
| rounds | 15 |
| local_epochs | 5 |
| measure_each_step | True |
| decision_policy | maestro_rules |
| link_bandwidth_mbps | 38.13 |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 85.93% ± 0.64 |
| Best model test accuracy | 86.41% ± 0.63 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 91.48% ± 0.44 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 85.80% | ablation_training | star | 33,643 | 86.64% ± 2.96% | n/a | 0 / 0 / 0 | 0.37 h |
| 17 | completed | 86.77% | ablation_training | star | 33,643 | 85.54% ± 2.37% | n/a | 0 / 0 / 0 | 1.10 h |
| 42 | completed | 85.22% | ablation_training | star | 33,643 | 87.04% ± 2.20% | n/a | 0 / 0 / 0 | 0.35 h |

### Seed 2026 (run `6b953a02-0b60-45dd-828d-7d8b10893787`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 33,643 | 90.66% | 85.80% ± 2.39% | 92.96% |
| ablation_training | completed | star | baseline-lr1x-bs32 | 33,643 | 92.44% | 86.64% ± 2.96% | 96.66% |
| ablation_training | completed | star | baseline-lr0.3x-bs32 | 33,643 | 86.95% | 79.55% ± 2.76% | 92.49% |
| ablation_training | completed | star | baseline-lr3x-bs32 | 33,643 | 90.33% | 84.73% ± 2.89% | 95.52% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 90.66% | 86.51% | 85.80% | 82.22% | – | – | – |
| ablation_training | ablation_training | 92.44% | 87.94% | 86.64% | 81.52% | +1.78 | +1.78 | – |
| ablation_training | ablation_training | 86.95% | 81.56% | 79.55% | 76.08% | -5.48 | -3.71 | – |
| ablation_training | ablation_training | 90.33% | 85.77% | 84.73% | 81.10% | +3.38 | -0.33 | – |

Agent decisions:

1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 5 local epochs; data-size weighting; sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 5 local epochs; data-size weighting; sync. Trial 2: TPE, structure fixed: lr x0.3, batch 32.
1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 5 local epochs; data-size weighting; sync. Trial 3: TPE, structure fixed: lr x3, batch 32.
1. finish_workflow chosen by policy_maestro_rules: 3 of 3 configurations trained (maestro_rules).

Model left on every worker: ablation_training (worker1), global val 97.27%, test 91.66%, installed.

### Seed 17 (run `2c754c20-a00e-431f-9487-1180aaafe870`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 33,643 | 91.50% | 86.77% ± 1.64% | 93.87% |
| ablation_training | completed | star | baseline-lr1x-bs32 | 33,643 | 90.31% | 85.44% ± 2.70% | 91.96% |
| ablation_training | completed | star | baseline-lr3x-bs32 | 33,643 | 91.74% | 85.54% ± 2.37% | 94.54% |
| ablation_training | completed | star | baseline-lr0.3x-bs32 | 33,643 | 87.85% | 81.61% ± 2.68% | 91.07% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 91.50% | 88.75% | 86.77% | 84.66% | – | – | – |
| ablation_training | ablation_training | 90.31% | 87.38% | 85.44% | 82.95% | -1.19 | -1.19 | – |
| ablation_training | ablation_training | 91.74% | 88.98% | 85.54% | 83.13% | +1.42 | +0.23 | – |
| ablation_training | ablation_training | 87.85% | 82.96% | 81.61% | 76.95% | -3.88 | -3.65 | – |

Agent decisions:

1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 5 local epochs; data-size weighting; sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 5 local epochs; data-size weighting; sync. Trial 2: TPE, structure fixed: lr x3, batch 32.
1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 5 local epochs; data-size weighting; sync. Trial 3: TPE, structure fixed: lr x0.3, batch 32.
1. finish_workflow chosen by policy_maestro_rules: 3 of 3 configurations trained (maestro_rules).

Model left on every worker: ablation_training (worker1), global val 96.76%, test 90.87%, installed.

### Seed 42 (run `3c39c834-9076-4d53-9a0a-0357dc616ee7`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 33,643 | 90.05% | 85.22% ± 1.64% | 93.73% |
| ablation_training | completed | star | baseline-lr1x-bs32 | 33,643 | 91.88% | 87.04% ± 2.20% | 96.09% |
| ablation_training | completed | star | baseline-lr3x-bs32 | 33,643 | 91.49% | 85.50% ± 2.62% | 95.55% |
| ablation_training | completed | star | baseline-lr0.3x-bs32 | 33,643 | 86.26% | 80.09% ± 2.20% | 93.10% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 90.05% | 87.78% | 85.22% | 83.03% | – | – | – |
| ablation_training | ablation_training | 91.88% | 88.65% | 87.04% | 84.61% | +1.83 | +1.83 | – |
| ablation_training | ablation_training | 91.49% | 87.58% | 85.50% | 81.90% | -0.39 | +1.44 | – |
| ablation_training | ablation_training | 86.26% | 83.78% | 80.09% | 77.86% | -5.23 | -3.79 | – |

Agent decisions:

1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 5 local epochs; data-size weighting; sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 5 local epochs; data-size weighting; sync. Trial 2: TPE, structure fixed: lr x3, batch 32.
1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 5 local epochs; data-size weighting; sync. Trial 3: TPE, structure fixed: lr x0.3, batch 32.
1. finish_workflow chosen by policy_maestro_rules: 3 of 3 configurations trained (maestro_rules).

Model left on every worker: ablation_training (worker1), global val 96.28%, test 91.91%, installed.
