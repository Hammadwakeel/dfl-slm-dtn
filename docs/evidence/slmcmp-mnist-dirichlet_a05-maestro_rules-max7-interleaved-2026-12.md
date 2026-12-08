# Agentic end-to-end supervisor runs: MNIST, 3 seeds

Generated 2026-12-07 21:30 UTC by `scripts/paper_campaign.py`.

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
| decision_policy | maestro_rules |
| link_bandwidth_mbps | 38.13 |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 94.45% ± 1.80 |
| Best model test accuracy | 95.15% ± 2.36 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 97.60% ± 0.75 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 96.06% | ablation_training | star | 32,794 | 97.52% ± 0.54% | n/a | 0 / 0 / 0 | 0.38 h |
| 17 | completed | 91.94% | Baseline | directed_ring | 32,794 | 91.94% ± 3.37% | n/a | 0 / 0 / 0 | 0.39 h |
| 42 | completed | 95.35% | ablation_training | star | 32,794 | 95.99% ± 1.54% | n/a | 0 / 0 / 0 | 0.34 h |

### Seed 2026 (run `c16d77d0-372a-45b1-bf99-57703240baba`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 95.66% | 96.06% ± 0.85% | 97.91% |
| ablation_training | completed | star | baseline-lr1x-bs32 | 32,794 | 96.93% | 97.28% ± 0.81% | 96.98% |
| ablation_training | completed | star | baseline-lr0.3x-bs64 | 32,794 | 95.69% | 96.37% ± 0.79% | 96.38% |
| ablation_training | completed | star | baseline-lr3x-bs32 | 32,794 | 97.10% | 97.52% ± 0.54% | 97.80% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 95.66% | 93.93% | 96.06% | 94.64% | – | – | – |
| ablation_training | ablation_training | 96.93% | 95.90% | 97.28% | 96.23% | +1.26 | +1.26 | – |
| ablation_training | ablation_training | 95.69% | 94.62% | 96.37% | 95.38% | -1.23 | +0.03 | – |
| ablation_training | ablation_training | 97.10% | 96.62% | 97.52% | 96.94% | +1.40 | +1.43 | – |

Agent decisions:

1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 3 local epochs; data-size weighting; sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 3 local epochs; data-size weighting; sync. Trial 2: TPE, structure fixed: lr x0.3, batch 64.
1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 3 local epochs; data-size weighting; sync. Trial 3: TPE, structure fixed: lr x3, batch 32.
1. finish_workflow chosen by policy_maestro_rules: 3 of 3 configurations trained (maestro_rules).

Model left on every worker: ablation_training (worker1), global val 98.17%, test 98.61%, installed.

### Seed 17 (run `dc6486a7-892b-4613-afad-307adb89bd75`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 91.89% | 91.94% ± 3.37% | 97.23% |
| ablation_training | completed | star | baseline-lr1x-bs32 | 32,794 | 88.67% | 88.69% ± 4.91% | 97.11% |
| ablation_training | completed | star | baseline-lr3x-bs64 | 32,794 | 87.76% | 88.49% ± 4.99% | 97.00% |
| ablation_training | completed | star | baseline-lr0.3x-bs32 | 32,794 | 88.30% | 88.29% ± 4.38% | 96.98% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 91.89% | 87.15% | 91.94% | 87.29% | – | – | – |
| ablation_training | ablation_training | 88.67% | 78.13% | 88.69% | 78.40% | -3.22 | -3.22 | – |
| ablation_training | ablation_training | 87.76% | 81.06% | 88.49% | 82.63% | -0.91 | -4.13 | – |
| ablation_training | ablation_training | 88.30% | 80.51% | 88.29% | 81.11% | +0.54 | -3.59 | – |

Agent decisions:

1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 3 local epochs; data-size weighting; sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 3 local epochs; data-size weighting; sync. Trial 2: TPE, structure fixed: lr x3, batch 64.
1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 3 local epochs; data-size weighting; sync. Trial 3: TPE, structure fixed: lr x0.3, batch 32.
1. finish_workflow chosen by policy_maestro_rules: 3 of 3 configurations trained (maestro_rules).

Model left on every worker: Baseline (worker5), global val 96.83%, test 96.81%, installed.

### Seed 42 (run `82f69a84-5784-46ab-99e8-32015822dff0`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 95.01% | 95.35% ± 2.39% | 96.22% |
| ablation_training | completed | star | baseline-lr1x-bs32 | 32,794 | 94.86% | 95.08% ± 2.32% | 97.35% |
| ablation_training | completed | star | baseline-lr3x-bs64 | 32,794 | 95.92% | 95.99% ± 1.54% | 97.74% |
| ablation_training | completed | star | baseline-lr0.3x-bs64 | 32,794 | 93.98% | 94.33% ± 2.61% | 97.01% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 95.01% | 89.08% | 95.35% | 89.82% | – | – | – |
| ablation_training | ablation_training | 94.86% | 90.00% | 95.08% | 90.03% | -0.15 | -0.15 | – |
| ablation_training | ablation_training | 95.92% | 92.35% | 95.99% | 92.29% | +1.06 | +0.91 | – |
| ablation_training | ablation_training | 93.98% | 88.68% | 94.33% | 88.88% | -1.94 | -1.03 | – |

Agent decisions:

1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 3 local epochs; data-size weighting; sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 3 local epochs; data-size weighting; sync. Trial 2: TPE, structure fixed: lr x3, batch 64.
1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 3 local epochs; data-size weighting; sync. Trial 3: TPE, structure fixed: lr x0.3, batch 64.
1. finish_workflow chosen by policy_maestro_rules: 3 of 3 configurations trained (maestro_rules).

Model left on every worker: ablation_training (worker2), global val 97.32%, test 97.38%, installed.
