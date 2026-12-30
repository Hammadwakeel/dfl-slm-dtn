# Agentic end-to-end supervisor runs: GTSRB, 3 seeds

Generated 2026-12-30 01:02 UTC by `scripts/paper_campaign.py`.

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
| dataset_split | dirichlet_a01 |
| rounds | 15 |
| local_epochs | 5 |
| measure_each_step | True |
| decision_policy | maestro_rules |
| link_bandwidth_mbps | 38.13 |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 47.15% ± 2.75 |
| Best model test accuracy | 47.19% ± 2.66 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 59.32% ± 2.68 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 50.00% | ablation_training | star | 33,643 | 49.28% ± 6.32% | n/a | 0 / 0 / 0 | 0.44 h |
| 17 | completed | 48.00% | ablation_training | star | 33,643 | 48.86% ± 7.21% | n/a | 0 / 0 / 0 | 0.48 h |
| 42 | completed | 43.44% | Baseline | directed_ring | 33,643 | 43.44% ± 7.21% | n/a | 0 / 0 / 0 | 0.43 h |

### Seed 2026 (run `045b8cdc-f4ca-4b2d-9785-bf730ae518f5`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 33,643 | 52.74% | 50.00% ± 9.18% | 58.89% |
| ablation_training | completed | star | baseline-lr1x-bs32 | 33,643 | 52.79% | 49.28% ± 6.32% | 80.62% |
| ablation_training | completed | star | baseline-lr0.3x-bs32 | 33,643 | 49.81% | 46.20% ± 6.87% | 78.38% |
| ablation_training | completed | star | baseline-lr3x-bs32 | 33,643 | 47.41% | 45.14% ± 7.47% | 77.78% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 52.74% | 36.19% | 50.00% | 32.78% | – | – | – |
| ablation_training | ablation_training | 52.79% | 46.31% | 49.28% | 42.41% | +0.04 | +0.04 | – |
| ablation_training | ablation_training | 49.81% | 41.14% | 46.20% | 36.90% | -2.98 | -2.94 | – |
| ablation_training | ablation_training | 47.41% | 34.71% | 45.14% | 32.63% | -2.39 | -5.33 | – |

Agent decisions:

1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 5 local epochs; data-size weighting; sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 5 local epochs; data-size weighting; sync. Trial 2: TPE, structure fixed: lr x0.3, batch 32.
1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 5 local epochs; data-size weighting; sync. Trial 3: TPE, structure fixed: lr x3, batch 32.
1. finish_workflow chosen by policy_maestro_rules: 3 of 3 configurations trained (maestro_rules).

Model left on every worker: ablation_training (worker1), global val 61.67%, test 57.51%, installed.

### Seed 17 (run `df41493f-c98b-409a-91d3-e457d3739cb4`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 33,643 | 50.63% | 48.00% ± 3.72% | 62.61% |
| ablation_training | completed | star | baseline-lr1x-bs32 | 33,643 | 51.93% | 48.86% ± 7.21% | 66.35% |
| ablation_training | completed | star | baseline-lr0.3x-bs32 | 33,643 | 47.57% | 44.08% ± 4.47% | 63.02% |
| ablation_training | completed | star | baseline-lr3x-bs32 | 33,643 | 50.94% | 47.62% ± 7.32% | 65.16% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 50.63% | 45.32% | 48.00% | 42.02% | – | – | – |
| ablation_training | ablation_training | 51.93% | 41.49% | 48.86% | 38.72% | +1.30 | +1.30 | – |
| ablation_training | ablation_training | 47.57% | 41.06% | 44.08% | 38.61% | -4.36 | -3.06 | – |
| ablation_training | ablation_training | 50.94% | 41.72% | 47.62% | 39.58% | +3.37 | +0.31 | – |

Agent decisions:

1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 5 local epochs; data-size weighting; sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 5 local epochs; data-size weighting; sync. Trial 2: TPE, structure fixed: lr x0.3, batch 32.
1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 5 local epochs; data-size weighting; sync. Trial 3: TPE, structure fixed: lr x3, batch 32.
1. finish_workflow chosen by policy_maestro_rules: 3 of 3 configurations trained (maestro_rules).

Model left on every worker: ablation_training (worker1), global val 68.83%, test 63.11%, installed.

### Seed 42 (run `4394d1ed-85fe-4219-b783-e2db63f9fb0a`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 33,643 | 45.33% | 43.44% ± 7.21% | 65.25% |
| ablation_training | completed | star | baseline-lr1x-bs32 | 33,643 | 41.52% | 39.10% ± 5.18% | 74.17% |
| ablation_training | completed | star | baseline-lr3x-bs32 | 33,643 | 39.36% | 38.17% ± 5.26% | 73.44% |
| ablation_training | completed | star | baseline-lr0.3x-bs32 | 33,643 | 39.27% | 36.83% ± 5.35% | 71.07% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 45.33% | 33.69% | 43.44% | 31.35% | – | – | – |
| ablation_training | ablation_training | 41.52% | 31.22% | 39.10% | 29.10% | -3.81 | -3.81 | – |
| ablation_training | ablation_training | 39.36% | 28.31% | 38.17% | 27.37% | -2.16 | -5.97 | – |
| ablation_training | ablation_training | 39.27% | 26.60% | 36.83% | 26.00% | -0.09 | -6.06 | – |

Agent decisions:

1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 5 local epochs; data-size weighting; sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 5 local epochs; data-size weighting; sync. Trial 2: TPE, structure fixed: lr x3, batch 32.
1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 5 local epochs; data-size weighting; sync. Trial 3: TPE, structure fixed: lr x0.3, batch 32.
1. finish_workflow chosen by policy_maestro_rules: 3 of 3 configurations trained (maestro_rules).

Model left on every worker: Baseline (worker6), global val 58.53%, test 57.32%, installed.
