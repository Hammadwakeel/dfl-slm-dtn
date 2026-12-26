# Agentic end-to-end supervisor runs: FEMNIST, 3 seeds

Generated 2026-12-26 07:14 UTC by `scripts/paper_campaign.py`.

Each seed is one independent run of the autonomous supervisor on the real
8-Jetson cluster. The on-device SLM (Qwen3.5 4B on the master Jetson) chooses
every improvement step from the allowed tools; fixed rules only start the
baseline, compress a model that met the target and stop the run. Accuracy is
the coordinator's global evaluation of every worker's model on the official
test split (mean over the 8 workers); decisions use the global validation split.

## Goal

| Setting | Value |
|---|---|
| dataset | femnist |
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
| Baseline test accuracy | 37.96% ± 1.82 |
| Best model test accuracy | 44.37% ± 6.30 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 50.66% ± 6.20 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 39.75% | ablation_training | star | 35,518 | 49.25% ± 3.69% | n/a | 0 / 0 / 0 | 0.48 h |
| 17 | completed | 35.47% | Baseline | directed_ring | 35,518 | 35.47% ± 4.55% | n/a | 0 / 0 / 0 | 0.56 h |
| 42 | completed | 38.67% | ablation_training | star | 35,518 | 48.38% ± 3.85% | n/a | 0 / 0 / 0 | 0.60 h |

### Seed 2026 (run `8e66099b-85b2-4252-a061-9f6d9bb6d943`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 39.88% | 39.75% ± 2.59% | 55.80% |
| ablation_training | completed | star | baseline-lr1x-bs32 | 35,518 | 44.53% | 44.69% ± 2.22% | 44.32% |
| ablation_training | completed | star | baseline-lr3x-bs32 | 35,518 | 49.02% | 49.25% ± 3.69% | 50.47% |
| ablation_training | completed | star | baseline-lr3x-bs64 | 35,518 | 48.10% | 47.98% ± 2.42% | 49.96% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 39.88% | 36.21% | 39.75% | 35.46% | – | – | – |
| ablation_training | ablation_training | 44.53% | 41.29% | 44.69% | 41.29% | +4.65 | +4.65 | – |
| ablation_training | ablation_training | 49.02% | 45.14% | 49.25% | 45.79% | +4.49 | +9.14 | – |
| ablation_training | ablation_training | 48.10% | 44.91% | 47.98% | 45.06% | -0.92 | +8.22 | – |

Agent decisions:

1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 5 local epochs; data-size weighting; sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 5 local epochs; data-size weighting; sync. Trial 2: TPE, structure fixed: lr x3, batch 32.
1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 5 local epochs; data-size weighting; sync. Trial 3: TPE, structure fixed: lr x3, batch 64.
1. finish_workflow chosen by policy_maestro_rules: 3 of 3 configurations trained (maestro_rules).

Model left on every worker: ablation_training (worker1), global val 57.23%, test 57.59%, installed.

### Seed 17 (run `e6952420-f67f-44f6-9a6b-c9e8343f6fd9`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 35.75% | 35.47% ± 4.55% | 40.36% |
| ablation_training | completed | star | baseline-lr1x-bs32 | 35,518 | 35.27% | 35.10% ± 4.60% | 57.49% |
| ablation_training | completed | star | baseline-lr0.3x-bs64 | 35,518 | 34.50% | 34.43% ± 3.35% | 62.65% |
| ablation_training | completed | star | baseline-lr3x-bs32 | 35,518 | 35.74% | 35.79% ± 3.49% | 60.31% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 35.75% | 27.52% | 35.47% | 27.91% | – | – | – |
| ablation_training | ablation_training | 35.27% | 26.24% | 35.10% | 25.79% | -0.47 | -0.47 | – |
| ablation_training | ablation_training | 34.50% | 30.27% | 34.43% | 30.17% | -0.77 | -1.24 | – |
| ablation_training | ablation_training | 35.74% | 30.39% | 35.79% | 30.81% | +1.24 | -0.01 | – |

Agent decisions:

1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 5 local epochs; data-size weighting; sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 5 local epochs; data-size weighting; sync. Trial 2: TPE, structure fixed: lr x0.3, batch 64.
1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 5 local epochs; data-size weighting; sync. Trial 3: TPE, structure fixed: lr x3, batch 32.
1. finish_workflow chosen by policy_maestro_rules: 3 of 3 configurations trained (maestro_rules).

Model left on every worker: Baseline (worker7), global val 42.46%, test 42.54%, installed.

### Seed 42 (run `f9e76e03-f943-474b-b72a-a445d4aa66d9`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 38.66% | 38.67% ± 5.19% | 54.90% |
| ablation_training | completed | star | baseline-lr1x-bs32 | 35,518 | 48.11% | 48.38% ± 3.85% | 61.24% |
| ablation_training | completed | star | baseline-lr1x-bs64 | 35,518 | 47.64% | 47.72% ± 4.40% | 61.84% |
| ablation_training | completed | star | baseline-lr3x-bs32 | 35,518 | 47.18% | 47.08% ± 3.67% | 61.21% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 38.66% | 31.66% | 38.67% | 31.71% | – | – | – |
| ablation_training | ablation_training | 48.11% | 38.81% | 48.38% | 39.20% | +9.45 | +9.45 | – |
| ablation_training | ablation_training | 47.64% | 37.34% | 47.72% | 36.88% | -0.47 | +8.99 | – |
| ablation_training | ablation_training | 47.18% | 40.39% | 47.08% | 40.15% | -0.47 | +8.52 | – |

Agent decisions:

1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 5 local epochs; data-size weighting; sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 5 local epochs; data-size weighting; sync. Trial 2: TPE, structure fixed: lr x1, batch 64.
1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 5 local epochs; data-size weighting; sync. Trial 3: TPE, structure fixed: lr x3, batch 32.
1. finish_workflow chosen by policy_maestro_rules: 3 of 3 configurations trained (maestro_rules).

Model left on every worker: ablation_training (worker4), global val 51.83%, test 51.85%, installed.
