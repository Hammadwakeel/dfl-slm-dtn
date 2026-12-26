# Agentic end-to-end supervisor runs: FASHION_MNIST, 3 seeds

Generated 2026-12-25 20:40 UTC by `scripts/paper_campaign.py`.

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
| dataset_split | dirichlet_a01 |
| rounds | 10 |
| local_epochs | 5 |
| measure_each_step | True |
| decision_policy | maestro_rules |
| link_bandwidth_mbps | 38.13 |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 39.29% ± 3.61 |
| Best model test accuracy | 46.73% ± 7.94 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 60.46% ± 3.94 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 34.19% | ablation_training | star | 28,810 | 40.20% ± 14.20% | n/a | 0 / 0 / 0 | 0.36 h |
| 17 | completed | 42.09% | Baseline | directed_ring | 28,810 | 42.09% ± 6.80% | n/a | 0 / 0 / 0 | 0.43 h |
| 42 | completed | 41.59% | ablation_training | star | 28,810 | 57.91% ± 1.35% | n/a | 0 / 0 / 0 | 0.46 h |

### Seed 2026 (run `e3bed4d6-1718-4db5-9a25-1bd0b9898663`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 34.38% | 34.19% ± 15.10% | 62.31% |
| ablation_training | completed | star | baseline-lr1x-bs32 | 28,810 | 33.86% | 33.35% ± 14.55% | 42.14% |
| ablation_training | completed | star | baseline-lr1x-bs64 | 28,810 | 35.86% | 35.92% ± 15.11% | 59.35% |
| ablation_training | completed | star | baseline-lr0.3x-bs64 | 28,810 | 40.51% | 40.20% ± 14.20% | 57.33% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 34.38% | 10.02% | 34.19% | 10.08% | – | – | – |
| ablation_training | ablation_training | 33.86% | 20.95% | 33.35% | 20.46% | -0.52 | -0.52 | – |
| ablation_training | ablation_training | 35.86% | 15.95% | 35.92% | 15.76% | +1.99 | +1.47 | – |
| ablation_training | ablation_training | 40.51% | 26.92% | 40.20% | 27.03% | +4.65 | +6.12 | – |

Agent decisions:

1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 5 local epochs; data-size weighting; sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 5 local epochs; data-size weighting; sync. Trial 2: TPE, structure fixed: lr x1, batch 64.
1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 5 local epochs; data-size weighting; sync. Trial 3: TPE, structure fixed: lr x0.3, batch 64.
1. finish_workflow chosen by policy_maestro_rules: 3 of 3 configurations trained (maestro_rules).

Model left on every worker: ablation_training (worker3), global val 66.40%, test 65.82%, installed.

### Seed 17 (run `98dba7db-91fa-4630-b56f-4f54b79ef882`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 42.18% | 42.09% ± 6.80% | 75.98% |
| ablation_training | completed | star | baseline-lr1x-bs32 | 28,810 | 41.91% | 41.44% ± 5.79% | 59.01% |
| ablation_training | completed | star | baseline-lr1x-bs64 | 28,810 | 40.57% | 40.22% ± 6.31% | 62.39% |
| ablation_training | completed | star | baseline-lr3x-bs32 | 28,810 | 38.28% | 38.15% ± 5.18% | 55.73% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 42.18% | 35.20% | 42.09% | 35.15% | – | – | – |
| ablation_training | ablation_training | 41.91% | 32.17% | 41.44% | 31.66% | -0.27 | -0.27 | – |
| ablation_training | ablation_training | 40.57% | 33.08% | 40.22% | 32.52% | -1.34 | -1.61 | – |
| ablation_training | ablation_training | 38.28% | 30.52% | 38.15% | 30.46% | -2.29 | -3.90 | – |

Agent decisions:

1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 5 local epochs; data-size weighting; sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 5 local epochs; data-size weighting; sync. Trial 2: TPE, structure fixed: lr x1, batch 64.
1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 5 local epochs; data-size weighting; sync. Trial 3: TPE, structure fixed: lr x3, batch 32.
1. finish_workflow chosen by policy_maestro_rules: 3 of 3 configurations trained (maestro_rules).

Model left on every worker: Baseline (worker8), global val 56.88%, test 56.47%, installed.

### Seed 42 (run `7a465571-7c3a-41e2-8758-b9b050c31a4d`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 42.08% | 41.59% ± 7.90% | 46.34% |
| ablation_training | completed | star | baseline-lr1x-bs32 | 28,810 | 53.03% | 52.94% ± 3.39% | 44.98% |
| ablation_training | completed | star | baseline-lr0.3x-bs32 | 28,810 | 58.20% | 57.91% ± 1.35% | 49.69% |
| ablation_training | completed | star | baseline-lr0.3x-bs64 | 28,810 | 58.05% | 57.82% ± 1.60% | 51.30% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 42.08% | 27.15% | 41.59% | 27.86% | – | – | – |
| ablation_training | ablation_training | 53.03% | 48.33% | 52.94% | 48.15% | +10.95 | +10.95 | – |
| ablation_training | ablation_training | 58.20% | 56.28% | 57.91% | 55.75% | +5.17 | +16.12 | – |
| ablation_training | ablation_training | 58.05% | 55.83% | 57.82% | 55.61% | -0.14 | +15.97 | – |

Agent decisions:

1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 5 local epochs; data-size weighting; sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 5 local epochs; data-size weighting; sync. Trial 2: TPE, structure fixed: lr x0.3, batch 32.
1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 5 local epochs; data-size weighting; sync. Trial 3: TPE, structure fixed: lr x0.3, batch 64.
1. finish_workflow chosen by policy_maestro_rules: 3 of 3 configurations trained (maestro_rules).

Model left on every worker: ablation_training (worker5), global val 59.53%, test 59.10%, installed.
