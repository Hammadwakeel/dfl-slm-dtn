# Agentic end-to-end supervisor runs: UCI_HAR, 3 seeds

Generated 2026-12-29 00:06 UTC by `scripts/paper_campaign.py`.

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
| dataset_split | dirichlet_a01 |
| rounds | 10 |
| local_epochs | 5 |
| measure_each_step | True |
| decision_policy | maestro_rules |
| link_bandwidth_mbps | 38.13 |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 56.03% ± 4.71 |
| Best model test accuracy | 63.16% ± 12.53 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 78.48% ± 7.70 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 58.35% | ablation_training | star | 28,294 | 79.75% ± 6.28% | n/a | 0 / 0 / 0 | 0.14 h |
| 17 | completed | 49.47% | Baseline | directed_ring | 28,294 | 49.47% ± 16.31% | n/a | 0 / 0 / 0 | 0.16 h |
| 42 | completed | 60.26% | Baseline | directed_ring | 28,294 | 60.26% ± 10.28% | n/a | 0 / 0 / 0 | 0.15 h |

### Seed 2026 (run `0dae8c7c-6acf-4a28-a2d5-6e13094af95e`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,294 | 59.04% | 58.35% ± 19.15% | 78.44% |
| ablation_training | completed | star | baseline-lr1x-bs32 | 28,294 | 82.13% | 79.75% ± 6.28% | 69.29% |
| ablation_training | completed | star | baseline-lr3x-bs64 | 28,294 | 80.57% | 78.47% ± 4.94% | 66.52% |
| ablation_training | completed | star | baseline-lr0.3x-bs32 | 28,294 | 81.76% | 79.22% ± 4.62% | 67.49% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 59.04% | 29.48% | 58.35% | 32.17% | – | – | – |
| ablation_training | ablation_training | 82.13% | 67.93% | 79.75% | 65.97% | +23.10 | +23.10 | – |
| ablation_training | ablation_training | 80.57% | 69.57% | 78.47% | 69.73% | -1.56 | +21.54 | – |
| ablation_training | ablation_training | 81.76% | 70.24% | 79.22% | 69.56% | +1.19 | +22.72 | – |

Agent decisions:

1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 5 local epochs; data-size weighting; sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 5 local epochs; data-size weighting; sync. Trial 2: TPE, structure fixed: lr x3, batch 64.
1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 5 local epochs; data-size weighting; sync. Trial 3: TPE, structure fixed: lr x0.3, batch 32.
1. finish_workflow chosen by policy_maestro_rules: 3 of 3 configurations trained (maestro_rules).

Model left on every worker: ablation_training (worker6), global val 91.44%, test 87.85%, installed.

### Seed 17 (run `ed4eca85-2e79-4c8b-9b50-8635ece99df2`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,294 | 50.63% | 49.47% ± 16.31% | 79.32% |
| ablation_training | completed | star | baseline-lr1x-bs32 | 28,294 | 48.47% | 46.44% ± 16.71% | 63.30% |
| ablation_training | completed | star | baseline-lr0.3x-bs64 | 28,294 | 48.37% | 46.30% ± 12.65% | 73.37% |
| ablation_training | completed | star | baseline-lr3x-bs32 | 28,294 | 43.53% | 42.84% ± 14.48% | 67.11% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 50.63% | 34.24% | 49.47% | 33.46% | – | – | – |
| ablation_training | ablation_training | 48.47% | 34.24% | 46.44% | 33.32% | -2.16 | -2.16 | – |
| ablation_training | ablation_training | 48.37% | 34.24% | 46.30% | 33.36% | -0.10 | -2.26 | – |
| ablation_training | ablation_training | 43.53% | 34.24% | 42.84% | 33.39% | -4.84 | -7.10 | – |

Agent decisions:

1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 5 local epochs; data-size weighting; sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 5 local epochs; data-size weighting; sync. Trial 2: TPE, structure fixed: lr x0.3, batch 64.
1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 5 local epochs; data-size weighting; sync. Trial 3: TPE, structure fixed: lr x3, batch 32.
1. finish_workflow chosen by policy_maestro_rules: 3 of 3 configurations trained (maestro_rules).

Model left on every worker: Baseline (worker8), global val 77.58%, test 78.59%, installed.

### Seed 42 (run `ad98cfba-ecff-438d-950f-ecafb5783934`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,294 | 61.80% | 60.26% ± 10.28% | 85.83% |
| ablation_training | completed | star | baseline-lr1x-bs32 | 28,294 | 52.45% | 53.33% ± 10.71% | 90.44% |
| ablation_training | completed | star | baseline-lr0.3x-bs64 | 28,294 | 49.47% | 49.61% ± 8.96% | 82.45% |
| ablation_training | completed | star | baseline-lr3x-bs32 | 28,294 | 48.57% | 48.71% ± 8.04% | 81.82% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 61.80% | 43.75% | 60.26% | 40.18% | – | – | – |
| ablation_training | ablation_training | 52.45% | 32.07% | 53.33% | 33.53% | -9.36 | -9.36 | – |
| ablation_training | ablation_training | 49.47% | 32.20% | 49.61% | 31.73% | -2.97 | -12.33 | – |
| ablation_training | ablation_training | 48.57% | 33.70% | 48.71% | 36.21% | -0.90 | -13.23 | – |

Agent decisions:

1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 5 local epochs; data-size weighting; sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 5 local epochs; data-size weighting; sync. Trial 2: TPE, structure fixed: lr x0.3, batch 64.
1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 5 local epochs; data-size weighting; sync. Trial 3: TPE, structure fixed: lr x3, batch 32.
1. finish_workflow chosen by policy_maestro_rules: 3 of 3 configurations trained (maestro_rules).

Model left on every worker: Baseline (worker6), global val 73.78%, test 68.99%, installed.
