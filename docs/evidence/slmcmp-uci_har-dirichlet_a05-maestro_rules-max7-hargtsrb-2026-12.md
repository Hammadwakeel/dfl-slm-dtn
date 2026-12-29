# Agentic end-to-end supervisor runs: UCI_HAR, 3 seeds

Generated 2026-12-27 20:23 UTC by `scripts/paper_campaign.py`.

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
| dataset_split | dirichlet_a05 |
| rounds | 10 |
| local_epochs | 5 |
| measure_each_step | True |
| decision_policy | maestro_rules |
| link_bandwidth_mbps | 38.13 |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 85.99% ± 1.71 |
| Best model test accuracy | 88.97% ± 0.54 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 91.53% ± 1.11 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 85.32% | ablation_training | star | 28,294 | 88.93% ± 2.86% | n/a | 0 / 0 / 0 | 0.12 h |
| 17 | completed | 84.32% | ablation_training | star | 28,294 | 89.65% ± 1.46% | n/a | 0 / 0 / 0 | 0.13 h |
| 42 | completed | 88.34% | Baseline | directed_ring | 28,294 | 88.34% ± 3.45% | n/a | 0 / 0 / 0 | 0.15 h |

### Seed 2026 (run `ce5a3426-a3a1-4e4c-bc04-43d2a65472f3`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,294 | 89.59% | 85.32% ± 7.10% | 92.25% |
| ablation_training | completed | star | baseline-lr1x-bs32 | 28,294 | 92.78% | 87.52% ± 2.73% | 95.44% |
| ablation_training | completed | star | baseline-lr3x-bs64 | 28,294 | 93.14% | 88.93% ± 2.86% | 96.40% |
| ablation_training | completed | star | baseline-lr0.3x-bs64 | 28,294 | 89.25% | 84.56% ± 3.17% | 94.54% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 89.59% | 73.51% | 85.32% | 69.70% | – | – | – |
| ablation_training | ablation_training | 92.78% | 87.36% | 87.52% | 83.10% | +3.19 | +3.19 | – |
| ablation_training | ablation_training | 93.14% | 86.14% | 88.93% | 81.74% | +0.36 | +3.55 | – |
| ablation_training | ablation_training | 89.25% | 83.15% | 84.56% | 79.00% | -3.89 | -0.34 | – |

Agent decisions:

1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 5 local epochs; data-size weighting; sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 5 local epochs; data-size weighting; sync. Trial 2: TPE, structure fixed: lr x3, batch 64.
1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 5 local epochs; data-size weighting; sync. Trial 3: TPE, structure fixed: lr x0.3, batch 64.
1. finish_workflow chosen by policy_maestro_rules: 3 of 3 configurations trained (maestro_rules).

Model left on every worker: ablation_training (worker6), global val 96.06%, test 90.94%, installed.

### Seed 17 (run `7d8e8c77-6345-408e-ab4b-b49e30e6722c`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,294 | 88.81% | 84.32% ± 7.52% | 93.14% |
| ablation_training | completed | star | baseline-lr1x-bs32 | 28,294 | 94.57% | 89.65% ± 1.46% | 95.65% |
| ablation_training | completed | star | baseline-lr0.3x-bs64 | 28,294 | 92.80% | 89.76% ± 2.05% | 95.33% |
| ablation_training | completed | star | baseline-lr3x-bs32 | 28,294 | 91.90% | 88.02% ± 4.29% | 92.51% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 88.81% | 71.74% | 84.32% | 69.66% | – | – | – |
| ablation_training | ablation_training | 94.57% | 89.27% | 89.65% | 86.29% | +5.76 | +5.76 | – |
| ablation_training | ablation_training | 92.80% | 86.82% | 89.76% | 84.53% | -1.77 | +3.99 | – |
| ablation_training | ablation_training | 91.90% | 81.52% | 88.02% | 80.05% | -0.90 | +3.09 | – |

Agent decisions:

1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 5 local epochs; data-size weighting; sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 5 local epochs; data-size weighting; sync. Trial 2: TPE, structure fixed: lr x0.3, batch 64.
1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 5 local epochs; data-size weighting; sync. Trial 3: TPE, structure fixed: lr x3, batch 32.
1. finish_workflow chosen by policy_maestro_rules: 3 of 3 configurations trained (maestro_rules).

Model left on every worker: ablation_training (worker3), global val 96.06%, test 90.57%, installed.

### Seed 42 (run `9bd6e957-36a2-403f-8143-e8a2c4099093`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,294 | 91.90% | 88.34% ± 3.45% | 94.83% |
| ablation_training | completed | star | baseline-lr1x-bs32 | 28,294 | 90.96% | 87.53% ± 2.93% | 97.54% |
| ablation_training | completed | star | baseline-lr3x-bs32 | 28,294 | 88.32% | 85.54% ± 5.79% | 97.21% |
| ablation_training | completed | star | baseline-lr1x-bs64 | 28,294 | 89.03% | 85.94% ± 4.85% | 96.44% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 91.90% | 83.29% | 88.34% | 80.42% | – | – | – |
| ablation_training | ablation_training | 90.96% | 83.83% | 87.53% | 81.47% | -0.93 | -0.93 | – |
| ablation_training | ablation_training | 88.32% | 77.17% | 85.54% | 75.70% | -2.65 | -3.58 | – |
| ablation_training | ablation_training | 89.03% | 78.26% | 85.94% | 77.60% | +0.71 | -2.87 | – |

Agent decisions:

1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 5 local epochs; data-size weighting; sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 5 local epochs; data-size weighting; sync. Trial 2: TPE, structure fixed: lr x3, batch 32.
1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 5 local epochs; data-size weighting; sync. Trial 3: TPE, structure fixed: lr x1, batch 64.
1. finish_workflow chosen by policy_maestro_rules: 3 of 3 configurations trained (maestro_rules).

Model left on every worker: Baseline (worker1), global val 95.11%, test 93.08%, not installed: Could not reach worker6 to check training status: <urlopen error timed out>.
