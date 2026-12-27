# Agentic end-to-end supervisor runs: FEMNIST, 3 seeds

Generated 2026-12-27 06:01 UTC by `scripts/paper_campaign.py`.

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
| dataset_split | dirichlet_a07 |
| rounds | 15 |
| local_epochs | 5 |
| measure_each_step | True |
| decision_policy | maestro_rules |
| link_bandwidth_mbps | 38.13 |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 72.76% ± 0.88 |
| Best model test accuracy | 73.71% ± 1.66 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 77.43% ± 1.97 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 71.51% | Baseline | directed_ring | 35,518 | 71.51% ± 2.36% | n/a | 0 / 0 / 0 | 0.40 h |
| 17 | completed | 73.32% | ablation_training | star | 35,518 | 74.10% ± 3.56% | n/a | 0 / 0 / 0 | 0.40 h |
| 42 | completed | 73.44% | ablation_training | star | 35,518 | 75.51% ± 2.01% | n/a | 0 / 0 / 0 | 0.38 h |

### Seed 2026 (run `f62e5301-cb94-4ae1-82e9-de0484c1a0b9`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 71.82% | 71.51% ± 2.36% | 78.41% |
| ablation_training | completed | star | baseline-lr1x-bs32 | 35,518 | 71.36% | 71.07% ± 2.73% | 78.21% |
| ablation_training | completed | star | baseline-lr0.3x-bs32 | 35,518 | 69.97% | 69.71% ± 2.56% | 78.00% |
| ablation_training | completed | star | baseline-lr1x-bs64 | 35,518 | 69.83% | 68.69% ± 1.43% | 76.93% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 71.82% | 67.38% | 71.51% | 66.65% | – | – | – |
| ablation_training | ablation_training | 71.36% | 66.79% | 71.07% | 67.20% | -0.46 | -0.46 | – |
| ablation_training | ablation_training | 69.97% | 65.38% | 69.71% | 65.80% | -1.39 | -1.85 | – |
| ablation_training | ablation_training | 69.83% | 67.68% | 68.69% | 66.49% | -0.14 | -2.00 | – |

Agent decisions:

1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 5 local epochs; data-size weighting; sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 5 local epochs; data-size weighting; sync. Trial 2: TPE, structure fixed: lr x0.3, batch 32.
1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 5 local epochs; data-size weighting; sync. Trial 3: TPE, structure fixed: lr x1, batch 64.
1. finish_workflow chosen by policy_maestro_rules: 3 of 3 configurations trained (maestro_rules).

Model left on every worker: Baseline (worker1), global val 75.23%, test 74.65%, installed.

### Seed 17 (run `2c4436a0-2ffd-4ebe-8126-a88f607cecce`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 73.53% | 73.32% ± 3.52% | 79.67% |
| ablation_training | completed | star | baseline-lr1x-bs32 | 35,518 | 72.16% | 72.13% ± 2.97% | 77.89% |
| ablation_training | completed | star | baseline-lr0.3x-bs64 | 35,518 | 71.54% | 71.33% ± 3.45% | 78.01% |
| ablation_training | completed | star | baseline-lr3x-bs32 | 35,518 | 74.15% | 74.10% ± 3.56% | 80.30% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 73.53% | 67.18% | 73.32% | 66.81% | – | – | – |
| ablation_training | ablation_training | 72.16% | 66.54% | 72.13% | 66.25% | -1.38 | -1.38 | – |
| ablation_training | ablation_training | 71.54% | 64.36% | 71.33% | 63.77% | -0.62 | -1.99 | – |
| ablation_training | ablation_training | 74.15% | 67.26% | 74.10% | 66.84% | +2.61 | +0.62 | – |

Agent decisions:

1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 5 local epochs; data-size weighting; sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 5 local epochs; data-size weighting; sync. Trial 2: TPE, structure fixed: lr x0.3, batch 64.
1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 5 local epochs; data-size weighting; sync. Trial 3: TPE, structure fixed: lr x3, batch 32.
1. finish_workflow chosen by policy_maestro_rules: 3 of 3 configurations trained (maestro_rules).

Model left on every worker: ablation_training (worker1), global val 78.38%, test 78.59%, installed.

### Seed 42 (run `33b9f81a-811e-4349-9c85-4a9233f3c421`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 73.86% | 73.44% ± 1.95% | 77.18% |
| ablation_training | completed | star | baseline-lr1x-bs32 | 35,518 | 73.46% | 73.67% ± 2.53% | 79.65% |
| ablation_training | completed | star | baseline-lr3x-bs64 | 35,518 | 75.84% | 75.51% ± 2.01% | 80.95% |
| ablation_training | completed | star | baseline-lr0.3x-bs64 | 35,518 | 73.72% | 73.59% ± 1.94% | 79.42% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 73.86% | 69.61% | 73.44% | 69.33% | – | – | – |
| ablation_training | ablation_training | 73.46% | 70.96% | 73.67% | 71.40% | -0.40 | -0.40 | – |
| ablation_training | ablation_training | 75.84% | 72.25% | 75.51% | 71.69% | +2.38 | +1.98 | – |
| ablation_training | ablation_training | 73.72% | 71.03% | 73.59% | 70.59% | -2.12 | -0.14 | – |

Agent decisions:

1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 5 local epochs; data-size weighting; sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 5 local epochs; data-size weighting; sync. Trial 2: TPE, structure fixed: lr x3, batch 64.
1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 5 local epochs; data-size weighting; sync. Trial 3: TPE, structure fixed: lr x0.3, batch 64.
1. finish_workflow chosen by policy_maestro_rules: 3 of 3 configurations trained (maestro_rules).

Model left on every worker: ablation_training (worker1), global val 79.58%, test 79.05%, installed.
