# Agentic end-to-end supervisor runs: FEMNIST, 3 seeds

Generated 2026-12-09 07:07 UTC by `scripts/paper_campaign.py`.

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
| dataset_split | dirichlet_a05 |
| rounds | 15 |
| local_epochs | 5 |
| measure_each_step | True |
| decision_policy | maestro_rules |
| link_bandwidth_mbps | 38.13 |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 68.94% ± 1.76 |
| Best model test accuracy | 71.54% ± 1.63 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 75.41% ± 2.34 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 66.79% | ablation_training | star | 35,518 | 69.79% ± 2.12% | n/a | 0 / 0 / 0 | 0.43 h |
| 17 | completed | 71.10% | Baseline | directed_ring | 35,518 | 71.10% ± 2.24% | n/a | 0 / 0 / 0 | 0.41 h |
| 42 | completed | 68.94% | ablation_training | star | 35,518 | 73.71% ± 2.28% | n/a | 0 / 0 / 0 | 0.45 h |

### Seed 2026 (run `ae7f31a8-524a-477b-88b0-7b5565c7c7a1`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 67.34% | 66.79% ± 2.97% | 74.93% |
| ablation_training | completed | star | baseline-lr1x-bs32 | 35,518 | 68.02% | 67.36% ± 3.21% | 76.34% |
| ablation_training | completed | star | baseline-lr3x-bs32 | 35,518 | 70.32% | 69.79% ± 2.12% | 78.23% |
| ablation_training | completed | star | baseline-lr3x-bs64 | 35,518 | 68.59% | 67.71% ± 2.72% | 76.18% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 67.34% | 60.93% | 66.79% | 59.68% | – | – | – |
| ablation_training | ablation_training | 68.02% | 61.08% | 67.36% | 60.40% | +0.68 | +0.68 | – |
| ablation_training | ablation_training | 70.32% | 66.86% | 69.79% | 66.84% | +2.30 | +2.98 | – |
| ablation_training | ablation_training | 68.59% | 62.76% | 67.71% | 62.01% | -1.73 | +1.25 | – |

Agent decisions:

1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 5 local epochs; data-size weighting; sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 5 local epochs; data-size weighting; sync. Trial 2: TPE, structure fixed: lr x3, batch 32.
1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 5 local epochs; data-size weighting; sync. Trial 3: TPE, structure fixed: lr x3, batch 64.
1. finish_workflow chosen by policy_maestro_rules: 3 of 3 configurations trained (maestro_rules).

Model left on every worker: ablation_training (worker1), global val 74.55%, test 73.72%, installed.

### Seed 17 (run `8ddbf097-a312-455b-855b-67d86b673c00`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 71.08% | 71.10% ± 2.24% | 78.10% |
| ablation_training | completed | star | baseline-lr1x-bs32 | 35,518 | 69.59% | 69.98% ± 2.85% | 75.62% |
| ablation_training | completed | star | baseline-lr0.3x-bs64 | 35,518 | 67.59% | 67.54% ± 2.89% | 74.08% |
| ablation_training | completed | star | baseline-lr3x-bs32 | 35,518 | 69.97% | 70.02% ± 3.03% | 75.56% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 71.08% | 66.94% | 71.10% | 67.49% | – | – | – |
| ablation_training | ablation_training | 69.59% | 65.49% | 69.98% | 65.15% | -1.49 | -1.49 | – |
| ablation_training | ablation_training | 67.59% | 64.39% | 67.54% | 63.66% | -2.00 | -3.49 | – |
| ablation_training | ablation_training | 69.97% | 66.78% | 70.02% | 66.55% | +2.38 | -1.11 | – |

Agent decisions:

1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 5 local epochs; data-size weighting; sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 5 local epochs; data-size weighting; sync. Trial 2: TPE, structure fixed: lr x0.3, batch 64.
1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 5 local epochs; data-size weighting; sync. Trial 3: TPE, structure fixed: lr x3, batch 32.
1. finish_workflow chosen by policy_maestro_rules: 3 of 3 configurations trained (maestro_rules).

Model left on every worker: Baseline (worker7), global val 74.71%, test 73.80%, installed.

### Seed 42 (run `5fce8907-66a7-4347-8870-0f09e3880e73`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 69.47% | 68.94% ± 4.09% | 79.29% |
| ablation_training | completed | star | baseline-lr1x-bs32 | 35,518 | 72.94% | 72.89% ± 2.59% | 80.57% |
| ablation_training | completed | star | baseline-lr0.3x-bs64 | 35,518 | 71.19% | 70.66% ± 2.58% | 79.66% |
| ablation_training | completed | star | baseline-lr3x-bs32 | 35,518 | 73.95% | 73.71% ± 2.28% | 81.79% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 69.47% | 59.91% | 68.94% | 59.81% | – | – | – |
| ablation_training | ablation_training | 72.94% | 68.98% | 72.89% | 68.99% | +3.46 | +3.46 | – |
| ablation_training | ablation_training | 71.19% | 67.81% | 70.66% | 67.20% | -1.75 | +1.71 | – |
| ablation_training | ablation_training | 73.95% | 71.26% | 73.71% | 71.27% | +2.77 | +4.48 | – |

Agent decisions:

1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 5 local epochs; data-size weighting; sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 5 local epochs; data-size weighting; sync. Trial 2: TPE, structure fixed: lr x0.3, batch 64.
1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 5 local epochs; data-size weighting; sync. Trial 3: TPE, structure fixed: lr x3, batch 32.
1. finish_workflow chosen by policy_maestro_rules: 3 of 3 configurations trained (maestro_rules).

Model left on every worker: ablation_training (worker1), global val 79.51%, test 78.73%, installed.
