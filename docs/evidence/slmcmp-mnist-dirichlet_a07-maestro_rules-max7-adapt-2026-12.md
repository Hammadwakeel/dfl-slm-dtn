# Agentic end-to-end supervisor runs: MNIST, 3 seeds

Generated 2026-12-26 15:01 UTC by `scripts/paper_campaign.py`.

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
| dataset_split | dirichlet_a07 |
| rounds | 5 |
| local_epochs | 3 |
| measure_each_step | True |
| decision_policy | maestro_rules |
| link_bandwidth_mbps | 38.13 |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 94.97% ± 2.21 |
| Best model test accuracy | 96.87% ± 1.09 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 98.33% ± 0.52 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 95.66% | ablation_training | star | 32,794 | 97.95% ± 0.56% | n/a | 0 / 0 / 0 | 0.34 h |
| 17 | completed | 91.98% | ablation_training | star | 32,794 | 95.38% ± 2.51% | n/a | 0 / 0 / 0 | 0.35 h |
| 42 | completed | 97.27% | Baseline | directed_ring | 32,794 | 97.27% ± 0.65% | n/a | 0 / 0 / 0 | 0.33 h |

### Seed 2026 (run `0b042279-d85c-43ed-ba1e-5567c3240c84`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 95.01% | 95.66% ± 3.12% | 95.55% |
| ablation_training | completed | star | baseline-lr1x-bs32 | 32,794 | 95.83% | 96.38% ± 1.49% | 97.01% |
| ablation_training | completed | star | baseline-lr3x-bs64 | 32,794 | 97.58% | 97.95% ± 0.56% | 98.04% |
| ablation_training | completed | star | baseline-lr0.3x-bs64 | 32,794 | 96.66% | 97.22% ± 0.42% | 97.54% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 95.01% | 89.43% | 95.66% | 89.86% | – | – | – |
| ablation_training | ablation_training | 95.83% | 93.95% | 96.38% | 94.13% | +0.82 | +0.82 | – |
| ablation_training | ablation_training | 97.58% | 96.78% | 97.95% | 97.18% | +1.75 | +2.56 | – |
| ablation_training | ablation_training | 96.66% | 95.88% | 97.22% | 96.53% | -0.92 | +1.65 | – |

Agent decisions:

1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 3 local epochs; data-size weighting; sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 3 local epochs; data-size weighting; sync. Trial 2: TPE, structure fixed: lr x3, batch 64.
1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 3 local epochs; data-size weighting; sync. Trial 3: TPE, structure fixed: lr x0.3, batch 64.
1. finish_workflow chosen by policy_maestro_rules: 3 of 3 configurations trained (maestro_rules).

Model left on every worker: ablation_training (worker1), global val 98.45%, test 99.03%, installed.

### Seed 17 (run `39abd7ab-293c-4ee3-aeab-c7f6a2f8211e`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 92.00% | 91.98% ± 5.01% | 97.10% |
| ablation_training | completed | star | baseline-lr1x-bs32 | 32,794 | 93.50% | 93.69% ± 3.87% | 95.92% |
| ablation_training | completed | star | baseline-lr0.3x-bs32 | 32,794 | 94.69% | 95.01% ± 3.08% | 97.10% |
| ablation_training | completed | star | baseline-lr0.3x-bs64 | 32,794 | 95.39% | 95.38% ± 2.51% | 96.97% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 92.00% | 85.15% | 91.98% | 85.22% | – | – | – |
| ablation_training | ablation_training | 93.50% | 85.98% | 93.69% | 86.25% | +1.50 | +1.50 | – |
| ablation_training | ablation_training | 94.69% | 87.60% | 95.01% | 87.98% | +1.19 | +2.69 | – |
| ablation_training | ablation_training | 95.39% | 89.08% | 95.38% | 88.97% | +0.70 | +3.39 | – |

Agent decisions:

1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 3 local epochs; data-size weighting; sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 3 local epochs; data-size weighting; sync. Trial 2: TPE, structure fixed: lr x0.3, batch 32.
1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 3 local epochs; data-size weighting; sync. Trial 3: TPE, structure fixed: lr x0.3, batch 64.
1. finish_workflow chosen by policy_maestro_rules: 3 of 3 configurations trained (maestro_rules).

Model left on every worker: ablation_training (worker1), global val 97.77%, test 97.79%, installed.

### Seed 42 (run `6b7fe39b-bb8c-4a69-897a-93817da684d3`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 97.04% | 97.27% ± 0.65% | 97.53% |
| ablation_training | completed | star | baseline-lr1x-bs32 | 32,794 | 96.71% | 96.89% ± 0.47% | 97.51% |
| ablation_training | completed | star | baseline-lr0.3x-bs64 | 32,794 | 95.98% | 96.18% ± 0.82% | 96.74% |
| ablation_training | completed | star | baseline-lr3x-bs32 | 32,794 | 96.86% | 96.88% ± 0.52% | 97.32% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 97.04% | 96.35% | 97.27% | 96.09% | – | – | – |
| ablation_training | ablation_training | 96.71% | 96.23% | 96.89% | 96.39% | -0.32 | -0.32 | – |
| ablation_training | ablation_training | 95.98% | 94.83% | 96.18% | 94.97% | -0.74 | -1.06 | – |
| ablation_training | ablation_training | 96.86% | 96.02% | 96.88% | 95.82% | +0.88 | -0.18 | – |

Agent decisions:

1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 3 local epochs; data-size weighting; sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 3 local epochs; data-size weighting; sync. Trial 2: TPE, structure fixed: lr x0.3, batch 64.
1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 3 local epochs; data-size weighting; sync. Trial 3: TPE, structure fixed: lr x3, batch 32.
1. finish_workflow chosen by policy_maestro_rules: 3 of 3 configurations trained (maestro_rules).

Model left on every worker: Baseline (worker5), global val 97.70%, test 98.18%, installed.
