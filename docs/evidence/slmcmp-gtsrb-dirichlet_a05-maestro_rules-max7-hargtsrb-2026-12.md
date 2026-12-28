# Agentic end-to-end supervisor runs: GTSRB, 3 seeds

Generated 2026-12-28 08:08 UTC by `scripts/paper_campaign.py`.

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
| dataset_split | dirichlet_a05 |
| rounds | 15 |
| local_epochs | 5 |
| measure_each_step | True |
| decision_policy | maestro_rules |
| link_bandwidth_mbps | 38.13 |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 83.00% ± 0.34 |
| Best model test accuracy | 84.02% ± 1.06 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 89.16% ± 1.67 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 83.45% | ablation_training | star | 33,643 | 85.20% ± 2.52% | n/a | 0 / 0 / 0 | 0.36 h |
| 17 | completed | 82.63% | Baseline | directed_ring | 33,643 | 82.63% ± 2.83% | n/a | 0 / 0 / 0 | 1.05 h |
| 42 | completed | 82.91% | ablation_training | star | 33,643 | 84.24% ± 3.73% | n/a | 0 / 0 / 0 | 0.38 h |

### Seed 2026 (run `210670f4-6410-48cb-a9c9-77f0366650ac`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 33,643 | 88.75% | 83.45% ± 2.09% | 92.65% |
| ablation_training | completed | star | baseline-lr1x-bs32 | 33,643 | 91.02% | 85.20% ± 2.52% | 95.51% |
| ablation_training | completed | star | baseline-lr3x-bs32 | 33,643 | 89.93% | 84.87% ± 1.83% | 94.72% |
| ablation_training | completed | star | baseline-lr0.3x-bs32 | 33,643 | 82.30% | 76.11% ± 2.52% | 88.92% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 88.75% | 82.96% | 83.45% | 79.30% | – | – | – |
| ablation_training | ablation_training | 91.02% | 86.59% | 85.20% | 81.05% | +2.27 | +2.27 | – |
| ablation_training | ablation_training | 89.93% | 85.59% | 84.87% | 82.49% | -1.09 | +1.18 | – |
| ablation_training | ablation_training | 82.30% | 77.07% | 76.11% | 73.08% | -7.63 | -6.45 | – |

Agent decisions:

1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 5 local epochs; data-size weighting; sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 5 local epochs; data-size weighting; sync. Trial 2: TPE, structure fixed: lr x3, batch 32.
1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 5 local epochs; data-size weighting; sync. Trial 3: TPE, structure fixed: lr x0.3, batch 32.
1. finish_workflow chosen by policy_maestro_rules: 3 of 3 configurations trained (maestro_rules).

Model left on every worker: ablation_training (worker1), global val 95.56%, test 89.85%, installed.

### Seed 17 (run `a59cd094-047b-4713-80bc-4c8104d94f62`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 33,643 | 87.45% | 82.63% ± 2.83% | 91.44% |
| ablation_training | failed | star | baseline-lr1x-bs32 | 33,643 | 82.28% |  |  |
| ablation_training | completed | star | baseline-lr1x-bs32 | 33,643 | 87.15% | 82.66% ± 2.77% | 92.51% |
| ablation_training | completed | star | baseline-lr3x-bs32 | 33,643 | 86.72% | 82.24% ± 3.10% | 93.12% |
| ablation_training | completed | star | baseline-lr0.3x-bs32 | 33,643 | 83.07% | 77.22% ± 2.27% | 88.63% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 87.45% | 81.03% | 82.63% | 77.66% | – | – | – |
| ablation_training | ablation_training | 87.15% | 82.61% | 82.66% | 78.95% | -0.30 | -0.30 | – |
| ablation_training | ablation_training | 86.72% | 83.30% | 82.24% | 78.42% | -0.43 | -0.73 | – |
| ablation_training | ablation_training | 83.07% | 80.01% | 77.22% | 74.40% | -3.65 | -4.38 | – |

Agent decisions:

1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 5 local epochs; data-size weighting; sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 5 local epochs; data-size weighting; sync. Trial 2: TPE, structure fixed: lr x3, batch 32.
1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 5 local epochs; data-size weighting; sync. Trial 3: TPE, structure fixed: lr x0.3, batch 32.
1. finish_workflow chosen by policy_maestro_rules: 3 of 3 configurations trained (maestro_rules).

Model left on every worker: Baseline (worker4), global val 92.63%, test 86.86%, installed.

Errors recorded during the run:

- ablation_training failed: Training was interrupted because the master coordinator restarted before this group completed.

### Seed 42 (run `62bd99f8-821f-4b8a-ba40-f490bb520d68`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 33,643 | 87.12% | 82.91% ± 3.71% | 93.25% |
| ablation_training | completed | star | baseline-lr1x-bs32 | 33,643 | 88.90% | 84.24% ± 3.73% | 96.49% |
| ablation_training | completed | star | baseline-lr0.3x-bs32 | 33,643 | 83.73% | 76.86% ± 4.07% | 93.43% |
| ablation_training | completed | star | baseline-lr3x-bs32 | 33,643 | 85.49% | 81.22% ± 5.33% | 94.11% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 87.12% | 81.03% | 82.91% | 75.72% | – | – | – |
| ablation_training | ablation_training | 88.90% | 82.35% | 84.24% | 76.83% | +1.78 | +1.78 | – |
| ablation_training | ablation_training | 83.73% | 77.58% | 76.86% | 70.28% | -5.16 | -3.39 | – |
| ablation_training | ablation_training | 85.49% | 75.85% | 81.22% | 72.17% | +1.75 | -1.64 | – |

Agent decisions:

1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 5 local epochs; data-size weighting; sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 5 local epochs; data-size weighting; sync. Trial 2: TPE, structure fixed: lr x0.3, batch 32.
1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 5 local epochs; data-size weighting; sync. Trial 3: TPE, structure fixed: lr x3, batch 32.
1. finish_workflow chosen by policy_maestro_rules: 3 of 3 configurations trained (maestro_rules).

Model left on every worker: ablation_training (worker1), global val 95.72%, test 90.77%, installed.
