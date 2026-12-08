# Agentic end-to-end supervisor runs: FASHION_MNIST, 2 seeds

Generated 2026-12-08 05:53 UTC by `scripts/paper_campaign.py`.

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
| dataset_split | dirichlet_a05 |
| rounds | 10 |
| local_epochs | 5 |
| measure_each_step | True |
| decision_policy | maestro_rules |
| link_bandwidth_mbps | 38.13 |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 78.41% ± 2.14 |
| Best model test accuracy | 81.88% ± 0.56 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 84.89% ± 0.14 |
| Target met (seeds) | 0 / 2 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 42 | completed | 76.27% | ablation_training | star | 28,810 | 81.32% ± 3.85% | n/a | 0 / 0 / 0 | 0.32 h |
| 17 | completed | 80.54% | ablation_training | star | 28,810 | 82.44% ± 1.54% | n/a | 0 / 0 / 0 | 0.27 h |

### Seed 42 (run `fe416333-4c1d-4b07-94aa-8f0d590bbb94`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 76.65% | 76.27% ± 4.49% | 86.68% |
| ablation_training | completed | star | baseline-lr1x-bs32 | 28,810 | 79.20% | 78.60% ± 4.78% | 88.03% |
| ablation_training | completed | star | baseline-lr0.3x-bs32 | 28,810 | 81.92% | 81.32% ± 3.85% | 89.09% |
| ablation_training | completed | star | baseline-lr0.3x-bs64 | 28,810 | 81.19% | 80.58% ± 4.57% | 89.90% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 76.65% | 68.82% | 76.27% | 68.10% | – | – | – |
| ablation_training | ablation_training | 79.20% | 67.92% | 78.60% | 66.81% | +2.55 | +2.55 | – |
| ablation_training | ablation_training | 81.92% | 73.43% | 81.32% | 72.47% | +2.72 | +5.27 | – |
| ablation_training | ablation_training | 81.19% | 69.48% | 80.58% | 69.04% | -0.73 | +4.55 | – |

Agent decisions:

1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 5 local epochs; data-size weighting; sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 5 local epochs; data-size weighting; sync. Trial 2: TPE, structure fixed: lr x0.3, batch 32.
1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 5 local epochs; data-size weighting; sync. Trial 3: TPE, structure fixed: lr x0.3, batch 64.
1. finish_workflow chosen by policy_maestro_rules: 3 of 3 configurations trained (maestro_rules).

Model left on every worker: ablation_training (worker2), global val 85.05%, test 85.03%, installed.

### Seed 17 (run `54f8c504-9147-4c98-a615-e977438d77af`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 81.33% | 80.54% ± 1.94% | 84.40% |
| ablation_training | completed | star | baseline-lr1x-bs32 | 28,810 | 83.08% | 82.44% ± 1.54% | 88.37% |
| ablation_training | completed | star | baseline-lr0.3x-bs64 | 28,810 | 81.53% | 81.28% ± 2.25% | 86.64% |
| ablation_training | completed | star | baseline-lr3x-bs32 | 28,810 | 76.26% | 75.60% ± 3.99% | 81.70% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 81.33% | 78.25% | 80.54% | 77.03% | – | – | – |
| ablation_training | ablation_training | 83.08% | 80.30% | 82.44% | 80.03% | +1.75 | +1.75 | – |
| ablation_training | ablation_training | 81.53% | 77.82% | 81.28% | 77.46% | -1.55 | +0.20 | – |
| ablation_training | ablation_training | 76.26% | 69.53% | 75.60% | 68.73% | -5.27 | -5.07 | – |

Agent decisions:

1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 5 local epochs; data-size weighting; sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 5 local epochs; data-size weighting; sync. Trial 2: TPE, structure fixed: lr x0.3, batch 64.
1. ablation_training chosen by policy_maestro_rules: FL-MAESTRO RuleBasedJoint: mean link bandwidth 38.1 Mbps -> star (star here); battery 1.0 -> 5 local epochs; data-size weighting; sync. Trial 3: TPE, structure fixed: lr x3, batch 32.
1. finish_workflow chosen by policy_maestro_rules: 3 of 3 configurations trained (maestro_rules).

Model left on every worker: ablation_training (worker1), global val 85.40%, test 84.74%, installed.
