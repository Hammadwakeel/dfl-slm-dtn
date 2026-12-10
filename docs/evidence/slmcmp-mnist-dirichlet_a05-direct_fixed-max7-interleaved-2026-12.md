# Agentic end-to-end supervisor runs: MNIST, 3 seeds

Generated 2026-12-10 12:33 UTC by `scripts/paper_campaign.py`.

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
| dataset_split | dirichlet_a05 |
| rounds | 5 |
| local_epochs | 3 |
| measure_each_step | True |
| decision_policy | direct_fixed |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 94.60% ± 1.70 |
| Best model test accuracy | 99.09% ± 0.07 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 99.09% ± 0.07 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 96.70% | ablation_training | mesh | 129,770 | 99.11% ± 0.00% | n/a | 0 / 0 / 0 | 0.18 h |
| 17 | completed | 92.54% | ablation_training | mesh | 129,770 | 99.00% ± 0.00% | n/a | 0 / 0 / 0 | 0.20 h |
| 42 | completed | 94.55% | ablation_training | mesh | 129,770 | 99.16% ± 0.00% | n/a | 0 / 0 / 0 | 0.19 h |

### Seed 2026 (run `948a871a-a7a5-4420-8958-e4e8b273bd13`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 96.02% | 96.70% ± 0.92% | 97.92% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs64 | 129,770 | 98.85% | 99.11% ± 0.00% | 98.80% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 96.02% | 94.55% | 96.70% | 94.75% | – | – | – |
| ablation_training | ablation_training | 98.85% | 98.85% | 99.11% | 99.11% | +2.83 | +2.83 | – |

Agent decisions:

1. ablation_training chosen by policy_direct_fixed: Fixed configuration (the SLM Agent's most frequent first choice), no feedback.
1. finish_workflow chosen by policy_direct_fixed: 1 of 1 configurations trained (direct_fixed).

Model left on every worker: ablation_training (worker1), global val 98.85%, test 99.11%, installed.

### Seed 17 (run `83f75c07-df06-4d57-9903-f6ff52856032`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 92.35% | 92.54% ± 3.33% | 96.95% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs64 | 129,770 | 99.00% | 99.00% ± 0.00% | 98.96% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 92.35% | 85.91% | 92.54% | 86.36% | – | – | – |
| ablation_training | ablation_training | 99.00% | 99.00% | 99.00% | 99.00% | +6.65 | +6.65 | – |

Agent decisions:

1. ablation_training chosen by policy_direct_fixed: Fixed configuration (the SLM Agent's most frequent first choice), no feedback.
1. finish_workflow chosen by policy_direct_fixed: 1 of 1 configurations trained (direct_fixed).

Model left on every worker: ablation_training (worker1), global val 99.02%, test 99.00%, installed.

### Seed 42 (run `a3e5f9b6-a994-4d6f-9a38-f79f9f7fa3f1`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 94.21% | 94.55% ± 3.14% | 95.34% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs64 | 129,770 | 98.90% | 99.16% ± 0.00% | 98.94% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 94.21% | 87.81% | 94.55% | 87.70% | – | – | – |
| ablation_training | ablation_training | 98.90% | 98.88% | 99.16% | 99.16% | +4.69 | +4.69 | – |

Agent decisions:

1. ablation_training chosen by policy_direct_fixed: Fixed configuration (the SLM Agent's most frequent first choice), no feedback.
1. finish_workflow chosen by policy_direct_fixed: 1 of 1 configurations trained (direct_fixed).

Model left on every worker: ablation_training (worker1), global val 98.90%, test 99.17%, installed.
