# Agentic end-to-end supervisor runs: FEMNIST, 3 seeds

Generated 2026-12-10 15:45 UTC by `scripts/paper_campaign.py`.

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
| decision_policy | direct_fixed |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 68.50% ± 1.56 |
| Best model test accuracy | 82.73% ± 0.50 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 82.72% ± 0.52 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 66.99% | ablation_training | mesh | 133,150 | 82.03% ± 0.03% | n/a | 0 / 0 / 0 | 0.22 h |
| 17 | completed | 70.65% | ablation_training | mesh | 133,150 | 82.96% ± 0.01% | n/a | 0 / 0 / 0 | 0.22 h |
| 42 | completed | 67.87% | ablation_training | mesh | 133,150 | 83.20% ± 0.03% | n/a | 0 / 0 / 0 | 0.23 h |

### Seed 2026 (run `2c3574e0-5a1d-4892-a96d-95039d374f8b`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 67.35% | 66.99% ± 3.26% | 75.92% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs64 | 133,150 | 83.27% | 82.03% ± 0.03% | 82.24% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 67.35% | 59.84% | 66.99% | 59.56% | – | – | – |
| ablation_training | ablation_training | 83.27% | 83.21% | 82.03% | 81.99% | +15.92 | +15.92 | – |

Agent decisions:

1. ablation_training chosen by policy_direct_fixed: Fixed configuration (the SLM Agent's most frequent first choice), no feedback.
1. finish_workflow chosen by policy_direct_fixed: 1 of 1 configurations trained (direct_fixed).

Model left on every worker: ablation_training (worker6), global val 83.33%, test 82.01%, installed.

### Seed 17 (run `99ad6f7e-e69e-4e99-9492-7f7e1719f77b`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 70.88% | 70.65% ± 1.38% | 76.31% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs64 | 133,150 | 82.81% | 82.96% ± 0.01% | 82.34% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 70.88% | 68.91% | 70.65% | 68.72% | – | – | – |
| ablation_training | ablation_training | 82.81% | 82.76% | 82.96% | 82.94% | +11.93 | +11.93 | – |

Agent decisions:

1. ablation_training chosen by policy_direct_fixed: Fixed configuration (the SLM Agent's most frequent first choice), no feedback.
1. finish_workflow chosen by policy_direct_fixed: 1 of 1 configurations trained (direct_fixed).

Model left on every worker: ablation_training (worker8), global val 82.85%, test 82.94%, installed.

### Seed 42 (run `be948348-aedd-42bd-b539-bc050d160379`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 68.35% | 67.87% ± 4.60% | 77.46% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs64 | 133,150 | 83.52% | 83.20% ± 0.03% | 82.80% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 68.35% | 56.51% | 67.87% | 56.04% | – | – | – |
| ablation_training | ablation_training | 83.52% | 83.50% | 83.20% | 83.15% | +15.17 | +15.17 | – |

Agent decisions:

1. ablation_training chosen by policy_direct_fixed: Fixed configuration (the SLM Agent's most frequent first choice), no feedback.
1. finish_workflow chosen by policy_direct_fixed: 1 of 1 configurations trained (direct_fixed).

Model left on every worker: ablation_training (worker4), global val 83.55%, test 83.22%, installed.
