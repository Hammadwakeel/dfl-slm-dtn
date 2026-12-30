# Agentic end-to-end supervisor runs: GTSRB, 3 seeds

Generated 2026-12-30 02:59 UTC by `scripts/paper_campaign.py`.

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
| dataset_split | dirichlet_a01 |
| rounds | 15 |
| local_epochs | 5 |
| measure_each_step | True |
| decision_policy | topo_ring |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 47.81% ± 3.13 |
| Best model test accuracy | 49.66% ± 4.27 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 57.28% ± 3.85 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 48.25% | ablation_training | bidirectional_ring | 33,643 | 53.78% ± 5.81% | n/a | 0 / 0 / 0 | 0.45 h |
| 17 | completed | 51.42% | Baseline | directed_ring | 33,643 | 51.42% ± 2.81% | n/a | 0 / 0 / 0 | 0.48 h |
| 42 | completed | 43.78% | Baseline | directed_ring | 33,643 | 43.78% ± 6.13% | n/a | 0 / 0 / 0 | 0.40 h |

### Seed 2026 (run `8f854deb-e83c-49cc-8d0d-240d03dd58ee`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 33,643 | 50.46% | 48.25% ± 7.94% | 55.96% |
| ablation_training | completed | bidirectional_ring | baseline-lr1x-bs32 | 33,643 | 57.40% | 53.78% ± 5.81% | 72.21% |
| ablation_training | completed | bidirectional_ring | baseline-lr0.3x-bs32 | 33,643 | 54.88% | 50.10% ± 6.60% | 71.25% |
| ablation_training | completed | bidirectional_ring | baseline-lr3x-bs32 | 33,643 | 51.21% | 47.86% ± 7.90% | 75.34% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 50.46% | 36.57% | 48.25% | 34.81% | – | – | – |
| ablation_training | ablation_training | 57.40% | 45.70% | 53.78% | 43.20% | +6.93 | +6.93 | – |
| ablation_training | ablation_training | 54.88% | 44.66% | 50.10% | 41.62% | -2.52 | +4.42 | – |
| ablation_training | ablation_training | 51.21% | 33.72% | 47.86% | 30.28% | -3.68 | +0.74 | – |

Agent decisions:

1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 2: TPE, structure fixed: lr x0.3, batch 32.
1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 3: TPE, structure fixed: lr x3, batch 32.
1. finish_workflow chosen by policy_topo_ring: 3 of 3 configurations trained (topo_ring).

Model left on every worker: ablation_training (worker7), global val 66.90%, test 62.26%, installed.

### Seed 17 (run `c3fe7698-f2d2-41bc-a459-a936b8a83d04`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 33,643 | 53.54% | 51.42% ± 2.81% | 67.08% |
| ablation_training | completed | bidirectional_ring | baseline-lr1x-bs32 | 33,643 | 51.73% | 48.58% ± 3.60% | 79.66% |
| ablation_training | completed | bidirectional_ring | baseline-lr0.3x-bs32 | 33,643 | 50.06% | 46.71% ± 3.52% | 76.36% |
| ablation_training | completed | bidirectional_ring | baseline-lr3x-bs32 | 33,643 | 47.85% | 45.16% ± 4.08% | 75.35% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 53.54% | 49.99% | 51.42% | 47.80% | – | – | – |
| ablation_training | ablation_training | 51.73% | 46.80% | 48.58% | 45.42% | -1.80 | -1.80 | – |
| ablation_training | ablation_training | 50.06% | 42.97% | 46.71% | 39.79% | -1.67 | -3.48 | – |
| ablation_training | ablation_training | 47.85% | 41.95% | 45.16% | 39.30% | -2.21 | -5.68 | – |

Agent decisions:

1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 2: TPE, structure fixed: lr x0.3, batch 32.
1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 3: TPE, structure fixed: lr x3, batch 32.
1. finish_workflow chosen by policy_topo_ring: 3 of 3 configurations trained (topo_ring).

Model left on every worker: Baseline (worker5), global val 61.08%, test 56.70%, installed.

### Seed 42 (run `72904fdf-1dc8-45f7-b995-2a9016018b64`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 33,643 | 45.35% | 43.78% ± 6.13% | 65.01% |
| ablation_training | completed | bidirectional_ring | baseline-lr1x-bs32 | 33,643 | 44.93% | 42.72% ± 3.33% | 75.42% |
| ablation_training | completed | bidirectional_ring | baseline-lr3x-bs32 | 33,643 | 44.70% | 41.90% ± 3.21% | 78.32% |
| ablation_training | completed | bidirectional_ring | baseline-lr0.3x-bs32 | 33,643 | 41.85% | 38.40% ± 3.82% | 70.90% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 45.35% | 34.76% | 43.78% | 33.84% | – | – | – |
| ablation_training | ablation_training | 44.93% | 40.40% | 42.72% | 37.17% | -0.41 | -0.41 | – |
| ablation_training | ablation_training | 44.70% | 38.74% | 41.90% | 36.02% | -0.24 | -0.65 | – |
| ablation_training | ablation_training | 41.85% | 36.04% | 38.40% | 33.35% | -2.84 | -3.49 | – |

Agent decisions:

1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 2: TPE, structure fixed: lr x3, batch 32.
1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 3: TPE, structure fixed: lr x0.3, batch 32.
1. finish_workflow chosen by policy_topo_ring: 3 of 3 configurations trained (topo_ring).

Model left on every worker: Baseline (worker6), global val 56.85%, test 52.89%, installed.
