# Agentic end-to-end supervisor runs: UCI_HAR, 3 seeds

Generated 2026-12-29 00:46 UTC by `scripts/paper_campaign.py`.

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
| decision_policy | topo_ring |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 56.01% ± 4.21 |
| Best model test accuracy | 63.80% ± 5.67 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 78.80% ± 6.66 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 58.99% | ablation_training | bidirectional_ring | 28,294 | 68.94% ± 10.83% | n/a | 0 / 0 / 0 | 0.16 h |
| 17 | completed | 50.06% | ablation_training | bidirectional_ring | 28,294 | 55.90% ± 12.67% | n/a | 0 / 0 / 0 | 0.16 h |
| 42 | completed | 58.98% | ablation_training | bidirectional_ring | 28,294 | 66.56% ± 6.47% | n/a | 0 / 0 / 0 | 0.16 h |

### Seed 2026 (run `8bde6d62-e8f3-4950-a80e-db7db23f2741`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,294 | 60.28% | 58.99% ± 18.41% | 78.80% |
| ablation_training | completed | bidirectional_ring | baseline-lr1x-bs32 | 28,294 | 70.97% | 68.94% ± 10.83% | 98.54% |
| ablation_training | completed | bidirectional_ring | baseline-lr3x-bs64 | 28,294 | 67.87% | 64.65% ± 9.37% | 80.84% |
| ablation_training | completed | bidirectional_ring | baseline-lr0.3x-bs32 | 28,294 | 70.14% | 68.68% ± 11.08% | 98.61% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 60.28% | 30.84% | 58.99% | 32.61% | – | – | – |
| ablation_training | ablation_training | 70.97% | 53.26% | 68.94% | 54.12% | +10.70 | +10.70 | – |
| ablation_training | ablation_training | 67.87% | 55.98% | 64.65% | 52.02% | -3.11 | +7.59 | – |
| ablation_training | ablation_training | 70.14% | 49.59% | 68.68% | 49.07% | +2.28 | +9.87 | – |

Agent decisions:

1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 2: TPE, structure fixed: lr x3, batch 64.
1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 3: TPE, structure fixed: lr x0.3, batch 32.
1. finish_workflow chosen by policy_topo_ring: 3 of 3 configurations trained (topo_ring).

Model left on every worker: ablation_training (worker2), global val 91.85%, test 87.78%, installed.

### Seed 17 (run `396fdf82-a407-4a81-858f-07dc634acdb8`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,294 | 52.11% | 50.06% ± 14.03% | 89.49% |
| ablation_training | completed | bidirectional_ring | baseline-lr1x-bs32 | 28,294 | 57.15% | 55.90% ± 12.67% | 87.63% |
| ablation_training | completed | bidirectional_ring | baseline-lr0.3x-bs64 | 28,294 | 56.35% | 53.25% ± 13.80% | 79.70% |
| ablation_training | completed | bidirectional_ring | baseline-lr3x-bs32 | 28,294 | 52.94% | 52.64% ± 13.12% | 85.18% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 52.11% | 34.24% | 50.06% | 33.42% | – | – | – |
| ablation_training | ablation_training | 57.15% | 43.07% | 55.90% | 42.99% | +5.04 | +5.04 | – |
| ablation_training | ablation_training | 56.35% | 39.67% | 53.25% | 37.16% | -0.80 | +4.25 | – |
| ablation_training | ablation_training | 52.94% | 37.23% | 52.64% | 35.53% | -3.41 | +0.83 | – |

Agent decisions:

1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 2: TPE, structure fixed: lr x0.3, batch 64.
1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 3: TPE, structure fixed: lr x3, batch 32.
1. finish_workflow chosen by policy_topo_ring: 3 of 3 configurations trained (topo_ring).

Model left on every worker: ablation_training (worker7), global val 77.58%, test 71.87%, installed.

### Seed 42 (run `469f4590-961a-44a2-a4be-e32b9f4b57c5`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,294 | 60.31% | 58.98% ± 11.77% | 78.57% |
| ablation_training | completed | bidirectional_ring | baseline-lr1x-bs32 | 28,294 | 67.46% | 66.56% ± 6.47% | 85.31% |
| ablation_training | completed | bidirectional_ring | baseline-lr0.3x-bs64 | 28,294 | 57.91% | 57.10% ± 6.02% | 73.45% |
| ablation_training | completed | bidirectional_ring | baseline-lr3x-bs32 | 28,294 | 61.09% | 60.84% ± 9.39% | 71.63% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 60.31% | 33.70% | 58.98% | 32.34% | – | – | – |
| ablation_training | ablation_training | 67.46% | 58.42% | 66.56% | 58.19% | +7.15 | +7.15 | – |
| ablation_training | ablation_training | 57.91% | 48.10% | 57.10% | 47.85% | -9.54 | -2.39 | – |
| ablation_training | ablation_training | 61.09% | 44.97% | 60.84% | 43.54% | +3.18 | +0.78 | – |

Agent decisions:

1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 2: TPE, structure fixed: lr x0.3, batch 64.
1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 3: TPE, structure fixed: lr x3, batch 32.
1. finish_workflow chosen by policy_topo_ring: 3 of 3 configurations trained (topo_ring).

Model left on every worker: ablation_training (worker8), global val 80.43%, test 76.76%, installed.
