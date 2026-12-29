# Agentic end-to-end supervisor runs: UCI_HAR, 3 seeds

Generated 2026-12-28 17:53 UTC by `scripts/paper_campaign.py`.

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
| dataset_split | dirichlet_a07 |
| rounds | 10 |
| local_epochs | 5 |
| measure_each_step | True |
| decision_policy | topo_ring |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 89.21% ± 1.25 |
| Best model test accuracy | 90.47% ± 1.01 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 91.70% ± 1.41 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 89.99% | ablation_training | bidirectional_ring | 28,294 | 90.65% ± 1.43% | n/a | 0 / 0 / 0 | 0.14 h |
| 17 | completed | 87.45% | ablation_training | bidirectional_ring | 28,294 | 89.15% ± 1.28% | n/a | 0 / 0 / 0 | 0.15 h |
| 42 | completed | 90.19% | ablation_training | bidirectional_ring | 28,294 | 91.61% ± 1.23% | n/a | 0 / 0 / 0 | 0.13 h |

### Seed 2026 (run `8247e52c-a14d-4842-8743-9f7ea1f67959`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,294 | 94.02% | 89.99% ± 2.17% | 95.60% |
| ablation_training | completed | bidirectional_ring | baseline-lr1x-bs32 | 28,294 | 94.87% | 90.65% ± 1.43% | 95.81% |
| ablation_training | completed | bidirectional_ring | baseline-lr0.3x-bs64 | 28,294 | 92.77% | 88.09% ± 2.11% | 95.22% |
| ablation_training | completed | bidirectional_ring | baseline-lr3x-bs32 | 28,294 | 94.85% | 90.82% ± 1.20% | 95.91% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 94.02% | 88.59% | 89.99% | 86.09% | – | – | – |
| ablation_training | ablation_training | 94.87% | 91.98% | 90.65% | 87.78% | +0.85 | +0.85 | – |
| ablation_training | ablation_training | 92.77% | 89.67% | 88.09% | 83.78% | -2.11 | -1.26 | – |
| ablation_training | ablation_training | 94.85% | 91.85% | 90.82% | 88.63% | +2.09 | +0.83 | – |

Agent decisions:

1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 2: TPE, structure fixed: lr x0.3, batch 64.
1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 3: TPE, structure fixed: lr x3, batch 32.
1. finish_workflow chosen by policy_topo_ring: 3 of 3 configurations trained (topo_ring).

Model left on every worker: ablation_training (worker3), global val 96.33%, test 92.43%, installed.

### Seed 17 (run `a69c4d5a-a16d-48a4-9f75-2da71387727f`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,294 | 91.34% | 87.45% ± 3.87% | 96.55% |
| ablation_training | completed | bidirectional_ring | baseline-lr1x-bs32 | 28,294 | 93.67% | 89.15% ± 1.28% | 94.87% |
| ablation_training | completed | bidirectional_ring | baseline-lr3x-bs32 | 28,294 | 88.94% | 83.89% ± 6.32% | 87.86% |
| ablation_training | completed | bidirectional_ring | baseline-lr1x-bs64 | 28,294 | 93.53% | 88.35% ± 1.68% | 96.34% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 91.34% | 83.29% | 87.45% | 81.24% | – | – | – |
| ablation_training | ablation_training | 93.67% | 91.44% | 89.15% | 86.83% | +2.33 | +2.33 | – |
| ablation_training | ablation_training | 88.94% | 76.63% | 83.89% | 72.01% | -4.72 | -2.39 | – |
| ablation_training | ablation_training | 93.53% | 91.98% | 88.35% | 86.43% | +4.59 | +2.19 | – |

Agent decisions:

1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 2: TPE, structure fixed: lr x3, batch 32.
1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 3: TPE, structure fixed: lr x1, batch 64.
1. finish_workflow chosen by policy_topo_ring: 3 of 3 configurations trained (topo_ring).

Model left on every worker: ablation_training (worker1), global val 94.97%, test 89.72%, installed.

### Seed 42 (run `4596f452-01e3-4d75-8f34-e339080a258a`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,294 | 94.00% | 90.19% ± 2.04% | 96.21% |
| ablation_training | completed | bidirectional_ring | baseline-lr1x-bs32 | 28,294 | 95.19% | 91.61% ± 1.23% | 95.97% |
| ablation_training | completed | bidirectional_ring | baseline-lr0.3x-bs64 | 28,294 | 93.87% | 90.21% ± 1.19% | 95.03% |
| ablation_training | completed | bidirectional_ring | baseline-lr3x-bs32 | 28,294 | 93.94% | 90.40% ± 1.50% | 93.74% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 94.00% | 91.58% | 90.19% | 86.90% | – | – | – |
| ablation_training | ablation_training | 95.19% | 94.16% | 91.61% | 90.46% | +1.19 | +1.19 | – |
| ablation_training | ablation_training | 93.87% | 92.26% | 90.21% | 87.55% | -1.32 | -0.14 | – |
| ablation_training | ablation_training | 93.94% | 92.26% | 90.40% | 87.17% | +0.07 | -0.07 | – |

Agent decisions:

1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 2: TPE, structure fixed: lr x0.3, batch 64.
1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 3: TPE, structure fixed: lr x3, batch 32.
1. finish_workflow chosen by policy_topo_ring: 3 of 3 configurations trained (topo_ring).

Model left on every worker: ablation_training (worker5), global val 96.20%, test 92.94%, installed.
