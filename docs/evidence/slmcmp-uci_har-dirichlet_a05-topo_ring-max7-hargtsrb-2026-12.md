# Agentic end-to-end supervisor runs: UCI_HAR, 3 seeds

Generated 2026-12-27 21:02 UTC by `scripts/paper_campaign.py`.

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
| dataset_split | dirichlet_a05 |
| rounds | 10 |
| local_epochs | 5 |
| measure_each_step | True |
| decision_policy | topo_ring |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 87.30% ± 1.31 |
| Best model test accuracy | 88.69% ± 1.62 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 91.88% ± 0.62 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 85.82% | ablation_training | bidirectional_ring | 28,294 | 87.70% ± 3.70% | n/a | 0 / 0 / 0 | 0.15 h |
| 17 | completed | 87.08% | ablation_training | bidirectional_ring | 28,294 | 87.41% ± 5.06% | n/a | 0 / 0 / 0 | 0.14 h |
| 42 | completed | 89.00% | ablation_training | bidirectional_ring | 28,294 | 90.98% ± 1.00% | n/a | 0 / 0 / 0 | 0.12 h |

### Seed 2026 (run `b13ba294-8311-480e-b2f2-85bc4c35dbe5`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,294 | 89.86% | 85.82% ± 6.98% | 93.08% |
| ablation_training | completed | bidirectional_ring | baseline-lr1x-bs32 | 28,294 | 91.51% | 87.70% ± 3.70% | 96.14% |
| ablation_training | completed | bidirectional_ring | baseline-lr3x-bs64 | 28,294 | 89.42% | 84.60% ± 3.71% | 90.95% |
| ablation_training | completed | bidirectional_ring | baseline-lr0.3x-bs32 | 28,294 | 90.56% | 86.55% ± 4.11% | 94.58% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 89.86% | 75.14% | 85.82% | 70.48% | – | – | – |
| ablation_training | ablation_training | 91.51% | 83.97% | 87.70% | 80.73% | +1.65 | +1.65 | – |
| ablation_training | ablation_training | 89.42% | 83.42% | 84.60% | 76.69% | -2.09 | -0.44 | – |
| ablation_training | ablation_training | 90.56% | 81.66% | 86.55% | 78.96% | +1.14 | +0.70 | – |

Agent decisions:

1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 2: TPE, structure fixed: lr x3, batch 64.
1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 3: TPE, structure fixed: lr x0.3, batch 32.
1. finish_workflow chosen by policy_topo_ring: 3 of 3 configurations trained (topo_ring).

Model left on every worker: ablation_training (worker1), global val 95.52%, test 91.01%, installed.

### Seed 17 (run `8f68dd5c-48b6-4425-b0c1-cf2253b27ae8`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,294 | 91.44% | 87.08% ± 4.52% | 94.23% |
| ablation_training | completed | bidirectional_ring | baseline-lr1x-bs32 | 28,294 | 93.51% | 87.41% ± 5.06% | 95.33% |
| ablation_training | completed | bidirectional_ring | baseline-lr0.3x-bs64 | 28,294 | 91.29% | 85.26% ± 5.44% | 95.20% |
| ablation_training | completed | bidirectional_ring | baseline-lr3x-bs32 | 28,294 | 92.26% | 85.49% ± 6.40% | 94.81% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 91.44% | 79.35% | 87.08% | 76.72% | – | – | – |
| ablation_training | ablation_training | 93.51% | 88.45% | 87.41% | 80.22% | +2.07 | +2.07 | – |
| ablation_training | ablation_training | 91.29% | 81.52% | 85.26% | 75.74% | -2.22 | -0.15 | – |
| ablation_training | ablation_training | 92.26% | 85.19% | 85.49% | 76.48% | +0.97 | +0.82 | – |

Agent decisions:

1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 2: TPE, structure fixed: lr x0.3, batch 64.
1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 3: TPE, structure fixed: lr x3, batch 32.
1. finish_workflow chosen by policy_topo_ring: 3 of 3 configurations trained (topo_ring).

Model left on every worker: ablation_training (worker2), global val 96.20%, test 92.26%, installed.

### Seed 42 (run `e0964852-2a2e-4f86-9036-7020f551002d`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,294 | 92.00% | 89.00% ± 2.97% | 95.08% |
| ablation_training | completed | bidirectional_ring | baseline-lr1x-bs32 | 28,294 | 94.21% | 90.98% ± 1.00% | 96.08% |
| ablation_training | completed | bidirectional_ring | baseline-lr3x-bs32 | 28,294 | 92.92% | 89.63% ± 2.40% | 96.41% |
| ablation_training | completed | bidirectional_ring | baseline-lr1x-bs64 | 28,294 | 89.96% | 86.68% ± 6.23% | 95.04% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 92.00% | 83.97% | 89.00% | 82.02% | – | – | – |
| ablation_training | ablation_training | 94.21% | 91.58% | 90.98% | 89.55% | +2.21 | +2.21 | – |
| ablation_training | ablation_training | 92.92% | 87.23% | 89.63% | 84.76% | -1.29 | +0.92 | – |
| ablation_training | ablation_training | 89.96% | 77.17% | 86.68% | 73.36% | -2.96 | -2.04 | – |

Agent decisions:

1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 2: TPE, structure fixed: lr x3, batch 32.
1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 3: TPE, structure fixed: lr x1, batch 64.
1. finish_workflow chosen by policy_topo_ring: 3 of 3 configurations trained (topo_ring).

Model left on every worker: ablation_training (worker1), global val 95.79%, test 92.37%, installed.
