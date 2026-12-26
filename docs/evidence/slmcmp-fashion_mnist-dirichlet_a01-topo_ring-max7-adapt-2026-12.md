# Agentic end-to-end supervisor runs: FASHION_MNIST, 3 seeds

Generated 2026-12-25 22:31 UTC by `scripts/paper_campaign.py`.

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
| dataset_split | dirichlet_a01 |
| rounds | 10 |
| local_epochs | 5 |
| measure_each_step | True |
| decision_policy | topo_ring |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 41.70% ± 6.23 |
| Best model test accuracy | 47.23% ± 4.36 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 65.78% ± 1.32 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 33.56% | ablation_training | bidirectional_ring | 28,810 | 43.09% ± 10.50% | n/a | 0 / 0 / 0 | 0.44 h |
| 17 | completed | 42.87% | ablation_training | bidirectional_ring | 28,810 | 45.35% ± 9.92% | n/a | 0 / 0 / 0 | 0.43 h |
| 42 | completed | 48.68% | ablation_training | bidirectional_ring | 28,810 | 53.26% ± 10.73% | n/a | 0 / 0 / 0 | 0.40 h |

### Seed 2026 (run `78b364bc-9ab8-4b92-9f98-a6d5d9dcd7d7`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 33.57% | 33.56% ± 11.92% | 53.59% |
| ablation_training | completed | bidirectional_ring | baseline-lr1x-bs32 | 28,810 | 34.50% | 34.26% ± 16.57% | 56.34% |
| ablation_training | completed | bidirectional_ring | baseline-lr1x-bs64 | 28,810 | 27.07% | 27.17% ± 14.19% | 46.00% |
| ablation_training | completed | bidirectional_ring | baseline-lr0.3x-bs32 | 28,810 | 43.52% | 43.09% ± 10.50% | 77.48% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 33.57% | 20.03% | 33.56% | 20.74% | – | – | – |
| ablation_training | ablation_training | 34.50% | 11.50% | 34.26% | 11.29% | +0.93 | +0.93 | – |
| ablation_training | ablation_training | 27.07% | 10.02% | 27.17% | 10.03% | -7.43 | -6.50 | – |
| ablation_training | ablation_training | 43.52% | 31.23% | 43.09% | 30.32% | +16.45 | +9.95 | – |

Agent decisions:

1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 2: TPE, structure fixed: lr x1, batch 64.
1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 3: TPE, structure fixed: lr x0.3, batch 32.
1. finish_workflow chosen by policy_topo_ring: 3 of 3 configurations trained (topo_ring).

Model left on every worker: ablation_training (worker3), global val 65.17%, test 64.39%, installed.

### Seed 17 (run `1b5e3e6d-f4b6-4b70-9098-379fe0f18f2c`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 43.43% | 42.87% ± 7.80% | 73.36% |
| ablation_training | completed | bidirectional_ring | baseline-lr1x-bs32 | 28,810 | 43.63% | 43.39% ± 9.07% | 68.68% |
| ablation_training | completed | bidirectional_ring | baseline-lr1x-bs64 | 28,810 | 45.80% | 45.35% ± 9.92% | 74.90% |
| ablation_training | completed | bidirectional_ring | baseline-lr3x-bs64 | 28,810 | 35.75% | 35.78% ± 4.73% | 58.56% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 43.43% | 34.48% | 42.87% | 34.37% | – | – | – |
| ablation_training | ablation_training | 43.63% | 30.58% | 43.39% | 30.54% | +0.20 | +0.20 | – |
| ablation_training | ablation_training | 45.80% | 33.60% | 45.35% | 33.42% | +2.17 | +2.37 | – |
| ablation_training | ablation_training | 35.75% | 28.98% | 35.78% | 28.75% | -10.05 | -7.68 | – |

Agent decisions:

1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 2: TPE, structure fixed: lr x1, batch 64.
1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 3: TPE, structure fixed: lr x3, batch 64.
1. finish_workflow chosen by policy_topo_ring: 3 of 3 configurations trained (topo_ring).

Model left on every worker: ablation_training (worker7), global val 66.30%, test 65.38%, installed.

Errors recorded during the run:

- initial_model failed: Could not reach worker8 to check training status: <urlopen error timed out>

### Seed 42 (run `7296ffe2-a911-4edd-8296-c115a1d5ade1`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 48.95% | 48.68% ± 8.27% | 55.29% |
| ablation_training | completed | bidirectional_ring | baseline-lr1x-bs32 | 28,810 | 46.86% | 46.22% ± 8.38% | 70.44% |
| ablation_training | completed | bidirectional_ring | baseline-lr0.3x-bs32 | 28,810 | 51.64% | 51.35% ± 8.04% | 78.52% |
| ablation_training | completed | bidirectional_ring | baseline-lr0.3x-bs64 | 28,810 | 53.85% | 53.26% ± 10.73% | 80.85% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 48.95% | 36.35% | 48.68% | 36.25% | – | – | – |
| ablation_training | ablation_training | 46.86% | 33.63% | 46.22% | 32.32% | -2.09 | -2.09 | – |
| ablation_training | ablation_training | 51.64% | 40.12% | 51.35% | 40.59% | +4.78 | +2.69 | – |
| ablation_training | ablation_training | 53.85% | 38.55% | 53.26% | 38.59% | +2.21 | +4.90 | – |

Agent decisions:

1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 2: TPE, structure fixed: lr x0.3, batch 32.
1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 3: TPE, structure fixed: lr x0.3, batch 64.
1. finish_workflow chosen by policy_topo_ring: 3 of 3 configurations trained (topo_ring).

Model left on every worker: ablation_training (worker1), global val 68.02%, test 67.56%, installed.
