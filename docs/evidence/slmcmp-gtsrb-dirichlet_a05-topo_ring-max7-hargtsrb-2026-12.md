# Agentic end-to-end supervisor runs: GTSRB, 3 seeds

Generated 2026-12-28 09:48 UTC by `scripts/paper_campaign.py`.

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
| decision_policy | topo_ring |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 82.83% ± 1.17 |
| Best model test accuracy | 84.83% ± 1.05 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 87.12% ± 0.84 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 84.05% | ablation_training | bidirectional_ring | 33,643 | 86.26% ± 0.97% | n/a | 0 / 0 / 0 | 0.39 h |
| 17 | completed | 81.26% | ablation_training | bidirectional_ring | 33,643 | 83.78% ± 2.20% | n/a | 0 / 0 / 0 | 0.40 h |
| 42 | completed | 83.19% | ablation_training | bidirectional_ring | 33,643 | 84.45% ± 1.39% | n/a | 0 / 0 / 0 | 0.38 h |

### Seed 2026 (run `b5103ec0-60b5-4b9f-8849-5120e19f1a6b`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 33,643 | 89.12% | 84.05% ± 2.64% | 92.83% |
| ablation_training | completed | bidirectional_ring | baseline-lr1x-bs32 | 33,643 | 91.76% | 86.26% ± 0.97% | 95.47% |
| ablation_training | completed | bidirectional_ring | baseline-lr3x-bs32 | 33,643 | 88.40% | 83.16% ± 3.35% | 94.01% |
| ablation_training | completed | bidirectional_ring | baseline-lr0.3x-bs32 | 33,643 | 84.41% | 76.28% ± 1.83% | 89.69% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 89.12% | 82.61% | 84.05% | 78.22% | – | – | – |
| ablation_training | ablation_training | 91.76% | 88.91% | 86.26% | 84.27% | +2.64 | +2.64 | – |
| ablation_training | ablation_training | 88.40% | 81.46% | 83.16% | 76.02% | -3.36 | -0.72 | – |
| ablation_training | ablation_training | 84.41% | 82.27% | 76.28% | 74.01% | -3.99 | -4.70 | – |

Agent decisions:

1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 2: TPE, structure fixed: lr x3, batch 32.
1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 3: TPE, structure fixed: lr x0.3, batch 32.
1. finish_workflow chosen by policy_topo_ring: 3 of 3 configurations trained (topo_ring).

Model left on every worker: ablation_training (worker4), global val 93.42%, test 88.05%, installed.

### Seed 17 (run `51f52542-9953-4324-908a-bf63b4750670`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 33,643 | 85.83% | 81.26% ± 2.39% | 89.97% |
| ablation_training | completed | bidirectional_ring | baseline-lr1x-bs32 | 33,643 | 89.14% | 83.78% ± 2.20% | 93.22% |
| ablation_training | completed | bidirectional_ring | baseline-lr3x-bs32 | 33,643 | 86.10% | 81.02% ± 1.52% | 92.61% |
| ablation_training | completed | bidirectional_ring | baseline-lr0.3x-bs32 | 33,643 | 83.45% | 76.58% ± 1.48% | 90.16% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 85.83% | 81.05% | 81.26% | 77.42% | – | – | – |
| ablation_training | ablation_training | 89.14% | 85.59% | 83.78% | 81.46% | +3.32 | +3.32 | – |
| ablation_training | ablation_training | 86.10% | 84.14% | 81.02% | 78.71% | -3.04 | +0.27 | – |
| ablation_training | ablation_training | 83.45% | 81.31% | 76.58% | 74.01% | -2.65 | -2.38 | – |

Agent decisions:

1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 2: TPE, structure fixed: lr x3, batch 32.
1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 3: TPE, structure fixed: lr x0.3, batch 32.
1. finish_workflow chosen by policy_topo_ring: 3 of 3 configurations trained (topo_ring).

Model left on every worker: ablation_training (worker3), global val 93.68%, test 87.29%, installed.

### Seed 42 (run `eda750d8-e4c5-484e-8ad3-e7d9fe4e542d`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 33,643 | 87.37% | 83.19% ± 4.43% | 93.78% |
| ablation_training | completed | bidirectional_ring | baseline-lr1x-bs32 | 33,643 | 89.03% | 84.45% ± 1.39% | 96.40% |
| ablation_training | completed | bidirectional_ring | baseline-lr0.3x-bs32 | 33,643 | 84.51% | 77.48% ± 1.55% | 92.64% |
| ablation_training | completed | bidirectional_ring | baseline-lr3x-bs32 | 33,643 | 86.07% | 81.28% ± 3.01% | 94.74% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 87.37% | 81.10% | 83.19% | 75.96% | – | – | – |
| ablation_training | ablation_training | 89.03% | 87.58% | 84.45% | 82.03% | +1.66 | +1.66 | – |
| ablation_training | ablation_training | 84.51% | 83.04% | 77.48% | 75.27% | -4.52 | -2.85 | – |
| ablation_training | ablation_training | 86.07% | 80.97% | 81.28% | 75.74% | +1.56 | -1.29 | – |

Agent decisions:

1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 2: TPE, structure fixed: lr x0.3, batch 32.
1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 3: TPE, structure fixed: lr x3, batch 32.
1. finish_workflow chosen by policy_topo_ring: 3 of 3 configurations trained (topo_ring).

Model left on every worker: ablation_training (worker6), global val 90.74%, test 86.03%, installed.
