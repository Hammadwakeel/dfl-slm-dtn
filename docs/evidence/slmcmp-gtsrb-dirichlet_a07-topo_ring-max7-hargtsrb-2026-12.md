# Agentic end-to-end supervisor runs: GTSRB, 3 seeds

Generated 2026-12-29 20:41 UTC by `scripts/paper_campaign.py`.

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
| dataset_split | dirichlet_a07 |
| rounds | 15 |
| local_epochs | 5 |
| measure_each_step | True |
| decision_policy | topo_ring |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 85.77% ± 0.02 |
| Best model test accuracy | 87.90% ± 0.54 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 89.87% ± 0.24 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 85.75% | ablation_training | bidirectional_ring | 33,643 | 88.66% ± 0.91% | n/a | 0 / 0 / 0 | 0.41 h |
| 17 | completed | 85.80% | ablation_training | bidirectional_ring | 33,643 | 87.43% ± 1.69% | n/a | 0 / 0 / 0 | 0.36 h |
| 42 | completed | 85.75% | ablation_training | bidirectional_ring | 33,643 | 87.62% ± 1.42% | n/a | 0 / 0 / 0 | 0.35 h |

### Seed 2026 (run `683bc9cd-412b-4142-8daa-286e26d40f8e`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 33,643 | 90.85% | 85.75% ± 2.17% | 93.02% |
| ablation_training | completed | bidirectional_ring | baseline-lr1x-bs32 | 33,643 | 94.08% | 88.66% ± 0.91% | 96.26% |
| ablation_training | completed | bidirectional_ring | baseline-lr0.3x-bs32 | 33,643 | 89.00% | 81.93% ± 0.91% | 92.43% |
| ablation_training | completed | bidirectional_ring | baseline-lr3x-bs32 | 33,643 | 93.01% | 87.15% ± 1.09% | 95.97% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 90.85% | 86.48% | 85.75% | 82.72% | – | – | – |
| ablation_training | ablation_training | 94.08% | 92.04% | 88.66% | 86.99% | +3.23 | +3.23 | – |
| ablation_training | ablation_training | 89.00% | 87.83% | 81.93% | 80.40% | -5.08 | -1.85 | – |
| ablation_training | ablation_training | 93.01% | 91.48% | 87.15% | 85.63% | +4.01 | +2.16 | – |

Agent decisions:

1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 2: TPE, structure fixed: lr x0.3, batch 32.
1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 3: TPE, structure fixed: lr x3, batch 32.
1. finish_workflow chosen by policy_topo_ring: 3 of 3 configurations trained (topo_ring).

Model left on every worker: ablation_training (worker3), global val 95.79%, test 89.83%, installed.

### Seed 17 (run `75076eaa-b2e4-42b8-a980-659d970d884b`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 33,643 | 90.55% | 85.80% ± 3.11% | 93.74% |
| ablation_training | completed | bidirectional_ring | baseline-lr1x-bs32 | 33,643 | 92.92% | 87.43% ± 1.69% | 95.89% |
| ablation_training | completed | bidirectional_ring | baseline-lr3x-bs32 | 33,643 | 92.14% | 86.34% ± 1.86% | 95.09% |
| ablation_training | completed | bidirectional_ring | baseline-lr0.3x-bs32 | 33,643 | 89.19% | 82.98% ± 2.79% | 93.16% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 90.55% | 86.59% | 85.80% | 81.77% | – | – | – |
| ablation_training | ablation_training | 92.92% | 90.33% | 87.43% | 84.73% | +2.37 | +2.37 | – |
| ablation_training | ablation_training | 92.14% | 87.94% | 86.34% | 83.47% | -0.77 | +1.59 | – |
| ablation_training | ablation_training | 89.19% | 85.13% | 82.98% | 78.00% | -2.95 | -1.36 | – |

Agent decisions:

1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 2: TPE, structure fixed: lr x3, batch 32.
1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 3: TPE, structure fixed: lr x0.3, batch 32.
1. finish_workflow chosen by policy_topo_ring: 3 of 3 configurations trained (topo_ring).

Model left on every worker: ablation_training (worker3), global val 95.05%, test 89.59%, installed.

### Seed 42 (run `9e2bf7aa-e7a5-4404-8732-35701534b0d7`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 33,643 | 90.20% | 85.75% ± 1.73% | 93.62% |
| ablation_training | completed | bidirectional_ring | baseline-lr1x-bs32 | 33,643 | 92.37% | 87.62% ± 1.42% | 95.01% |
| ablation_training | completed | bidirectional_ring | baseline-lr3x-bs32 | 33,643 | 91.88% | 86.69% ± 1.94% | 95.83% |
| ablation_training | completed | bidirectional_ring | baseline-lr0.3x-bs32 | 33,643 | 87.96% | 82.09% ± 0.90% | 92.86% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 90.20% | 86.99% | 85.75% | 83.06% | – | – | – |
| ablation_training | ablation_training | 92.37% | 89.88% | 87.62% | 85.42% | +2.16 | +2.16 | – |
| ablation_training | ablation_training | 91.88% | 88.24% | 86.69% | 83.10% | -0.49 | +1.68 | – |
| ablation_training | ablation_training | 87.96% | 86.25% | 82.09% | 80.26% | -3.92 | -2.24 | – |

Agent decisions:

1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 2: TPE, structure fixed: lr x3, batch 32.
1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 3: TPE, structure fixed: lr x0.3, batch 32.
1. finish_workflow chosen by policy_topo_ring: 3 of 3 configurations trained (topo_ring).

Model left on every worker: ablation_training (worker3), global val 95.41%, test 90.18%, installed.
