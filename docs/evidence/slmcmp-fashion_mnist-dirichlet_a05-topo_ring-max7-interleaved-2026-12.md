# Agentic end-to-end supervisor runs: FASHION_MNIST, 3 seeds

Generated 2026-12-08 17:43 UTC by `scripts/paper_campaign.py`.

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
| decision_policy | topo_ring |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 78.53% ± 2.25 |
| Best model test accuracy | 82.66% ± 1.16 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 85.39% ± 0.42 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 80.53% | ablation_training | bidirectional_ring | 28,810 | 82.30% ± 1.67% | n/a | 0 / 0 / 0 | 0.36 h |
| 17 | completed | 79.67% | ablation_training | bidirectional_ring | 28,810 | 84.23% ± 1.19% | n/a | 0 / 0 / 0 | 0.31 h |
| 42 | completed | 75.38% | ablation_training | bidirectional_ring | 28,810 | 81.44% ± 2.41% | n/a | 0 / 0 / 0 | 0.29 h |

### Seed 2026 (run `15e321c7-74ed-49b3-ad54-94cd6a79f40f`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 80.65% | 80.53% ± 2.15% | 86.97% |
| ablation_training | completed | bidirectional_ring | baseline-lr1x-bs32 | 28,810 | 81.03% | 80.73% ± 2.78% | 86.82% |
| ablation_training | completed | bidirectional_ring | baseline-lr1x-bs64 | 28,810 | 82.38% | 82.30% ± 1.67% | 88.66% |
| ablation_training | completed | bidirectional_ring | baseline-lr3x-bs64 | 28,810 | 80.53% | 80.12% ± 2.22% | 86.44% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 80.65% | 77.33% | 80.53% | 77.17% | – | – | – |
| ablation_training | ablation_training | 81.03% | 75.23% | 80.73% | 74.80% | +0.38 | +0.38 | – |
| ablation_training | ablation_training | 82.38% | 80.07% | 82.30% | 80.35% | +1.35 | +1.73 | – |
| ablation_training | ablation_training | 80.53% | 77.58% | 80.12% | 77.87% | -1.85 | -0.12 | – |

Agent decisions:

1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 2: TPE, structure fixed: lr x1, batch 64.
1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 3: TPE, structure fixed: lr x3, batch 64.
1. finish_workflow chosen by policy_topo_ring: 3 of 3 configurations trained (topo_ring).

Model left on every worker: ablation_training (worker6), global val 84.97%, test 85.28%, installed.

### Seed 17 (run `ba1db504-6a58-4c01-ad47-a02bee100fa9`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 80.50% | 79.67% ± 2.83% | 84.16% |
| ablation_training | completed | bidirectional_ring | baseline-lr1x-bs32 | 28,810 | 85.11% | 84.23% ± 1.19% | 86.11% |
| ablation_training | completed | bidirectional_ring | baseline-lr0.3x-bs64 | 28,810 | 84.36% | 83.88% ± 1.36% | 87.32% |
| ablation_training | completed | bidirectional_ring | baseline-lr3x-bs32 | 28,810 | 79.21% | 78.31% ± 3.61% | 81.80% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 80.50% | 77.17% | 79.67% | 75.95% | – | – | – |
| ablation_training | ablation_training | 85.11% | 83.65% | 84.23% | 82.08% | +4.60 | +4.60 | – |
| ablation_training | ablation_training | 84.36% | 81.50% | 83.88% | 81.44% | -0.75 | +3.86 | – |
| ablation_training | ablation_training | 79.21% | 73.37% | 78.31% | 72.85% | -5.15 | -1.29 | – |

Agent decisions:

1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 2: TPE, structure fixed: lr x0.3, batch 64.
1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 3: TPE, structure fixed: lr x3, batch 32.
1. finish_workflow chosen by policy_topo_ring: 3 of 3 configurations trained (topo_ring).

Model left on every worker: ablation_training (worker2), global val 86.75%, test 85.95%, installed.

### Seed 42 (run `c45d5cc8-f26c-4845-acb7-041ec974c530`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 75.75% | 75.38% ± 5.18% | 85.37% |
| ablation_training | completed | bidirectional_ring | baseline-lr1x-bs32 | 28,810 | 78.30% | 77.74% ± 5.30% | 85.89% |
| ablation_training | completed | bidirectional_ring | baseline-lr0.3x-bs32 | 28,810 | 82.00% | 81.44% ± 2.41% | 88.31% |
| ablation_training | completed | bidirectional_ring | baseline-lr0.3x-bs64 | 28,810 | 81.11% | 80.69% ± 2.11% | 88.29% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 75.75% | 66.93% | 75.38% | 66.26% | – | – | – |
| ablation_training | ablation_training | 78.30% | 70.80% | 77.74% | 70.15% | +2.55 | +2.55 | – |
| ablation_training | ablation_training | 82.00% | 78.28% | 81.44% | 77.30% | +3.70 | +6.25 | – |
| ablation_training | ablation_training | 81.11% | 78.50% | 80.69% | 77.96% | -0.89 | +5.36 | – |

Agent decisions:

1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 2: TPE, structure fixed: lr x0.3, batch 32.
1. ablation_training chosen by policy_topo_ring: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing): bidirectional_ring, uniform weights, sync. Trial 3: TPE, structure fixed: lr x0.3, batch 64.
1. finish_workflow chosen by policy_topo_ring: 3 of 3 configurations trained (topo_ring).

Model left on every worker: ablation_training (worker5), global val 85.65%, test 84.94%, installed.
