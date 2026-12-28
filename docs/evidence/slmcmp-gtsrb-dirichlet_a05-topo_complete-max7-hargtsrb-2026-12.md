# Agentic end-to-end supervisor runs: GTSRB, 3 seeds

Generated 2026-12-28 06:59 UTC by `scripts/paper_campaign.py`.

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
| decision_policy | topo_complete |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 82.80% ± 1.01 |
| Best model test accuracy | 92.53% ± 1.02 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 92.53% ± 1.02 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 84.08% | ablation_training | mesh | 33,643 | 92.93% ± 0.00% | n/a | 0 / 0 / 0 | 0.41 h |
| 17 | completed | 81.61% | ablation_training | mesh | 33,643 | 91.12% ± 0.00% | n/a | 0 / 0 / 0 | 0.41 h |
| 42 | completed | 82.70% | ablation_training | mesh | 33,643 | 93.53% ± 0.00% | n/a | 0 / 0 / 0 | 0.38 h |

### Seed 2026 (run `a98f73bf-7335-4828-aeb1-0dc4c6e454f5`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 33,643 | 89.14% | 84.08% ± 2.12% | 92.80% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 33,643 | 98.24% | 92.93% ± 0.00% | 98.04% |
| ablation_training | completed | mesh | baseline-lr3x-bs32 | 33,643 | 97.48% | 92.49% ± 0.00% | 97.51% |
| ablation_training | completed | mesh | baseline-lr0.3x-bs32 | 33,643 | 93.75% | 85.26% ± 0.00% | 93.35% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 89.14% | 83.86% | 84.08% | 80.01% | – | – | – |
| ablation_training | ablation_training | 98.24% | 98.24% | 92.93% | 92.93% | +9.10 | +9.10 | – |
| ablation_training | ablation_training | 97.48% | 97.48% | 92.49% | 92.49% | -0.77 | +8.34 | – |
| ablation_training | ablation_training | 93.75% | 93.75% | 85.26% | 85.26% | -3.72 | +4.62 | – |

Agent decisions:

1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 2: TPE, structure fixed: lr x3, batch 32.
1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 3: TPE, structure fixed: lr x0.3, batch 32.
1. finish_workflow chosen by policy_topo_complete: 3 of 3 configurations trained (topo_complete).

Model left on every worker: ablation_training (worker1), global val 98.24%, test 92.93%, installed.

### Seed 17 (run `e575f229-c928-4722-8bdc-4071463e7fa4`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 33,643 | 86.94% | 81.61% ± 2.83% | 91.41% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 33,643 | 96.25% | 90.99% ± 0.00% | 97.08% |
| ablation_training | completed | mesh | baseline-lr3x-bs32 | 33,643 | 96.99% | 91.12% ± 0.00% | 96.98% |
| ablation_training | completed | mesh | baseline-lr0.3x-bs32 | 33,643 | 91.63% | 84.43% ± 0.00% | 92.66% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 86.94% | 81.36% | 81.61% | 77.60% | – | – | – |
| ablation_training | ablation_training | 96.25% | 96.25% | 90.99% | 90.99% | +9.32 | +9.32 | – |
| ablation_training | ablation_training | 96.99% | 96.99% | 91.12% | 91.12% | +0.74 | +10.05 | – |
| ablation_training | ablation_training | 91.63% | 91.63% | 84.43% | 84.43% | -5.36 | +4.70 | – |

Agent decisions:

1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 2: TPE, structure fixed: lr x3, batch 32.
1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 3: TPE, structure fixed: lr x0.3, batch 32.
1. finish_workflow chosen by policy_topo_complete: 3 of 3 configurations trained (topo_complete).

Model left on every worker: ablation_training (worker1), global val 96.99%, test 91.12%, installed.

### Seed 42 (run `2ce359ff-0429-48dc-bb19-c40c5778ca66`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 33,643 | 86.82% | 82.70% ± 3.83% | 93.44% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 33,643 | 97.45% | 92.74% ± 0.00% | 97.67% |
| ablation_training | completed | mesh | baseline-lr0.3x-bs32 | 33,643 | 94.44% | 86.77% ± 0.00% | 94.43% |
| ablation_training | completed | mesh | baseline-lr3x-bs32 | 33,643 | 98.19% | 93.53% ± 0.00% | 98.37% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 86.82% | 81.25% | 82.70% | 76.81% | – | – | – |
| ablation_training | ablation_training | 97.45% | 97.45% | 92.74% | 92.74% | +10.63 | +10.63 | – |
| ablation_training | ablation_training | 94.44% | 94.44% | 86.77% | 86.77% | -3.01 | +7.62 | – |
| ablation_training | ablation_training | 98.19% | 98.19% | 93.53% | 93.53% | +3.75 | +11.37 | – |

Agent decisions:

1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 2: TPE, structure fixed: lr x0.3, batch 32.
1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 3: TPE, structure fixed: lr x3, batch 32.
1. finish_workflow chosen by policy_topo_complete: 3 of 3 configurations trained (topo_complete).

Model left on every worker: ablation_training (worker1), global val 98.19%, test 93.53%, installed.
