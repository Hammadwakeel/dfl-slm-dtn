# Agentic end-to-end supervisor runs: GTSRB, 3 seeds

Generated 2026-12-29 17:07 UTC by `scripts/paper_campaign.py`.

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
| decision_policy | topo_complete |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 86.34% ± 0.62 |
| Best model test accuracy | 93.12% ± 0.41 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 93.12% ± 0.41 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 87.09% | ablation_training | mesh | 33,643 | 93.56% ± 0.00% | n/a | 0 / 0 / 0 | 0.39 h |
| 17 | completed | 86.35% | ablation_training | mesh | 33,643 | 92.58% ± 0.00% | n/a | 0 / 0 / 0 | 0.35 h |
| 42 | completed | 85.57% | ablation_training | mesh | 33,643 | 93.23% ± 0.00% | n/a | 0 / 0 / 0 | 0.37 h |

### Seed 2026 (run `e8ece0d8-077a-48f3-8aca-75e06dd1f596`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 33,643 | 91.71% | 87.09% ± 2.11% | 94.55% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 33,643 | 98.55% | 93.56% ± 0.00% | 98.38% |
| ablation_training | completed | mesh | baseline-lr0.3x-bs32 | 33,643 | 94.44% | 87.59% ± 0.00% | 94.83% |
| ablation_training | completed | mesh | baseline-lr3x-bs32 | 33,643 | 98.37% | 92.82% ± 0.00% | 98.45% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 91.71% | 87.58% | 87.09% | 83.60% | – | – | – |
| ablation_training | ablation_training | 98.55% | 98.55% | 93.56% | 93.56% | +6.84 | +6.84 | – |
| ablation_training | ablation_training | 94.44% | 94.44% | 87.59% | 87.59% | -4.11 | +2.73 | – |
| ablation_training | ablation_training | 98.37% | 98.37% | 92.82% | 92.82% | +3.93 | +6.66 | – |

Agent decisions:

1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 2: TPE, structure fixed: lr x0.3, batch 32.
1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 3: TPE, structure fixed: lr x3, batch 32.
1. finish_workflow chosen by policy_topo_complete: 3 of 3 configurations trained (topo_complete).

Model left on every worker: ablation_training (worker1), global val 98.55%, test 93.56%, installed.

### Seed 17 (run `a8e2d666-ec7f-4178-bc01-7dfee9781e77`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 33,643 | 91.00% | 86.35% ± 1.76% | 93.75% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 33,643 | 97.76% | 93.40% ± 0.00% | 97.97% |
| ablation_training | completed | mesh | baseline-lr3x-bs32 | 33,643 | 98.04% | 92.58% ± 0.00% | 97.84% |
| ablation_training | completed | mesh | baseline-lr0.3x-bs32 | 33,643 | 95.79% | 89.38% ± 0.00% | 95.68% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 91.00% | 88.47% | 86.35% | 84.28% | – | – | – |
| ablation_training | ablation_training | 97.76% | 97.76% | 93.40% | 93.40% | +6.76 | +6.76 | – |
| ablation_training | ablation_training | 98.04% | 98.04% | 92.58% | 92.58% | +0.28 | +7.04 | – |
| ablation_training | ablation_training | 95.79% | 95.79% | 89.38% | 89.38% | -2.24 | +4.79 | – |

Agent decisions:

1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 2: TPE, structure fixed: lr x3, batch 32.
1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 3: TPE, structure fixed: lr x0.3, batch 32.
1. finish_workflow chosen by policy_topo_complete: 3 of 3 configurations trained (topo_complete).

Model left on every worker: ablation_training (worker1), global val 98.04%, test 92.58%, installed.

### Seed 42 (run `620b86d5-6a6f-4c54-8427-ba99283e3a59`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 33,643 | 89.95% | 85.57% ± 1.95% | 93.72% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 33,643 | 97.68% | 93.23% ± 0.00% | 97.92% |
| ablation_training | completed | mesh | baseline-lr3x-bs32 | 33,643 | 96.94% | 90.78% ± 0.00% | 97.35% |
| ablation_training | completed | mesh | baseline-lr0.3x-bs32 | 33,643 | 93.98% | 87.72% ± 0.00% | 94.57% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 89.95% | 85.87% | 85.57% | 81.96% | – | – | – |
| ablation_training | ablation_training | 97.68% | 97.68% | 93.23% | 93.23% | +7.73 | +7.73 | – |
| ablation_training | ablation_training | 96.94% | 96.94% | 90.78% | 90.78% | -0.74 | +6.99 | – |
| ablation_training | ablation_training | 93.98% | 93.98% | 87.72% | 87.72% | -2.96 | +4.04 | – |

Agent decisions:

1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 2: TPE, structure fixed: lr x3, batch 32.
1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 3: TPE, structure fixed: lr x0.3, batch 32.
1. finish_workflow chosen by policy_topo_complete: 3 of 3 configurations trained (topo_complete).

Model left on every worker: ablation_training (worker1), global val 97.68%, test 93.23%, installed.
