# Agentic end-to-end supervisor runs: FASHION_MNIST, 3 seeds

Generated 2026-12-10 22:36 UTC by `scripts/paper_campaign.py`.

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
| decision_policy | topo_complete |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 41.85% ± 3.29 |
| Best model test accuracy | 67.28% ± 4.03 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 67.28% ± 4.03 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 38.24% | ablation_training | mesh | 28,810 | 68.53% ± 0.00% | n/a | 0 / 0 / 0 | 0.43 h |
| 17 | completed | 41.13% | ablation_training | mesh | 28,810 | 61.83% ± 0.00% | n/a | 0 / 0 / 0 | 0.39 h |
| 42 | completed | 46.19% | ablation_training | mesh | 28,810 | 71.47% ± 0.00% | n/a | 0 / 0 / 0 | 0.45 h |

### Seed 2026 (run `30675a78-7501-4dff-bcbf-5b13a741a445`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 38.39% | 38.24% ± 13.90% | 66.06% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 28,810 | 57.17% | 57.35% ± 0.00% | 55.68% |
| ablation_training | completed | mesh | baseline-lr1x-bs64 | 28,810 | 42.23% | 43.18% ± 0.00% | 39.42% |
| ablation_training | completed | mesh | baseline-lr0.3x-bs32 | 28,810 | 69.00% | 68.53% ± 0.00% | 69.62% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 38.39% | 21.32% | 38.24% | 21.18% | – | – | – |
| ablation_training | ablation_training | 57.17% | 57.17% | 57.35% | 57.35% | +18.78 | +18.78 | – |
| ablation_training | ablation_training | 42.23% | 42.23% | 43.18% | 43.18% | -14.93 | +3.85 | – |
| ablation_training | ablation_training | 69.00% | 69.00% | 68.53% | 68.53% | +26.77 | +30.61 | – |

Agent decisions:

1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 2: TPE, structure fixed: lr x1, batch 64.
1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 3: TPE, structure fixed: lr x0.3, batch 32.
1. finish_workflow chosen by policy_topo_complete: 3 of 3 configurations trained (topo_complete).

Model left on every worker: ablation_training (worker1), global val 69.00%, test 68.53%, installed.

### Seed 17 (run `994544c3-1a7e-40fc-9902-16803a03a687`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 41.59% | 41.13% ± 8.94% | 69.67% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 28,810 | 61.93% | 61.83% ± 0.00% | 66.10% |
| ablation_training | completed | mesh | baseline-lr1x-bs64 | 28,810 | 50.43% | 49.77% ± 0.00% | 53.71% |
| ablation_training | completed | mesh | baseline-lr3x-bs32 | 28,810 | 53.20% | 52.93% ± 0.00% | 58.39% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 41.59% | 29.78% | 41.13% | 29.25% | – | – | – |
| ablation_training | ablation_training | 61.93% | 61.93% | 61.83% | 61.83% | +20.34 | +20.34 | – |
| ablation_training | ablation_training | 50.43% | 50.43% | 49.77% | 49.77% | -11.50 | +8.84 | – |
| ablation_training | ablation_training | 53.20% | 53.20% | 52.93% | 52.93% | +2.77 | +11.61 | – |

Agent decisions:

1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 2: TPE, structure fixed: lr x1, batch 64.
1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 3: TPE, structure fixed: lr x3, batch 32.
1. finish_workflow chosen by policy_topo_complete: 3 of 3 configurations trained (topo_complete).

Model left on every worker: ablation_training (worker1), global val 61.93%, test 61.83%, installed.

### Seed 42 (run `ef6cec19-4d8a-4820-a89a-e385ce103ae5`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 46.41% | 46.19% ± 6.57% | 47.21% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 28,810 | 68.50% | 67.82% ± 0.00% | 68.80% |
| ablation_training | completed | mesh | baseline-lr0.3x-bs32 | 28,810 | 72.12% | 71.47% ± 0.00% | 72.96% |
| ablation_training | completed | mesh | baseline-lr0.3x-bs64 | 28,810 | 70.68% | 69.96% ± 0.00% | 71.52% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 46.41% | 37.53% | 46.19% | 37.63% | – | – | – |
| ablation_training | ablation_training | 68.50% | 68.50% | 67.82% | 67.82% | +22.09 | +22.09 | – |
| ablation_training | ablation_training | 72.12% | 72.12% | 71.47% | 71.47% | +3.62 | +25.71 | – |
| ablation_training | ablation_training | 70.68% | 70.68% | 69.96% | 69.96% | -1.43 | +24.27 | – |

Agent decisions:

1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 2: TPE, structure fixed: lr x0.3, batch 32.
1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 3: TPE, structure fixed: lr x0.3, batch 64.
1. finish_workflow chosen by policy_topo_complete: 3 of 3 configurations trained (topo_complete).

Model left on every worker: ablation_training (worker1), global val 72.12%, test 71.47%, installed.
