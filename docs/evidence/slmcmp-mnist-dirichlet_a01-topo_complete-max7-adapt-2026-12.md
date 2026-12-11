# Agentic end-to-end supervisor runs: MNIST, 3 seeds

Generated 2026-12-10 18:57 UTC by `scripts/paper_campaign.py`.

Each seed is one independent run of the autonomous supervisor on the real
8-Jetson cluster. The on-device SLM (Qwen3.5 4B on the master Jetson) chooses
every improvement step from the allowed tools; fixed rules only start the
baseline, compress a model that met the target and stop the run. Accuracy is
the coordinator's global evaluation of every worker's model on the official
test split (mean over the 8 workers); decisions use the global validation split.

## Goal

| Setting | Value |
|---|---|
| dataset | mnist |
| target_accuracy | 0.995 |
| max_experiments | 7 |
| time_budget_minutes | 360 |
| dataset_split | dirichlet_a01 |
| rounds | 5 |
| local_epochs | 3 |
| measure_each_step | True |
| decision_policy | topo_complete |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 54.15% ± 4.87 |
| Best model test accuracy | 85.66% ± 6.41 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 85.66% ± 6.41 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 58.71% | ablation_training | mesh | 32,794 | 94.71% ± 0.00% | n/a | 0 / 0 / 0 | 0.32 h |
| 17 | completed | 47.40% | ablation_training | mesh | 32,794 | 80.87% ± 0.00% | n/a | 0 / 0 / 0 | 0.38 h |
| 42 | completed | 56.34% | ablation_training | mesh | 32,794 | 81.39% ± 0.00% | n/a | 0 / 0 / 0 | 0.49 h |

### Seed 2026 (run `2da9e71a-a674-433c-bb3d-1c74943e4218`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 58.28% | 58.71% ± 8.81% | 76.52% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 32,794 | 92.13% | 92.79% ± 0.00% | 93.41% |
| ablation_training | completed | mesh | baseline-lr1x-bs64 | 32,794 | 92.10% | 93.13% ± 0.00% | 93.84% |
| ablation_training | completed | mesh | baseline-lr3x-bs32 | 32,794 | 94.17% | 94.71% ± 0.00% | 95.24% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 58.28% | 45.29% | 58.71% | 46.15% | – | – | – |
| ablation_training | ablation_training | 92.13% | 92.13% | 92.79% | 92.79% | +33.85 | +33.85 | – |
| ablation_training | ablation_training | 92.10% | 92.10% | 93.13% | 93.13% | -0.03 | +33.82 | – |
| ablation_training | ablation_training | 94.17% | 94.17% | 94.71% | 94.71% | +2.07 | +35.89 | – |

Agent decisions:

1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 2: TPE, structure fixed: lr x1, batch 64.
1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 3: TPE, structure fixed: lr x3, batch 32.
1. finish_workflow chosen by policy_topo_complete: 3 of 3 configurations trained (topo_complete).

Model left on every worker: ablation_training (worker1), global val 94.17%, test 94.71%, installed.

### Seed 17 (run `3c2aa273-6570-4b89-baf2-ba0e55496be4`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 47.38% | 47.40% ± 6.71% | 65.74% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 32,794 | 80.55% | 80.87% ± 0.00% | 81.13% |
| ablation_training | completed | mesh | baseline-lr0.3x-bs64 | 32,794 | 79.78% | 78.97% ± 0.00% | 80.17% |
| ablation_training | completed | mesh | baseline-lr3x-bs32 | 32,794 | 72.83% | 72.86% ± 0.00% | 73.88% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 47.38% | 38.17% | 47.40% | 38.01% | – | – | – |
| ablation_training | ablation_training | 80.55% | 80.55% | 80.87% | 80.87% | +33.17 | +33.17 | – |
| ablation_training | ablation_training | 79.78% | 79.78% | 78.97% | 78.97% | -0.77 | +32.40 | – |
| ablation_training | ablation_training | 72.83% | 72.83% | 72.86% | 72.86% | -6.95 | +25.45 | – |

Agent decisions:

1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 2: TPE, structure fixed: lr x0.3, batch 64.
1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 3: TPE, structure fixed: lr x3, batch 32.
1. finish_workflow chosen by policy_topo_complete: 3 of 3 configurations trained (topo_complete).

Model left on every worker: ablation_training (worker1), global val 80.55%, test 80.87%, installed.

### Seed 42 (run `8cd698bd-fcf6-49c6-9731-2591e4b70e90`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 56.34% | 56.34% ± 6.67% | 78.98% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 32,794 | 81.40% | 81.39% ± 0.00% | 87.90% |
| ablation_training | completed | mesh | baseline-lr3x-bs64 | 32,794 | 81.31% | 81.24% ± 0.00% | 79.02% |
| ablation_training | completed | mesh | baseline-lr0.3x-bs32 | 32,794 | 78.90% | 79.40% ± 0.00% | 86.17% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 56.34% | 39.69% | 56.34% | 39.56% | – | – | – |
| ablation_training | ablation_training | 81.40% | 81.40% | 81.39% | 81.39% | +25.06 | +25.06 | – |
| ablation_training | ablation_training | 81.31% | 81.31% | 81.24% | 81.24% | -0.08 | +24.97 | – |
| ablation_training | ablation_training | 78.90% | 78.90% | 79.40% | 79.40% | -2.42 | +22.56 | – |

Agent decisions:

1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 2: TPE, structure fixed: lr x3, batch 64.
1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 3: TPE, structure fixed: lr x0.3, batch 32.
1. finish_workflow chosen by policy_topo_complete: 3 of 3 configurations trained (topo_complete).

Model left on every worker: ablation_training (worker1), global val 81.40%, test 81.39%, installed.
