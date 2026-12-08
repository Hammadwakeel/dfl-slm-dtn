# Agentic end-to-end supervisor runs: FASHION_MNIST, 3 seeds

Generated 2026-12-08 18:05 UTC by `scripts/paper_campaign.py`.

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
| decision_policy | topo_complete |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 77.93% ± 1.87 |
| Best model test accuracy | 88.32% ± 0.25 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 88.32% ± 0.25 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 77.99% | ablation_training | mesh | 28,810 | 88.53% ± 0.00% | n/a | 0 / 0 / 0 | 0.35 h |
| 17 | completed | 80.19% | ablation_training | mesh | 28,810 | 88.46% ± 0.00% | n/a | 0 / 0 / 0 | 0.28 h |
| 42 | completed | 75.61% | ablation_training | mesh | 28,810 | 87.96% ± 0.00% | n/a | 0 / 0 / 0 | 0.34 h |

### Seed 2026 (run `c25651f9-fc93-4a04-ab5f-7ad1cf67fdf8`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 78.36% | 77.99% ± 2.38% | 87.45% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 28,810 | 88.78% | 88.53% ± 0.00% | 88.69% |
| ablation_training | completed | mesh | baseline-lr1x-bs64 | 28,810 | 88.22% | 88.01% ± 0.00% | 88.43% |
| ablation_training | completed | mesh | baseline-lr0.3x-bs32 | 28,810 | 87.78% | 87.45% ± 0.00% | 87.92% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 78.36% | 74.30% | 77.99% | 73.54% | – | – | – |
| ablation_training | ablation_training | 88.78% | 88.78% | 88.53% | 88.53% | +10.43 | +10.43 | – |
| ablation_training | ablation_training | 88.22% | 88.22% | 88.01% | 88.01% | -0.57 | +9.86 | – |
| ablation_training | ablation_training | 87.78% | 87.78% | 87.45% | 87.45% | -0.43 | +9.43 | – |

Agent decisions:

1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 2: TPE, structure fixed: lr x1, batch 64.
1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 3: TPE, structure fixed: lr x0.3, batch 32.
1. finish_workflow chosen by policy_topo_complete: 3 of 3 configurations trained (topo_complete).

Model left on every worker: ablation_training (worker1), global val 88.78%, test 88.53%, installed.

### Seed 17 (run `c9398b95-e64b-4181-9ea9-10ca4e2bdff3`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 80.96% | 80.19% ± 2.42% | 82.97% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 28,810 | 89.50% | 88.46% ± 0.00% | 89.40% |
| ablation_training | completed | mesh | baseline-lr0.3x-bs64 | 28,810 | 87.15% | 86.22% ± 0.00% | 86.80% |
| ablation_training | completed | mesh | baseline-lr3x-bs32 | 28,810 | 89.18% | 88.12% ± 0.00% | 88.88% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 80.96% | 77.08% | 80.19% | 75.55% | – | – | – |
| ablation_training | ablation_training | 89.50% | 89.50% | 88.46% | 88.46% | +8.54 | +8.54 | – |
| ablation_training | ablation_training | 87.15% | 87.15% | 86.22% | 86.22% | -2.35 | +6.19 | – |
| ablation_training | ablation_training | 89.18% | 89.18% | 88.12% | 88.12% | +2.03 | +8.22 | – |

Agent decisions:

1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 2: TPE, structure fixed: lr x0.3, batch 64.
1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 3: TPE, structure fixed: lr x3, batch 32.
1. finish_workflow chosen by policy_topo_complete: 3 of 3 configurations trained (topo_complete).

Model left on every worker: ablation_training (worker1), global val 89.50%, test 88.46%, installed.

### Seed 42 (run `469e9628-4d4d-40f4-811b-357d8068d09f`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 75.74% | 75.61% ± 5.13% | 86.15% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 28,810 | 87.68% | 87.96% ± 0.00% | 88.37% |
| ablation_training | completed | mesh | baseline-lr0.3x-bs32 | 28,810 | 85.17% | 84.85% ± 0.00% | 86.06% |
| ablation_training | completed | mesh | baseline-lr1x-bs64 | 28,810 | 85.52% | 84.93% ± 0.00% | 85.79% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 75.74% | 68.03% | 75.61% | 67.62% | – | – | – |
| ablation_training | ablation_training | 87.68% | 87.68% | 87.96% | 87.96% | +11.94 | +11.94 | – |
| ablation_training | ablation_training | 85.17% | 85.17% | 84.85% | 84.85% | -2.52 | +9.43 | – |
| ablation_training | ablation_training | 85.52% | 85.52% | 84.93% | 84.93% | +0.35 | +9.78 | – |

Agent decisions:

1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 2: TPE, structure fixed: lr x0.3, batch 32.
1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 3: TPE, structure fixed: lr x1, batch 64.
1. finish_workflow chosen by policy_topo_complete: 3 of 3 configurations trained (topo_complete).

Model left on every worker: ablation_training (worker1), global val 87.68%, test 87.96%, installed.
