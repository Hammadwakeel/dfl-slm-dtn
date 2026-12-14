# Agentic end-to-end supervisor runs: FASHION_MNIST, 3 seeds

Generated 2026-12-14 14:37 UTC by `scripts/paper_campaign.py`.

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
| dataset_split | dirichlet_a07 |
| rounds | 10 |
| local_epochs | 5 |
| measure_each_step | True |
| decision_policy | topo_complete |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 80.83% ± 1.80 |
| Best model test accuracy | 88.70% ± 0.13 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 88.70% ± 0.13 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 80.88% | ablation_training | mesh | 28,810 | 88.88% ± 0.00% | n/a | 0 / 0 / 0 | 0.28 h |
| 17 | completed | 78.61% | ablation_training | mesh | 28,810 | 88.63% ± 0.00% | n/a | 0 / 0 / 0 | 0.34 h |
| 42 | completed | 83.01% | ablation_training | mesh | 28,810 | 88.59% ± 0.00% | n/a | 0 / 0 / 0 | 0.40 h |

### Seed 2026 (run `eb2dd2fb-7e6f-4ed7-9bff-5c6f4140205b`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 81.06% | 80.88% ± 2.96% | 86.30% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 28,810 | 87.92% | 87.47% ± 0.00% | 87.70% |
| ablation_training | completed | mesh | baseline-lr3x-bs64 | 28,810 | 89.30% | 88.88% ± 0.00% | 89.40% |
| ablation_training | completed | mesh | baseline-lr0.3x-bs64 | 28,810 | 87.13% | 86.73% ± 0.00% | 87.51% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 81.06% | 77.45% | 80.88% | 76.68% | – | – | – |
| ablation_training | ablation_training | 87.92% | 87.92% | 87.47% | 87.47% | +6.86 | +6.86 | – |
| ablation_training | ablation_training | 89.30% | 89.30% | 88.88% | 88.88% | +1.38 | +8.24 | – |
| ablation_training | ablation_training | 87.13% | 87.13% | 86.73% | 86.73% | -2.17 | +6.08 | – |

Agent decisions:

1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 2: TPE, structure fixed: lr x3, batch 64.
1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 3: TPE, structure fixed: lr x0.3, batch 64.
1. finish_workflow chosen by policy_topo_complete: 3 of 3 configurations trained (topo_complete).

Model left on every worker: ablation_training (worker1), global val 89.30%, test 88.88%, installed.

### Seed 17 (run `a150e224-b179-49aa-ac42-c8399c287449`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 79.48% | 78.61% ± 5.91% | 82.76% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 28,810 | 89.28% | 88.63% ± 0.00% | 89.39% |
| ablation_training | completed | mesh | baseline-lr0.3x-bs64 | 28,810 | 86.80% | 85.89% ± 0.00% | 86.65% |
| ablation_training | completed | mesh | baseline-lr3x-bs32 | 28,810 | 87.65% | 86.98% ± 0.00% | 88.02% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 79.48% | 69.37% | 78.61% | 68.70% | – | – | – |
| ablation_training | ablation_training | 89.28% | 89.28% | 88.63% | 88.63% | +9.80 | +9.80 | – |
| ablation_training | ablation_training | 86.80% | 86.80% | 85.89% | 85.89% | -2.48 | +7.32 | – |
| ablation_training | ablation_training | 87.65% | 87.65% | 86.98% | 86.98% | +0.85 | +8.17 | – |

Agent decisions:

1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 2: TPE, structure fixed: lr x0.3, batch 64.
1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 3: TPE, structure fixed: lr x3, batch 32.
1. finish_workflow chosen by policy_topo_complete: 3 of 3 configurations trained (topo_complete).

Model left on every worker: ablation_training (worker1), global val 89.28%, test 88.63%, installed.

### Seed 42 (run `56f7d620-c815-4264-98c9-1cfea3cda6c0`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 83.38% | 83.01% ± 1.69% | 86.18% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 28,810 | 87.57% | 86.85% ± 0.00% | 87.94% |
| ablation_training | completed | mesh | baseline-lr0.3x-bs64 | 28,810 | 87.50% | 87.11% ± 0.00% | 87.90% |
| ablation_training | completed | mesh | baseline-lr3x-bs32 | 28,810 | 88.57% | 88.59% ± 0.00% | 89.30% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 83.38% | 80.92% | 83.01% | 80.31% | – | – | – |
| ablation_training | ablation_training | 87.57% | 87.57% | 86.85% | 86.85% | +4.19 | +4.19 | – |
| ablation_training | ablation_training | 87.50% | 87.50% | 87.11% | 87.11% | -0.07 | +4.12 | – |
| ablation_training | ablation_training | 88.57% | 88.57% | 88.59% | 88.59% | +1.07 | +5.19 | – |

Agent decisions:

1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 2: TPE, structure fixed: lr x0.3, batch 64.
1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 3: TPE, structure fixed: lr x3, batch 32.
1. finish_workflow chosen by policy_topo_complete: 3 of 3 configurations trained (topo_complete).

Model left on every worker: ablation_training (worker1), global val 88.57%, test 88.59%, not installed: Could not reach worker6 to check training status: <urlopen error timed out>.
