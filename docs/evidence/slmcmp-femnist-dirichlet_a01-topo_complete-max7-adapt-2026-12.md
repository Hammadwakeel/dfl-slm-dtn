# Agentic end-to-end supervisor runs: FEMNIST, 3 seeds

Generated 2026-12-11 03:32 UTC by `scripts/paper_campaign.py`.

Each seed is one independent run of the autonomous supervisor on the real
8-Jetson cluster. The on-device SLM (Qwen3.5 4B on the master Jetson) chooses
every improvement step from the allowed tools; fixed rules only start the
baseline, compress a model that met the target and stop the run. Accuracy is
the coordinator's global evaluation of every worker's model on the official
test split (mean over the 8 workers); decisions use the global validation split.

## Goal

| Setting | Value |
|---|---|
| dataset | femnist |
| target_accuracy | 0.995 |
| max_experiments | 7 |
| time_budget_minutes | 720 |
| dataset_split | dirichlet_a01 |
| rounds | 15 |
| local_epochs | 5 |
| measure_each_step | True |
| decision_policy | topo_complete |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 37.77% ± 2.69 |
| Best model test accuracy | 65.53% ± 3.57 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 65.53% ± 3.57 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 40.51% | ablation_training | mesh | 35,518 | 69.09% ± 0.00% | n/a | 0 / 0 / 0 | 0.52 h |
| 17 | completed | 34.12% | ablation_training | mesh | 35,518 | 60.65% ± 0.00% | n/a | 0 / 0 / 0 | 0.54 h |
| 42 | completed | 38.67% | ablation_training | mesh | 35,518 | 66.85% ± 0.00% | n/a | 0 / 0 / 0 | 0.62 h |

### Seed 2026 (run `f7a5f288-1b57-404f-b657-01bb2bdc6773`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 40.75% | 40.51% ± 1.79% | 57.44% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 35,518 | 69.29% | 69.09% ± 0.00% | 70.40% |
| ablation_training | completed | mesh | baseline-lr3x-bs32 | 35,518 | 69.06% | 69.01% ± 0.00% | 70.60% |
| ablation_training | completed | mesh | baseline-lr1x-bs64 | 35,518 | 69.08% | 68.47% ± 0.00% | 69.43% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 40.75% | 38.47% | 40.51% | 38.08% | – | – | – |
| ablation_training | ablation_training | 69.29% | 69.29% | 69.09% | 69.09% | +28.54 | +28.54 | – |
| ablation_training | ablation_training | 69.06% | 69.06% | 69.01% | 69.01% | -0.23 | +28.31 | – |
| ablation_training | ablation_training | 69.08% | 69.08% | 68.47% | 68.47% | +0.02 | +28.33 | – |

Agent decisions:

1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 2: TPE, structure fixed: lr x3, batch 32.
1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 3: TPE, structure fixed: lr x1, batch 64.
1. finish_workflow chosen by policy_topo_complete: 3 of 3 configurations trained (topo_complete).

Model left on every worker: ablation_training (worker1), global val 69.29%, test 69.09%, installed.

### Seed 17 (run `f6393e77-0967-42e8-bec6-da0816b4a045`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 34.29% | 34.12% ± 3.93% | 35.31% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 35,518 | 61.06% | 59.88% ± 0.00% | 60.17% |
| ablation_training | completed | mesh | baseline-lr0.3x-bs64 | 35,518 | 61.38% | 60.65% ± 0.00% | 58.61% |
| ablation_training | completed | mesh | baseline-lr3x-bs64 | 35,518 | 61.03% | 61.08% ± 0.00% | 61.04% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 34.29% | 29.47% | 34.12% | 28.95% | – | – | – |
| ablation_training | ablation_training | 61.06% | 61.06% | 59.88% | 59.88% | +26.77 | +26.77 | – |
| ablation_training | ablation_training | 61.38% | 61.38% | 60.65% | 60.65% | +0.32 | +27.08 | – |
| ablation_training | ablation_training | 61.03% | 61.03% | 61.08% | 61.08% | -0.35 | +26.73 | – |

Agent decisions:

1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 2: TPE, structure fixed: lr x0.3, batch 64.
1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 3: TPE, structure fixed: lr x3, batch 64.
1. finish_workflow chosen by policy_topo_complete: 3 of 3 configurations trained (topo_complete).

Model left on every worker: ablation_training (worker1), global val 61.38%, test 60.65%, installed.

### Seed 42 (run `1ad846e8-0767-4a67-95d6-a2a9be91d184`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 38.61% | 38.67% ± 4.54% | 57.00% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 35,518 | 66.81% | 66.57% ± 0.00% | 63.80% |
| ablation_training | completed | mesh | baseline-lr1x-bs64 | 35,518 | 64.88% | 64.09% ± 0.00% | 61.99% |
| ablation_training | completed | mesh | baseline-lr3x-bs32 | 35,518 | 67.56% | 66.85% ± 0.00% | 64.28% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 38.61% | 31.61% | 38.67% | 32.42% | – | – | – |
| ablation_training | ablation_training | 66.81% | 66.81% | 66.57% | 66.57% | +28.20 | +28.20 | – |
| ablation_training | ablation_training | 64.88% | 64.88% | 64.09% | 64.09% | -1.93 | +26.27 | – |
| ablation_training | ablation_training | 67.56% | 67.56% | 66.85% | 66.85% | +2.68 | +28.95 | – |

Agent decisions:

1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 2: TPE, structure fixed: lr x1, batch 64.
1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 3: TPE, structure fixed: lr x3, batch 32.
1. finish_workflow chosen by policy_topo_complete: 3 of 3 configurations trained (topo_complete).

Model left on every worker: ablation_training (worker1), global val 67.56%, test 66.85%, installed.
