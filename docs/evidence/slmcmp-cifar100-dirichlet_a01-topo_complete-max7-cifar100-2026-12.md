# Agentic end-to-end supervisor runs: CIFAR100, 3 seeds

Generated 2026-12-16 02:57 UTC by `scripts/paper_campaign.py`.

Each seed is one independent run of the autonomous supervisor on the real
8-Jetson cluster. The on-device SLM (Qwen3.5 4B on the master Jetson) chooses
every improvement step from the allowed tools; fixed rules only start the
baseline, compress a model that met the target and stop the run. Accuracy is
the coordinator's global evaluation of every worker's model on the official
test split (mean over the 8 workers); decisions use the global validation split.

## Goal

| Setting | Value |
|---|---|
| dataset | cifar100 |
| target_accuracy | 0.995 |
| max_experiments | 7 |
| time_budget_minutes | 1080 |
| dataset_split | dirichlet_a01 |
| rounds | 20 |
| local_epochs | 5 |
| measure_each_step | True |
| decision_policy | topo_complete |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 19.38% ± 0.58 |
| Best model test accuracy | 37.86% ± 0.84 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 37.86% ± 0.84 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 20.20% | ablation_training | mesh | 347,524 | 38.06% ± 0.00% | n/a | 0 / 0 / 0 | 2.91 h |
| 17 | completed | 18.99% | ablation_training | mesh | 347,524 | 38.77% ± 0.00% | n/a | 0 / 0 / 0 | 2.75 h |
| 42 | completed | 18.94% | ablation_training | mesh | 347,524 | 36.74% ± 0.00% | n/a | 0 / 0 / 0 | 3.48 h |

### Seed 2026 (run `12cf5e6b-0cd2-41f9-b1e0-9cc2d2641a40`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 347,524 | 19.96% | 20.20% ± 1.39% | 28.89% |
| ablation_training | completed | mesh | baseline-lr1x-bs8 | 347,524 | 37.36% | 38.06% ± 0.00% | 37.35% |
| ablation_training | completed | mesh | baseline-lr3x-bs8 | 347,524 | 31.36% | 31.93% ± 0.00% | 31.74% |
| ablation_training | completed | mesh | baseline-lr0.3x-bs8 | 347,524 | 36.82% | 38.27% ± 0.00% | 37.83% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 19.96% | 17.72% | 20.20% | 18.35% | – | – | – |
| ablation_training | ablation_training | 37.36% | 37.36% | 38.06% | 38.06% | +17.39 | +17.39 | – |
| ablation_training | ablation_training | 31.36% | 31.36% | 31.93% | 31.93% | -6.00 | +11.39 | – |
| ablation_training | ablation_training | 36.82% | 36.82% | 38.27% | 38.27% | +5.46 | +16.86 | – |

Agent decisions:

1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 2: TPE, structure fixed: lr x3, batch 8.
1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 3: TPE, structure fixed: lr x0.3, batch 8.
1. finish_workflow chosen by policy_topo_complete: 3 of 3 configurations trained (topo_complete).

Model left on every worker: ablation_training (worker1), global val 37.36%, test 38.06%, installed.

### Seed 17 (run `9d3a1f52-52b2-41ab-9123-4e1b61a2ecd8`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 347,524 | 19.56% | 18.99% ± 1.37% | 24.37% |
| ablation_training | completed | mesh | baseline-lr1x-bs8 | 347,524 | 39.12% | 38.77% ± 0.00% | 38.95% |
| ablation_training | completed | mesh | baseline-lr0.3x-bs8 | 347,524 | 39.04% | 38.86% ± 0.00% | 38.25% |
| ablation_training | completed | mesh | baseline-lr3x-bs8 | 347,524 | 32.42% | 32.53% ± 0.00% | 33.10% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 19.56% | 16.54% | 18.99% | 16.20% | – | – | – |
| ablation_training | ablation_training | 39.12% | 39.12% | 38.77% | 38.77% | +19.55 | +19.55 | – |
| ablation_training | ablation_training | 39.04% | 39.04% | 38.86% | 38.86% | -0.08 | +19.48 | – |
| ablation_training | ablation_training | 32.42% | 32.42% | 32.53% | 32.53% | -6.62 | +12.86 | – |

Agent decisions:

1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 2: TPE, structure fixed: lr x0.3, batch 8.
1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 3: TPE, structure fixed: lr x3, batch 8.
1. finish_workflow chosen by policy_topo_complete: 3 of 3 configurations trained (topo_complete).

Model left on every worker: ablation_training (worker1), global val 39.12%, test 38.77%, installed.

### Seed 42 (run `eeaed6bc-64ff-4f03-80ae-04602718a2d4`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 347,524 | 18.72% | 18.94% ± 2.41% | 32.18% |
| ablation_training | completed | mesh | baseline-lr1x-bs8 | 347,524 | 37.18% | 36.74% ± 0.00% | 36.61% |
| ablation_training | completed | mesh | baseline-lr3x-bs8 | 347,524 | 29.78% | 30.85% ± 0.00% | 30.51% |
| ablation_training | completed | mesh | baseline-lr0.3x-bs8 | 347,524 | 37.14% | 36.15% ± 0.00% | 37.43% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 18.72% | 15.82% | 18.94% | 16.00% | – | – | – |
| ablation_training | ablation_training | 37.18% | 37.18% | 36.74% | 36.74% | +18.46 | +18.46 | – |
| ablation_training | ablation_training | 29.78% | 29.78% | 30.85% | 30.85% | -7.40 | +11.06 | – |
| ablation_training | ablation_training | 37.14% | 37.14% | 36.15% | 36.15% | +7.36 | +18.42 | – |

Agent decisions:

1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 2: TPE, structure fixed: lr x3, batch 8.
1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 3: TPE, structure fixed: lr x0.3, batch 8.
1. finish_workflow chosen by policy_topo_complete: 3 of 3 configurations trained (topo_complete).

Model left on every worker: ablation_training (worker1), global val 37.18%, test 36.74%, installed.
