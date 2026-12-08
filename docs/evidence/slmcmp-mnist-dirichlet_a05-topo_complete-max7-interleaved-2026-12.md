# Agentic end-to-end supervisor runs: MNIST, 3 seeds

Generated 2026-12-07 23:23 UTC by `scripts/paper_campaign.py`.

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
| dataset_split | dirichlet_a05 |
| rounds | 5 |
| local_epochs | 3 |
| measure_each_step | True |
| decision_policy | topo_complete |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 93.82% ± 1.44 |
| Best model test accuracy | 98.64% ± 0.19 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 98.64% ± 0.19 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 95.45% | ablation_training | mesh | 32,794 | 98.91% ± 0.00% | n/a | 0 / 0 / 0 | 0.37 h |
| 17 | completed | 91.96% | ablation_training | mesh | 32,794 | 98.56% ± 0.00% | n/a | 0 / 0 / 0 | 0.33 h |
| 42 | completed | 94.05% | ablation_training | mesh | 32,794 | 98.46% ± 0.00% | n/a | 0 / 0 / 0 | 0.34 h |

### Seed 2026 (run `a9103370-7211-4567-a33a-575ef32f437f`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 94.85% | 95.45% ± 1.27% | 97.59% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 32,794 | 98.33% | 98.76% ± 0.00% | 98.40% |
| ablation_training | completed | mesh | baseline-lr0.3x-bs64 | 32,794 | 97.25% | 97.57% ± 0.00% | 97.41% |
| ablation_training | completed | mesh | baseline-lr3x-bs32 | 32,794 | 98.58% | 98.91% ± 0.00% | 98.59% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 94.85% | 93.30% | 95.45% | 93.84% | – | – | – |
| ablation_training | ablation_training | 98.33% | 98.33% | 98.76% | 98.76% | +3.48 | +3.48 | – |
| ablation_training | ablation_training | 97.25% | 97.25% | 97.57% | 97.57% | -1.08 | +2.40 | – |
| ablation_training | ablation_training | 98.58% | 98.58% | 98.91% | 98.91% | +1.33 | +3.73 | – |

Agent decisions:

1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 2: TPE, structure fixed: lr x0.3, batch 64.
1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 3: TPE, structure fixed: lr x3, batch 32.
1. finish_workflow chosen by policy_topo_complete: 3 of 3 configurations trained (topo_complete).

Model left on every worker: ablation_training (worker1), global val 98.58%, test 98.91%, installed.

### Seed 17 (run `2fec9aec-95c1-43ad-a8fb-005b81873836`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 91.93% | 91.96% ± 3.56% | 96.68% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 32,794 | 98.35% | 98.33% ± 0.00% | 98.26% |
| ablation_training | completed | mesh | baseline-lr3x-bs64 | 32,794 | 98.48% | 98.56% ± 0.00% | 98.63% |
| ablation_training | completed | mesh | baseline-lr0.3x-bs64 | 32,794 | 97.40% | 97.26% ± 0.00% | 97.40% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 91.93% | 87.81% | 91.96% | 87.04% | – | – | – |
| ablation_training | ablation_training | 98.35% | 98.35% | 98.33% | 98.33% | +6.42 | +6.42 | – |
| ablation_training | ablation_training | 98.48% | 98.48% | 98.56% | 98.56% | +0.13 | +6.56 | – |
| ablation_training | ablation_training | 97.40% | 97.40% | 97.26% | 97.26% | -1.08 | +5.47 | – |

Agent decisions:

1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 2: TPE, structure fixed: lr x3, batch 64.
1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 3: TPE, structure fixed: lr x0.3, batch 64.
1. finish_workflow chosen by policy_topo_complete: 3 of 3 configurations trained (topo_complete).

Model left on every worker: ablation_training (worker1), global val 98.48%, test 98.56%, installed.

### Seed 42 (run `7385803c-1f35-49a9-bf62-ad7b6ab2cde9`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 93.81% | 94.05% ± 3.59% | 94.90% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 32,794 | 98.37% | 98.46% ± 0.00% | 98.22% |
| ablation_training | completed | mesh | baseline-lr3x-bs64 | 32,794 | 98.40% | 98.46% ± 0.00% | 98.27% |
| ablation_training | completed | mesh | baseline-lr0.3x-bs64 | 32,794 | 97.18% | 97.39% ± 0.00% | 97.12% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 93.81% | 86.16% | 94.05% | 87.05% | – | – | – |
| ablation_training | ablation_training | 98.37% | 98.37% | 98.46% | 98.46% | +4.56 | +4.56 | – |
| ablation_training | ablation_training | 98.40% | 98.40% | 98.46% | 98.46% | +0.03 | +4.59 | – |
| ablation_training | ablation_training | 97.18% | 97.18% | 97.39% | 97.39% | -1.22 | +3.38 | – |

Agent decisions:

1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 2: TPE, structure fixed: lr x3, batch 64.
1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 3: TPE, structure fixed: lr x0.3, batch 64.
1. finish_workflow chosen by policy_topo_complete: 3 of 3 configurations trained (topo_complete).

Model left on every worker: ablation_training (worker1), global val 98.40%, test 98.46%, installed.
