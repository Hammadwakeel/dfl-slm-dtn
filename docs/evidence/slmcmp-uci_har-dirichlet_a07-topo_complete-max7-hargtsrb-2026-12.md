# Agentic end-to-end supervisor runs: UCI_HAR, 3 seeds

Generated 2026-12-28 16:45 UTC by `scripts/paper_campaign.py`.

Each seed is one independent run of the autonomous supervisor on the real
8-Jetson cluster. The on-device SLM (Qwen3.5 4B on the master Jetson) chooses
every improvement step from the allowed tools; fixed rules only start the
baseline, compress a model that met the target and stop the run. Accuracy is
the coordinator's global evaluation of every worker's model on the official
test split (mean over the 8 workers); decisions use the global validation split.

## Goal

| Setting | Value |
|---|---|
| dataset | uci_har |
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
| Baseline test accuracy | 88.81% ± 1.58 |
| Best model test accuracy | 92.63% ± 0.36 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 92.63% ± 0.36 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 90.19% | ablation_training | mesh | 28,294 | 92.26% ± 0.00% | n/a | 0 / 0 / 0 | 0.15 h |
| 17 | completed | 86.61% | ablation_training | mesh | 28,294 | 93.11% ± 0.00% | n/a | 0 / 0 / 0 | 0.14 h |
| 42 | completed | 89.64% | ablation_training | mesh | 28,294 | 92.50% ± 0.00% | n/a | 0 / 0 / 0 | 0.13 h |

### Seed 2026 (run `d7382d7c-180d-4e21-bf69-bc6c447f45eb`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,294 | 93.87% | 90.19% ± 1.48% | 95.97% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 28,294 | 95.38% | 92.26% ± 0.00% | 95.49% |
| ablation_training | completed | mesh | baseline-lr0.3x-bs64 | 28,294 | 94.84% | 90.02% ± 0.00% | 95.29% |
| ablation_training | completed | mesh | baseline-lr3x-bs32 | 28,294 | 95.11% | 91.86% ± 0.00% | 95.06% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 93.87% | 89.67% | 90.19% | 87.44% | – | – | – |
| ablation_training | ablation_training | 95.38% | 95.38% | 92.26% | 92.26% | +1.51 | +1.51 | – |
| ablation_training | ablation_training | 94.84% | 94.84% | 90.02% | 90.02% | -0.54 | +0.97 | – |
| ablation_training | ablation_training | 95.11% | 95.11% | 91.86% | 91.86% | +0.27 | +1.24 | – |

Agent decisions:

1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 2: TPE, structure fixed: lr x0.3, batch 64.
1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 3: TPE, structure fixed: lr x3, batch 32.
1. finish_workflow chosen by policy_topo_complete: 3 of 3 configurations trained (topo_complete).

Model left on every worker: ablation_training (worker1), global val 95.38%, test 92.26%, installed.

### Seed 17 (run `3315b7aa-770e-4010-b675-a613cafcf6fa`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,294 | 90.73% | 86.61% ± 3.80% | 95.76% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 28,294 | 94.84% | 91.72% ± 0.00% | 95.56% |
| ablation_training | completed | mesh | baseline-lr3x-bs32 | 28,294 | 95.79% | 92.50% ± 0.00% | 96.09% |
| ablation_training | completed | mesh | baseline-lr3x-bs64 | 28,294 | 96.06% | 93.11% ± 0.00% | 95.74% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 90.73% | 84.10% | 86.61% | 81.24% | – | – | – |
| ablation_training | ablation_training | 94.84% | 94.84% | 91.72% | 91.72% | +4.11 | +4.11 | – |
| ablation_training | ablation_training | 95.79% | 95.79% | 92.50% | 92.50% | +0.95 | +5.06 | – |
| ablation_training | ablation_training | 96.06% | 96.06% | 93.11% | 93.11% | +0.27 | +5.33 | – |

Agent decisions:

1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 2: TPE, structure fixed: lr x3, batch 32.
1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 3: TPE, structure fixed: lr x3, batch 64.
1. finish_workflow chosen by policy_topo_complete: 3 of 3 configurations trained (topo_complete).

Model left on every worker: ablation_training (worker1), global val 96.06%, test 93.11%, installed.

### Seed 42 (run `98ebc1dc-5d0b-4002-9e30-16932f5e75bd`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,294 | 93.58% | 89.64% ± 2.16% | 95.96% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 28,294 | 95.65% | 92.50% ± 0.00% | 94.68% |
| ablation_training | completed | mesh | baseline-lr0.3x-bs64 | 28,294 | 93.89% | 90.77% ± 0.00% | 93.26% |
| ablation_training | completed | mesh | baseline-lr3x-bs32 | 28,294 | 95.24% | 92.40% ± 0.00% | 94.75% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 93.58% | 90.22% | 89.64% | 86.33% | – | – | – |
| ablation_training | ablation_training | 95.65% | 95.65% | 92.50% | 92.50% | +2.07 | +2.07 | – |
| ablation_training | ablation_training | 93.89% | 93.89% | 90.77% | 90.77% | -1.77 | +0.31 | – |
| ablation_training | ablation_training | 95.24% | 95.24% | 92.40% | 92.40% | +1.36 | +1.66 | – |

Agent decisions:

1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 2: TPE, structure fixed: lr x0.3, batch 64.
1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 3: TPE, structure fixed: lr x3, batch 32.
1. finish_workflow chosen by policy_topo_complete: 3 of 3 configurations trained (topo_complete).

Model left on every worker: ablation_training (worker1), global val 95.65%, test 92.50%, installed.
