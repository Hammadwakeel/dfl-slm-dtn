# Agentic end-to-end supervisor runs: FEMNIST, 3 seeds

Generated 2026-12-14 19:18 UTC by `scripts/paper_campaign.py`.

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
| dataset_split | dirichlet_a07 |
| rounds | 15 |
| local_epochs | 5 |
| measure_each_step | True |
| decision_policy | topo_complete |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 72.68% ± 1.07 |
| Best model test accuracy | 81.84% ± 0.34 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 81.84% ± 0.34 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 71.18% | ablation_training | mesh | 35,518 | 81.36% ± 0.00% | n/a | 0 / 0 / 0 | 0.44 h |
| 17 | completed | 73.25% | ablation_training | mesh | 35,518 | 82.09% ± 0.00% | n/a | 0 / 0 / 0 | 0.41 h |
| 42 | completed | 73.60% | ablation_training | mesh | 35,518 | 82.07% ± 0.00% | n/a | 0 / 0 / 0 | 0.45 h |

### Seed 2026 (run `c24f0c5b-f887-4343-a94e-e3c3011d9a09`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 71.79% | 71.18% ± 1.50% | 77.59% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 35,518 | 81.93% | 81.36% ± 0.00% | 81.31% |
| ablation_training | completed | mesh | baseline-lr0.3x-bs32 | 35,518 | 79.93% | 79.58% ± 0.00% | 79.39% |
| ablation_training | completed | mesh | baseline-lr1x-bs64 | 35,518 | 80.76% | 80.61% ± 0.00% | 80.49% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 71.79% | 69.81% | 71.18% | 69.02% | – | – | – |
| ablation_training | ablation_training | 81.93% | 81.93% | 81.36% | 81.36% | +10.14 | +10.14 | – |
| ablation_training | ablation_training | 79.93% | 79.93% | 79.58% | 79.58% | -2.00 | +8.14 | – |
| ablation_training | ablation_training | 80.76% | 80.76% | 80.61% | 80.61% | +0.83 | +8.97 | – |

Agent decisions:

1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 2: TPE, structure fixed: lr x0.3, batch 32.
1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 3: TPE, structure fixed: lr x1, batch 64.
1. finish_workflow chosen by policy_topo_complete: 3 of 3 configurations trained (topo_complete).

Model left on every worker: ablation_training (worker1), global val 81.93%, test 81.36%, installed.

### Seed 17 (run `01c4a948-a16f-4413-b31a-019bb40c7779`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 73.39% | 73.25% ± 3.21% | 79.28% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 35,518 | 80.63% | 80.94% ± 0.00% | 81.13% |
| ablation_training | completed | mesh | baseline-lr0.3x-bs64 | 35,518 | 79.41% | 79.09% ± 0.00% | 79.14% |
| ablation_training | completed | mesh | baseline-lr3x-bs32 | 35,518 | 81.36% | 82.09% ± 0.00% | 81.71% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 73.39% | 67.84% | 73.25% | 67.21% | – | – | – |
| ablation_training | ablation_training | 80.63% | 80.63% | 80.94% | 80.94% | +7.24 | +7.24 | – |
| ablation_training | ablation_training | 79.41% | 79.41% | 79.09% | 79.09% | -1.22 | +6.02 | – |
| ablation_training | ablation_training | 81.36% | 81.36% | 82.09% | 82.09% | +1.95 | +7.97 | – |

Agent decisions:

1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 2: TPE, structure fixed: lr x0.3, batch 64.
1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 3: TPE, structure fixed: lr x3, batch 32.
1. finish_workflow chosen by policy_topo_complete: 3 of 3 configurations trained (topo_complete).

Model left on every worker: ablation_training (worker1), global val 81.36%, test 82.09%, installed.

### Seed 42 (run `af167389-6e2e-4e9c-ac94-b6e5db4082e9`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 73.92% | 73.60% ± 2.01% | 77.15% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 35,518 | 81.81% | 82.07% ± 0.00% | 81.79% |
| ablation_training | completed | mesh | baseline-lr3x-bs64 | 35,518 | 81.58% | 81.44% ± 0.00% | 81.75% |
| ablation_training | completed | mesh | baseline-lr0.3x-bs32 | 35,518 | 79.50% | 79.01% ± 0.00% | 78.72% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 73.92% | 70.19% | 73.60% | 68.94% | – | – | – |
| ablation_training | ablation_training | 81.81% | 81.81% | 82.07% | 82.07% | +7.90 | +7.90 | – |
| ablation_training | ablation_training | 81.58% | 81.58% | 81.44% | 81.44% | -0.23 | +7.66 | – |
| ablation_training | ablation_training | 79.50% | 79.50% | 79.01% | 79.01% | -2.08 | +5.58 | – |

Agent decisions:

1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 2: TPE, structure fixed: lr x3, batch 64.
1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 3: TPE, structure fixed: lr x0.3, batch 32.
1. finish_workflow chosen by policy_topo_complete: 3 of 3 configurations trained (topo_complete).

Model left on every worker: ablation_training (worker1), global val 81.81%, test 82.07%, installed.
