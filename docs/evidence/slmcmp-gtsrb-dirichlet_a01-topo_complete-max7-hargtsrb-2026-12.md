# Agentic end-to-end supervisor runs: GTSRB, 3 seeds

Generated 2026-12-29 23:39 UTC by `scripts/paper_campaign.py`.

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
| dataset_split | dirichlet_a01 |
| rounds | 15 |
| local_epochs | 5 |
| measure_each_step | True |
| decision_policy | topo_complete |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 46.36% ± 3.18 |
| Best model test accuracy | 77.86% ± 0.96 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 77.86% ± 0.96 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 50.11% | ablation_training | mesh | 33,643 | 78.69% ± 0.00% | n/a | 0 / 0 / 0 | 0.48 h |
| 17 | completed | 46.64% | ablation_training | mesh | 33,643 | 76.52% ± 0.00% | n/a | 0 / 0 / 0 | 0.49 h |
| 42 | completed | 42.33% | ablation_training | mesh | 33,643 | 78.38% ± 0.00% | n/a | 0 / 0 / 0 | 0.46 h |

### Seed 2026 (run `c8c5f809-f976-46f9-ad6f-01ca44f60280`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 33,643 | 52.29% | 50.11% ± 7.28% | 57.27% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 33,643 | 81.59% | 77.81% ± 0.00% | 79.25% |
| ablation_training | completed | mesh | baseline-lr0.3x-bs32 | 33,643 | 74.96% | 66.68% ± 0.00% | 71.75% |
| ablation_training | completed | mesh | baseline-lr3x-bs32 | 33,643 | 84.34% | 78.69% ± 0.00% | 81.62% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 52.29% | 39.15% | 50.11% | 36.75% | – | – | – |
| ablation_training | ablation_training | 81.59% | 81.59% | 77.81% | 77.81% | +29.30 | +29.30 | – |
| ablation_training | ablation_training | 74.96% | 74.96% | 66.68% | 66.68% | -6.63 | +22.67 | – |
| ablation_training | ablation_training | 84.34% | 84.34% | 78.69% | 78.69% | +9.39 | +32.05 | – |

Agent decisions:

1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 2: TPE, structure fixed: lr x0.3, batch 32.
1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 3: TPE, structure fixed: lr x3, batch 32.
1. finish_workflow chosen by policy_topo_complete: 3 of 3 configurations trained (topo_complete).

Model left on every worker: ablation_training (worker1), global val 84.34%, test 78.69%, installed.

### Seed 17 (run `c2ba4b7e-ab5d-42bf-9dcc-448de244da64`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 33,643 | 49.17% | 46.64% ± 3.28% | 62.69% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 33,643 | 79.57% | 75.38% ± 0.00% | 81.12% |
| ablation_training | completed | mesh | baseline-lr0.3x-bs32 | 33,643 | 72.07% | 68.00% ± 0.00% | 72.41% |
| ablation_training | completed | mesh | baseline-lr3x-bs32 | 33,643 | 80.16% | 76.52% ± 0.00% | 81.66% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 49.17% | 46.16% | 46.64% | 43.27% | – | – | – |
| ablation_training | ablation_training | 79.57% | 79.57% | 75.38% | 75.38% | +30.40 | +30.40 | – |
| ablation_training | ablation_training | 72.07% | 72.07% | 68.00% | 68.00% | -7.50 | +22.91 | – |
| ablation_training | ablation_training | 80.16% | 80.16% | 76.52% | 76.52% | +8.08 | +30.99 | – |

Agent decisions:

1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 2: TPE, structure fixed: lr x0.3, batch 32.
1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 3: TPE, structure fixed: lr x3, batch 32.
1. finish_workflow chosen by policy_topo_complete: 3 of 3 configurations trained (topo_complete).

Model left on every worker: ablation_training (worker1), global val 80.16%, test 76.52%, installed.

### Seed 42 (run `04db2cb4-d697-4769-b7f2-537dd41f7eb2`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 33,643 | 44.21% | 42.33% ± 7.33% | 63.19% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 33,643 | 81.89% | 78.38% ± 0.00% | 83.40% |
| ablation_training | completed | mesh | baseline-lr3x-bs32 | 33,643 | 80.06% | 74.07% ± 0.00% | 79.48% |
| ablation_training | completed | mesh | baseline-lr0.3x-bs32 | 33,643 | 67.00% | 60.85% ± 0.00% | 66.85% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 44.21% | 32.59% | 42.33% | 30.35% | – | – | – |
| ablation_training | ablation_training | 81.89% | 81.89% | 78.38% | 78.38% | +37.68 | +37.68 | – |
| ablation_training | ablation_training | 80.06% | 80.06% | 74.07% | 74.07% | -1.84 | +35.85 | – |
| ablation_training | ablation_training | 67.00% | 67.00% | 60.85% | 60.85% | -13.06 | +22.79 | – |

Agent decisions:

1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 2: TPE, structure fixed: lr x3, batch 32.
1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 3: TPE, structure fixed: lr x0.3, batch 32.
1. finish_workflow chosen by policy_topo_complete: 3 of 3 configurations trained (topo_complete).

Model left on every worker: ablation_training (worker1), global val 81.89%, test 78.38%, installed.
