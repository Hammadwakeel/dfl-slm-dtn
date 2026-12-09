# Agentic end-to-end supervisor runs: FEMNIST, 3 seeds

Generated 2026-12-09 09:30 UTC by `scripts/paper_campaign.py`.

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
| dataset_split | dirichlet_a05 |
| rounds | 15 |
| local_epochs | 5 |
| measure_each_step | True |
| decision_policy | topo_complete |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 69.14% ± 1.32 |
| Best model test accuracy | 81.76% ± 0.81 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 81.76% ± 0.81 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 67.38% | ablation_training | mesh | 35,518 | 80.71% ± 0.00% | n/a | 0 / 0 / 0 | 0.43 h |
| 17 | completed | 70.55% | ablation_training | mesh | 35,518 | 81.90% ± 0.00% | n/a | 0 / 0 / 0 | 0.44 h |
| 42 | completed | 69.50% | ablation_training | mesh | 35,518 | 82.67% ± 0.00% | n/a | 0 / 0 / 0 | 0.50 h |

### Seed 2026 (run `a07aa61b-8884-4116-823d-c3e687a995ec`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 67.94% | 67.38% ± 1.97% | 76.12% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 35,518 | 78.58% | 77.89% ± 0.00% | 78.54% |
| ablation_training | completed | mesh | baseline-lr3x-bs32 | 35,518 | 81.15% | 80.71% ± 0.00% | 80.25% |
| ablation_training | completed | mesh | baseline-lr3x-bs64 | 35,518 | 78.28% | 77.30% ± 0.00% | 77.11% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 67.94% | 64.88% | 67.38% | 64.83% | – | – | – |
| ablation_training | ablation_training | 78.58% | 78.58% | 77.89% | 77.89% | +10.64 | +10.64 | – |
| ablation_training | ablation_training | 81.15% | 81.15% | 80.71% | 80.71% | +2.57 | +13.20 | – |
| ablation_training | ablation_training | 78.28% | 78.28% | 77.30% | 77.30% | -2.87 | +10.34 | – |

Agent decisions:

1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 2: TPE, structure fixed: lr x3, batch 32.
1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 3: TPE, structure fixed: lr x3, batch 64.
1. finish_workflow chosen by policy_topo_complete: 3 of 3 configurations trained (topo_complete).

Model left on every worker: ablation_training (worker1), global val 81.15%, test 80.71%, installed.

### Seed 17 (run `aa012e3b-5384-4dd1-9449-8b0914223a0a`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 70.91% | 70.55% ± 1.59% | 76.46% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 35,518 | 81.31% | 80.84% ± 0.00% | 80.62% |
| ablation_training | completed | mesh | baseline-lr0.3x-bs64 | 35,518 | 78.55% | 78.84% ± 0.00% | 78.22% |
| ablation_training | completed | mesh | baseline-lr3x-bs32 | 35,518 | 81.38% | 81.90% ± 0.00% | 81.11% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 70.91% | 68.28% | 70.55% | 67.69% | – | – | – |
| ablation_training | ablation_training | 81.31% | 81.31% | 80.84% | 80.84% | +10.40 | +10.40 | – |
| ablation_training | ablation_training | 78.55% | 78.55% | 78.84% | 78.84% | -2.77 | +7.63 | – |
| ablation_training | ablation_training | 81.38% | 81.38% | 81.90% | 81.90% | +2.83 | +10.47 | – |

Agent decisions:

1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 2: TPE, structure fixed: lr x0.3, batch 64.
1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 3: TPE, structure fixed: lr x3, batch 32.
1. finish_workflow chosen by policy_topo_complete: 3 of 3 configurations trained (topo_complete).

Model left on every worker: ablation_training (worker1), global val 81.38%, test 81.90%, installed.

### Seed 42 (run `f4f3546b-dd1d-414c-91ec-6e3a48040efb`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 69.87% | 69.50% ± 4.25% | 78.79% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 35,518 | 81.03% | 81.04% ± 0.00% | 80.24% |
| ablation_training | completed | mesh | baseline-lr0.3x-bs64 | 35,518 | 79.23% | 78.92% ± 0.00% | 78.12% |
| ablation_training | completed | mesh | baseline-lr3x-bs32 | 35,518 | 82.36% | 82.67% ± 0.00% | 82.27% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 69.87% | 59.13% | 69.50% | 59.66% | – | – | – |
| ablation_training | ablation_training | 81.03% | 81.03% | 81.04% | 81.04% | +11.16 | +11.16 | – |
| ablation_training | ablation_training | 79.23% | 79.23% | 78.92% | 78.92% | -1.80 | +9.36 | – |
| ablation_training | ablation_training | 82.36% | 82.36% | 82.67% | 82.67% | +3.13 | +12.50 | – |

Agent decisions:

1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 2: TPE, structure fixed: lr x0.3, batch 64.
1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 3: TPE, structure fixed: lr x3, batch 32.
1. finish_workflow chosen by policy_topo_complete: 3 of 3 configurations trained (topo_complete).

Model left on every worker: ablation_training (worker1), global val 82.36%, test 82.67%, installed.
