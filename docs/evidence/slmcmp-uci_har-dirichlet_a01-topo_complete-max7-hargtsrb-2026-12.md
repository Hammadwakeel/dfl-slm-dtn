# Agentic end-to-end supervisor runs: UCI_HAR, 3 seeds

Generated 2026-12-28 23:36 UTC by `scripts/paper_campaign.py`.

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
| dataset_split | dirichlet_a01 |
| rounds | 10 |
| local_epochs | 5 |
| measure_each_step | True |
| decision_policy | topo_complete |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 55.78% ± 5.64 |
| Best model test accuracy | 73.20% ± 9.23 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 73.20% ± 9.23 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 59.47% | ablation_training | mesh | 28,294 | 82.73% ± 0.00% | n/a | 0 / 0 / 0 | 0.14 h |
| 17 | completed | 47.80% | ablation_training | mesh | 28,294 | 60.71% ± 0.00% | n/a | 0 / 0 / 0 | 0.16 h |
| 42 | completed | 60.07% | ablation_training | mesh | 28,294 | 76.18% ± 0.00% | n/a | 0 / 0 / 0 | 0.17 h |

### Seed 2026 (run `77b76192-2b59-4366-8562-2f6f0ccef5cb`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,294 | 59.71% | 59.47% ± 18.65% | 77.77% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 28,294 | 86.82% | 82.93% ± 0.00% | 83.58% |
| ablation_training | completed | mesh | baseline-lr3x-bs64 | 28,294 | 83.97% | 81.47% ± 0.00% | 82.08% |
| ablation_training | completed | mesh | baseline-lr0.3x-bs32 | 28,294 | 89.67% | 82.73% ± 0.00% | 82.64% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 59.71% | 30.84% | 59.47% | 32.68% | – | – | – |
| ablation_training | ablation_training | 86.82% | 86.82% | 82.93% | 82.93% | +27.11 | +27.11 | – |
| ablation_training | ablation_training | 83.97% | 83.97% | 81.47% | 81.47% | -2.85 | +24.25 | – |
| ablation_training | ablation_training | 89.67% | 89.67% | 82.73% | 82.73% | +5.71 | +29.96 | – |

Agent decisions:

1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 2: TPE, structure fixed: lr x3, batch 64.
1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 3: TPE, structure fixed: lr x0.3, batch 32.
1. finish_workflow chosen by policy_topo_complete: 3 of 3 configurations trained (topo_complete).

Model left on every worker: ablation_training (worker1), global val 89.67%, test 82.73%, installed.

### Seed 17 (run `33e4371d-f678-43fe-b53e-5af448e38b2e`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,294 | 49.44% | 47.80% ± 15.05% | 78.11% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 28,294 | 62.09% | 60.71% ± 0.00% | 50.31% |
| ablation_training | completed | mesh | baseline-lr0.3x-bs64 | 28,294 | 61.14% | 59.01% ± 0.00% | 52.40% |
| ablation_training | completed | mesh | baseline-lr3x-bs32 | 28,294 | 55.03% | 53.95% ± 0.00% | 46.29% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 49.44% | 34.24% | 47.80% | 33.36% | – | – | – |
| ablation_training | ablation_training | 62.09% | 62.09% | 60.71% | 60.71% | +12.65 | +12.65 | – |
| ablation_training | ablation_training | 61.14% | 61.14% | 59.01% | 59.01% | -0.95 | +11.70 | – |
| ablation_training | ablation_training | 55.03% | 55.03% | 53.95% | 53.95% | -6.11 | +5.59 | – |

Agent decisions:

1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 2: TPE, structure fixed: lr x0.3, batch 64.
1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 3: TPE, structure fixed: lr x3, batch 32.
1. finish_workflow chosen by policy_topo_complete: 3 of 3 configurations trained (topo_complete).

Model left on every worker: ablation_training (worker1), global val 62.09%, test 60.71%, installed.

### Seed 42 (run `ec0cf661-0e58-4568-9667-e121c4b0d326`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,294 | 61.80% | 60.07% ± 9.08% | 86.23% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 28,294 | 81.39% | 76.18% ± 0.00% | 77.07% |
| ablation_training | completed | mesh | baseline-lr0.3x-bs64 | 28,294 | 67.66% | 64.91% ± 0.00% | 63.71% |
| ablation_training | completed | mesh | baseline-lr3x-bs32 | 28,294 | 74.18% | 67.29% ± 0.00% | 63.70% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 61.80% | 45.38% | 60.07% | 43.33% | – | – | – |
| ablation_training | ablation_training | 81.39% | 81.39% | 76.18% | 76.18% | +19.58 | +19.58 | – |
| ablation_training | ablation_training | 67.66% | 67.66% | 64.91% | 64.91% | -13.72 | +5.86 | – |
| ablation_training | ablation_training | 74.18% | 74.18% | 67.29% | 67.29% | +6.52 | +12.38 | – |

Agent decisions:

1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 2: TPE, structure fixed: lr x0.3, batch 64.
1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 3: TPE, structure fixed: lr x3, batch 32.
1. finish_workflow chosen by policy_topo_complete: 3 of 3 configurations trained (topo_complete).

Model left on every worker: ablation_training (worker1), global val 81.39%, test 76.18%, installed.
