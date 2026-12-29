# Agentic end-to-end supervisor runs: UCI_HAR, 3 seeds

Generated 2026-12-27 19:55 UTC by `scripts/paper_campaign.py`.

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
| dataset_split | dirichlet_a05 |
| rounds | 10 |
| local_epochs | 5 |
| measure_each_step | True |
| decision_policy | topo_complete |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 86.82% ± 1.37 |
| Best model test accuracy | 90.04% ± 0.75 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 90.04% ± 0.75 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 86.29% | ablation_training | mesh | 28,294 | 88.97% ± 0.00% | n/a | 0 / 0 / 0 | 0.15 h |
| 17 | completed | 85.47% | ablation_training | mesh | 28,294 | 90.60% ± 0.00% | n/a | 0 / 0 / 0 | 0.54 h |
| 42 | completed | 88.71% | ablation_training | mesh | 28,294 | 90.53% ± 0.00% | n/a | 0 / 0 / 0 | 0.14 h |

### Seed 2026 (run `6cbfd177-7d26-4404-b10e-1f02448a3bf3`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,294 | 89.55% | 86.29% ± 7.48% | 92.75% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 28,294 | 94.02% | 88.97% ± 0.00% | 94.68% |
| ablation_training | completed | mesh | baseline-lr3x-bs64 | 28,294 | 91.03% | 87.65% ± 0.00% | 90.42% |
| ablation_training | completed | mesh | baseline-lr0.3x-bs32 | 28,294 | 93.07% | 88.43% ± 0.00% | 93.41% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 89.55% | 70.24% | 86.29% | 69.90% | – | – | – |
| ablation_training | ablation_training | 94.02% | 94.02% | 88.97% | 88.97% | +4.47 | +4.47 | – |
| ablation_training | ablation_training | 91.03% | 91.03% | 87.65% | 87.65% | -2.99 | +1.48 | – |
| ablation_training | ablation_training | 93.07% | 93.07% | 88.43% | 88.43% | +2.04 | +3.52 | – |

Agent decisions:

1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 2: TPE, structure fixed: lr x3, batch 64.
1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 3: TPE, structure fixed: lr x0.3, batch 32.
1. finish_workflow chosen by policy_topo_complete: 3 of 3 configurations trained (topo_complete).

Model left on every worker: ablation_training (worker1), global val 94.02%, test 88.97%, installed.

### Seed 17 (run `01a92cd1-eba1-4eae-88bc-d188e6daabd6`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,294 | 90.01% | 85.47% ± 3.87% | 93.67% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 28,294 | 95.52% | 90.60% ± 0.00% | 95.51% |
| ablation_training | completed | mesh | baseline-lr0.3x-bs64 | 28,294 | 94.70% | 90.43% ± 0.00% | 94.35% |
| ablation_training | completed | mesh | baseline-lr3x-bs32 | 28,294 | 95.52% | 88.70% ± 0.00% | 94.62% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 90.01% | 79.76% | 85.47% | 76.99% | – | – | – |
| ablation_training | ablation_training | 95.52% | 95.52% | 90.60% | 90.60% | +5.50 | +5.50 | – |
| ablation_training | ablation_training | 94.70% | 94.70% | 90.43% | 90.43% | -0.82 | +4.69 | – |
| ablation_training | ablation_training | 95.52% | 95.52% | 88.70% | 88.70% | +0.82 | +5.50 | – |

Agent decisions:

1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 2: TPE, structure fixed: lr x0.3, batch 64.
1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 3: TPE, structure fixed: lr x3, batch 32.
1. finish_workflow chosen by policy_topo_complete: 3 of 3 configurations trained (topo_complete).

Model left on every worker: ablation_training (worker1), global val 95.52%, test 90.60%, installed.

### Seed 42 (run `708dd9be-48c0-43c0-af0c-f8d05f27126d`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,294 | 92.34% | 88.71% ± 3.11% | 96.03% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 28,294 | 94.43% | 91.42% ± 0.00% | 93.31% |
| ablation_training | completed | mesh | baseline-lr3x-bs32 | 28,294 | 94.97% | 90.53% ± 0.00% | 93.75% |
| ablation_training | completed | mesh | baseline-lr3x-bs64 | 28,294 | 92.80% | 90.26% ± 0.00% | 91.24% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 92.34% | 86.55% | 88.71% | 81.74% | – | – | – |
| ablation_training | ablation_training | 94.43% | 94.43% | 91.42% | 91.42% | +2.09 | +2.09 | – |
| ablation_training | ablation_training | 94.97% | 94.97% | 90.53% | 90.53% | +0.54 | +2.63 | – |
| ablation_training | ablation_training | 92.80% | 92.80% | 90.26% | 90.26% | -2.17 | +0.46 | – |

Agent decisions:

1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 2: TPE, structure fixed: lr x3, batch 32.
1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 3: TPE, structure fixed: lr x3, batch 64.
1. finish_workflow chosen by policy_topo_complete: 3 of 3 configurations trained (topo_complete).

Model left on every worker: ablation_training (worker1), global val 94.97%, test 90.53%, installed.
